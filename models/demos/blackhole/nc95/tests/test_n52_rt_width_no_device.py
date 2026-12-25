# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of N52's run-time key width (NC95_DSA_RT_WIDTH): the trace-key classes, the warm list, the DevPos
run-time base (a chain unit reads the verify base), the kernel's bucket rule against decode.bucket, the top-k split
counts at full width against the per-bucket width, and the kernel sources' run-time branches. Imports ttnn, opens no
device."""

from pathlib import Path
from types import SimpleNamespace

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt import decode as Dc  # noqa: E402
from models.demos.blackhole.nc95.tt import dsa as DSA  # noqa: E402
from models.demos.blackhole.nc95.tt import lanes as Ln  # noqa: E402
from models.demos.blackhole.nc95.tt import serving as Sv  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import dsa_select as DS  # noqa: E402

KERN = Path(DS.__file__).resolve().parent / "kernels"
TOPK = DS.TOPK
SMAXES = [4096, 8192, 33792, 131072, 262144, 524288]


@pytest.fixture
def mode(monkeypatch):
    def set_(v):
        monkeypatch.setattr(DSA, "RT_WIDTH", v)
        monkeypatch.setattr(DSA, "SELECT", True)

    return set_


def _pow2_buckets(smax):
    b, out = Dc.MIN_BUCKET, []
    while True:
        out.append(min(b, smax))
        if b >= smax:
            return out
        b *= 2


# ------------------------------------------------------------------------------------------- trace-key classes
@pytest.mark.parametrize("smax", SMAXES)
def test_step_bucket_classes(mode, smax):
    for n in list(range(1, 5000, 7)) + [smax - 3, smax]:
        b = Dc.bucket(n, smax)
        mode(0)
        assert Dc.step_bucket(n, smax) == b
        mode(1)
        assert Dc.step_bucket(n, smax) == (smax if b > TOPK else b)
        mode(2)
        assert Dc.step_bucket(n, smax) == smax


def test_step_bucket_small_smax_and_select_off(mode, monkeypatch):
    for v in (1, 2):
        mode(v)
        assert Dc.step_bucket(300, 2048) == 512  # smax <= topk: the dense buckets stay
        monkeypatch.setattr(DSA, "SELECT", False)
        assert Dc.step_bucket(3000, 8192) == 4096  # no select path: nothing to read at run time
        monkeypatch.setattr(DSA, "SELECT", True)


@pytest.mark.parametrize("smax", [262144, 524288])
def test_warm_list_classes(mode, smax):
    mode(0)
    assert Sv.buckets(smax, 3) == _pow2_buckets(smax)
    mode(1)
    assert Sv.buckets(smax, 3) == [256, 512, 1024, 2048, smax]
    mode(2)
    assert Sv.buckets(smax, 3) == [smax]
    for v in (0, 1, 2):  # every position's class is warmed
        mode(v)
        warm = set(Sv.buckets(smax, 3))
        for p in list(range(0, 9000, 13)) + [smax - 3]:
            assert Dc.step_bucket(p + 3, smax) in warm


@pytest.mark.parametrize("v", [1, 2])
def test_trace_keys_per_kind(mode, v):
    """keys per kind at 1 x 262144 (11 at mode 0) and per lane-class tuple at 4 lanes x 131072"""
    mode(0)
    assert len(Sv.buckets(262144, 3)) == 11
    mode(v)
    n = len(Sv.buckets(262144, 3))
    assert n == (5 if v == 1 else 1)
    assert len(Sv.buckets(131072, 3)) ** 4 == (625 if v == 1 else 1)


# ------------------------------------------------------------------------------------------- the select decision
def test_selects(mode):
    rt = ("base", 3, 262144)
    mode(0)
    assert DSA.selects(DSA.DevPos(None, None, 4096, "pf"), TOPK)
    assert not DSA.selects(DSA.DevPos(None, None, 2048, "pf"), TOPK)
    assert not DSA.selects(DSA.DevPos(None, None, 4096, None), TOPK)
    mode(1)
    assert not DSA.selects(DSA.DevPos(None, None, 1024, "pf", rt), TOPK)  # mode 1: dense stays dense
    assert DSA.selects(DSA.DevPos(None, None, 262144, "pf", rt), TOPK)
    mode(2)
    assert DSA.selects(DSA.DevPos(None, None, 1024, "pf", rt), TOPK)
    assert not DSA.selects(DSA.DevPos(None, None, 1024, "pf"), TOPK)  # no run-time base: the host Sp decides
    assert not DSA.selects(DSA.DevPos(None, None, 1024, "pf", ("b", 3, 2048)), TOPK)  # smax <= topk


# ------------------------------------------------------------------------------------------- DevPos run-time base
def _inputs(rows):
    si = Dc.StepInputs.__new__(Dc.StepInputs)
    si.m = SimpleNamespace(d=SimpleNamespace(idx_topk=TOPK))
    si.rows, si.pos_f, si.pos_i = rows, f"pos_f{rows}", [f"pos_i{r}" for r in range(rows)]
    return si


def _key_ar(smax):
    return SimpleNamespace(shape=(1, 1, 1, smax))


def test_devpos_rt(mode):
    vin, cin = _inputs(3), _inputs(1)
    mode(0)
    assert vin.devpos(_key_ar(262144), 262144).rt is None
    mode(1)
    dp = vin.devpos(_key_ar(262144), 262144)
    assert dp.rt == ("pos_f3", 3, 262144) and dp.mask is None and dp.Sp == 262144
    dc = cin.devpos(_key_ar(262144), 262144, base=(vin.pos_f, 3))  # a chain row: the step's verify base
    assert dc.rt == ("pos_f3", 3, 262144) and dc.pos_f == "pos_f1"
    mode(2)
    dp = vin.devpos(_key_ar(262144), 262144)
    assert dp.mask is None and DSA.selects(dp, TOPK)


def test_lanepos_rt(mode):
    def lin(rows, B=2):
        li = Ln.LaneInputs.__new__(Ln.LaneInputs)
        li.m = SimpleNamespace(d=SimpleNamespace(idx_topk=TOPK))
        li.rows, li.B = rows, B
        li.pos_f = [f"l{l}r{rows}" for l in range(B)]
        li.pos_i = [[f"i{l}{r}" for r in range(rows)] for l in range(B)]
        return li

    vin, cin = lin(3), lin(1)
    mode(1)
    lp = vin.lanepos(_key_ar(131072), (131072, 131072))
    assert [d.rt for d in lp.lanes] == [("l0r3", 3, 131072), ("l1r3", 3, 131072)]
    lp = cin.lanepos(_key_ar(131072), (131072, 131072), base=(vin, 3))
    assert [d.rt for d in lp.lanes] == [("l0r3", 3, 131072), ("l1r3", 3, 131072)]
    assert [d.pos_f for d in lp.lanes] == ["l0r1", "l1r1"]


def test_every_chain_unit_reads_the_verify_base():
    """decode.py / lanes.py: every cin devpos / lanepos passes the verify base (the chain rows' own positions are
    later than the step's base: their bucket is the step's)"""
    import re

    for mod, call in ((Dc, "cin.devpos("), (Ln, "cin.lanepos(")):
        src = Path(mod.__file__).read_text()
        sites = [m.start() for m in re.finditer(re.escape(call), src)]
        assert sites, mod.__name__
        for s in sites:
            line = src[s: src.index("\n", s)]
            assert "base=(self.vin" in line, (mod.__name__, line)


# ------------------------------------------------------------------------------------------- the kernel's rule
def kernel_bucket(base, wadd, smax, min_bucket=Dc.MIN_BUCKET):
    """score_reader.cpp SCORE_RT, transcribed: (cap, search length)"""
    need, sp = base + wadd, min_bucket
    while sp < need:
        sp *= 2
    sp = min(sp, smax)
    return sp, -(-max(sp, TOPK) // TOPK) * TOPK


@pytest.mark.parametrize("smax", SMAXES)
def test_kernel_bucket_is_decode_bucket(smax):
    for R in (1, 2, 3, 4):
        for p in list(range(0, min(smax, 70000) - R, 5)) + [smax - R]:
            cap, wl = kernel_bucket(p, R, smax)
            Sp = Dc.bucket(p + R, smax)
            assert cap == Sp
            if Sp > TOPK:  # mode 1's select bucket: today's FIXED_W search length and score cap
                assert wl == -(-Sp // TOPK) * TOPK
            else:  # mode 2 at <= topk keys: one top-k chunk
                assert wl == TOPK


def tree_splits(requested, width, rows, cores=110):
    """topk_large_indices program factory: min(request, 64, cores / rows, physical chunks)"""
    return min(requested, 64, cores // rows, width // TOPK)


@pytest.mark.parametrize("smax", SMAXES)
def test_topk_active_splits_full_width(smax):
    """the kernels use active = min(run-time chunks, compiled splits): at full width ceil2048(smax) the active count at
    each bucket's search length equals today's (compiled at that width), so the chunk runs and the merge tree match"""
    Wf = -(-smax // TOPK) * TOPK
    for R in (1, 2, 3, 4):
        req = DS.topk_splits(R)
        for Sp in _pow2_buckets(smax):
            if Sp <= TOPK:
                continue
            W = -(-Sp // TOPK) * TOPK
            today = min(W // TOPK, tree_splits(req, W, R))
            rt = min(W // TOPK, tree_splits(req, Wf, R))
            assert rt == today, (smax, R, Sp, today, rt)


# ------------------------------------------------------------------------------------------- kernel sources
def test_kernel_sources_runtime_branch():
    rd = (KERN / "score_reader.cpp").read_text()
    wr = (KERN / "score_writer.cpp").read_text()
    assert "#ifdef SCORE_RT" in rd and "mw[3 + rows_max] = wlen;" in rd
    assert "bound = bound > cap ? cap : bound;" in rd
    assert "const uint32_t wend = mw[3 + rows_max] / 32;" in wr and "bw[0] = w_tiles ? wend * 32 : bound;" in wr
    assert "nt = wend - t0" in wr
    # the mailbox holds 3 + rows_max + 1 words
    assert 4 * (3 + 16 + 1) <= 128


def test_score_signature_and_cost():
    import inspect

    sig = inspect.signature(DS.score)
    assert "rt" in sig.parameters and sig.parameters["rt"].default is None
    # the full-width score tensor at 524288 keys, R = 4 rows (the largest per call): 4 MB transient
    assert 4 * (-(-524288 // TOPK) * TOPK) * 2 == 4 << 20


# ------------------------------------------------------------------------------------------- mode 2 (one key for every length)
def test_mode2_every_devpos_with_a_base_selects_and_builds_no_mask(mode, monkeypatch):
    built = []
    monkeypatch.setattr(Dc, "causal_mask", lambda key_ar, pos_f, Sp: built.append(Sp) or ("mask", Sp))
    monkeypatch.setattr(Dc, "DEVPOS_MASK", "auto")
    vin = _inputs(3)
    mode(2)
    for n in (1, 300, 2000, 2048, 5000):
        Sp = Dc.step_bucket(n, 262144)
        dp = vin.devpos(_key_ar(262144), Sp)
        assert Sp == 262144 and dp.mask is None and DSA.selects(dp, TOPK)
    # tools that pass a host bucket <= topk get the select path too (their DevPos carries the run-time base)
    dp = vin.devpos(_key_ar(262144), 512)
    assert dp.mask is None and DSA.selects(dp, TOPK) and not built
    mode(1)  # mode 1 keeps the dense mask below topk
    dp = vin.devpos(_key_ar(262144), 512)
    assert dp.mask == ("mask", 512) and not DSA.selects(dp, TOPK) and built == [512]


def test_tf_rows_rt_switch_checks():
    import torch

    from models.demos.blackhole.nc95.tools import n43_tf_rows as T

    x, y = torch.randn(4, 8), torch.randn(4, 8)
    st = {"chain": {"fused_calls": 0, "chain_calls": 0, "new_programs": 9, "replays": 2},
          "fused": {"fused_calls": 2, "chain_calls": 0, "new_programs": 3, "replays": 2},
          "again": {"fused_calls": 0, "chain_calls": 0, "new_programs": 0, "replays": 2}}
    pos = [0, 1, 2, 3]
    runs = lambda f, g: {("1:s", "chain"): (pos, x), ("1:s", "fused"): (pos, f), ("1:s", "again"): (pos, g)}  # noqa: E731
    assert T.switch_checks(runs(y, x.clone()), st, ["1:s"], "rt")["ok"]
    assert not T.switch_checks(runs(y, x.clone()), st, ["1:s"])["ok"]  # the N43 checks: no gather in the chain arm
    # a dead switch: the mode 0 arm ran the select path, or the mode 2 arm none
    for arm, key, v in (("chain", "fused_calls", 1), ("fused", "fused_calls", 0), ("again", "fused_calls", 1)):
        assert not T.switch_checks(runs(y, x.clone()), {**st, arm: {**st[arm], key: v}}, ["1:s"], "rt")["ok"]
    assert not T.switch_checks(runs(x.clone(), x.clone()), st, ["1:s"], "rt")["ok"]


def test_short_oracle_rows_stay_below_the_top_k():
    """the mode 2 accuracy corpus (validation/nc95-n52/oracle_short): every decoded step's bucket <= 2048 at mode 0"""
    import json

    from models.demos.blackhole.nc95.tools import n43_tf_rows as T

    p = Path("/data/q38fn-ws/validation/nc95-n52/oracle_short/corpus.json")
    if not p.exists():
        pytest.skip("no oracle_short corpus on this machine")
    for c in json.load(open(p)):
        for R in (1, 3):
            for _, steps in T.plan(c["rows"], R):
                assert steps and max(steps) + R <= TOPK
