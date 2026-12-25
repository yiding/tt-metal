# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N35: tt/prefix_cache.DeviceOps.rollback under serving rules.

1. It settles a pending N29 folded commit first. The served O1/O2 runs (2026-12-22, e89238dd) logged "hand-back
   failed (AssertionError: N29: host commit of a state with a pending folded commit)" on every rollback.
2. It commits through tt/decode.commit_gdp, the decoders' own host-row commit (the gdp_commit program, warmed at the
   serving open by tt/serving.warm_rollback), never the eager slices: g_gate262 on 0051cfb1 threw "SliceDeviceOperation:
   program cache miss occurred, but cache misses are forbidden" at the first rollback. The eager path (composed states
   or NC95_COMMIT_FUSED=0) is refused while misses are forbidden.
3. DeviceOps.prefill settles first (an own continuation of a state end_turn left pending).
The real DeviceOps / commit_gdp / GDPLayer.commit run; gdp.settle, the gdp_commit program and GDPLayer._commit (the
copies) are recorded. Opens no device.
"""

import pytest

from models.demos.blackhole.nc95.tt import decode as D
from models.demos.blackhole.nc95.tt import gdp
from models.demos.blackhole.nc95.tt import prefix_cache as PC
from models.demos.blackhole.nc95.tt import serving as SV
from models.demos.blackhole.nc95.tt.fused import gdp_commit

R = 4  # verify rows (spec depth 3)


class _Shape:
    shape = (R, 8, 128, 128)


class _Model:
    layers = {0: {"kind": "gdp"}, 1: {"kind": "dsa"}, 2: {"kind": "gdp"}}
    serving = None


def _lane_state(pend, fused=True, snap=True):
    def g():
        d = {"fused": fused, "pend": pend}
        if snap:
            d["snap"] = _Shape()
        return d

    return {"pos": 100, "layers": {0: g(), 1: {"k": None}, 2: g()}}


@pytest.fixture
def rec(monkeypatch):
    log = []

    def settle(states, keep=None):
        log.append(("settle", [id(s) for s in states]))
        for s in states:
            s["pend"] = None

    def _commit(st, a, full):  # the eager slices / copies
        assert dict.get(st, "pend") is None
        log.append(("commit", id(st), a, full))

    def run(states, a, abuf=None):  # the gdp_commit program (host-row form: no abuf)
        assert all(dict.get(s, "pend") is None for s in states)
        log.append(("program", [id(s) for s in states], a, abuf))

    monkeypatch.setattr(gdp, "settle", settle)
    monkeypatch.setattr(gdp.GDPLayer, "_commit", staticmethod(_commit))
    monkeypatch.setattr(gdp_commit, "run", run)
    monkeypatch.setattr(D, "COMMIT_FUSED", True)
    return log


def _ops(states, forbidden=False):
    ops = PC.DeviceOps.__new__(PC.DeviceOps)  # no Transfers / mesh: rollback needs neither
    ops.m, ops.states, ops.seg, ops.on_change = _Model(), states, 8192, None
    if forbidden:
        ops.m.serving = {"forbidden": True}
    return ops


@pytest.mark.parametrize("forbidden", [False, True])
def test_rollback_settles_then_runs_the_commit_program(rec, forbidden):
    """fused states: settle, then ONE gdp_commit program over the lane's states at row a (host-row form), never the
    eager slices (2026-12-22 g_gate262: their SliceDeviceOperation was a forbidden program-cache miss)"""
    states = [_lane_state("ctl"), _lane_state("ctl")]
    changed = []
    ops = _ops(states, forbidden)
    ops.on_change = changed.append
    ops.rollback(1, 2)
    g = [states[1]["layers"][0], states[1]["layers"][2]]
    assert rec == [("settle", [id(s) for s in g]), ("program", [id(s) for s in g], 2, None)]
    assert all(dict.get(s, "pend") is None for s in g)
    assert changed == [1]


def test_rollback_last_row_still_commits(rec):
    """a = R - 1 with full=True: the rollback restores snapshot R-1 too (the verify's own state may be a later one)"""
    _ops([_lane_state(None)]).rollback(0, R - 1)
    assert [r[0] for r in rec] == ["settle", "program"] and rec[1][2] == R - 1


def test_rollback_composed_eager_only_while_misses_allowed(rec):
    states = [_lane_state(None, fused=False)]
    _ops(states).rollback(0, 1)
    assert [r[0] for r in rec] == ["settle", "commit", "commit"]
    rec.clear()
    with pytest.raises(RuntimeError, match="forbidden"):
        _ops([_lane_state(None, fused=False)], forbidden=True).rollback(0, 1)
    assert [r[0] for r in rec] == ["settle"]  # refused before any eager op


def test_commit_fused_off_is_eager(rec, monkeypatch):
    monkeypatch.setattr(D, "COMMIT_FUSED", False)
    with pytest.raises(RuntimeError, match="forbidden"):
        _ops([_lane_state(None)], forbidden=True).rollback(0, 1)


def test_decoders_share_the_helper(rec):
    """SpecDecoder._commit_all and the rollback are one code path (tt/decode.commit_gdp)"""
    st = _lane_state(None)
    sts = [st["layers"][0], st["layers"][2]]
    dec = D.SpecDecoder.__new__(D.SpecDecoder)
    dec.gdp, dec.R = sts, R
    dec._commit_all(R - 1)  # all rows accepted, not full: nothing to do
    assert rec == []
    dec._commit_all(1)
    assert rec == [("program", [id(s) for s in sts], 1, None)]


def test_warm_rollback_once_per_lane(rec):
    states = [_lane_state(None), _lane_state(None), _lane_state(None, snap=False)]
    assert SV.warm_rollback(_Model(), states) == 2  # the third holds no verify snapshots (no spec decoder)
    assert [r[0] for r in rec] == ["program", "program"] and all(r[2] == 0 for r in rec)


def test_commit_still_refuses_pending():
    """the guard the fix relies on: GDPLayer.commit itself still asserts on a pending state"""
    with pytest.raises(AssertionError, match="N29"):
        gdp.GDPLayer.commit({"pend": "ctl"}, 0, full=True)


def test_rollback_refuses_state_left_pending(monkeypatch):
    """prefix_store.settle raises if a state stays pending (e.g. a tree without gdp.settle): no silent commit"""
    monkeypatch.setattr(gdp, "settle", lambda states, keep=None: None)
    with pytest.raises(RuntimeError, match="N29"):
        _ops([_lane_state("ctl")]).rollback(0, 1)


class _PrefillModel(_Model):
    def __init__(self, log):
        self.log = log

    def prefill(self, tokens, st, **kw):
        bad = [s for bi, s in st["layers"].items() if bi in (0, 2) and dict.get(s, "pend") is not None]
        assert not bad, "N29: GDP state with a pending folded commit used without settle()"  # as GDPLayer.mix
        self.log.append(("prefill", len(tokens)))
        return 7, None


def test_prefill_settles_pending_first(rec):
    """an own continuation after an end_turn that saved no point (the same history already stored): the lane's
    state still carries the generation's pending folded commit when DeviceOps.prefill runs"""
    states = [_lane_state("ctl")]
    ops = _ops(states)
    ops.m = _PrefillModel(rec)
    assert ops.prefill(0, [1, 2, 3], True, None, None) == (7, None)
    assert [r[0] for r in rec] == ["settle", "prefill"]


class _Cache:
    def __init__(self, w):
        self.padded_shape = (1, 1, 2048, w)


def test_warm_keep_front_once_per_width(monkeypatch):
    """N35 (post2 ops_b1, 12-22): under SELECT=2 no warm pass has front rows, so the serving open runs
    kv_write.keep_front once per DSA cache width (main layers and drafter), only when continuations run"""
    from models.demos.blackhole.nc95.tt.fused import kv_write

    calls = []
    monkeypatch.setattr(kv_write, "keep_front", lambda x, c, pos, front: calls.append((x, c.padded_shape[-1], pos, front)))
    monkeypatch.setattr(SV.ttnn, "from_torch", lambda t, **kw: ("x", tuple(t.shape)))
    monkeypatch.setattr(SV.ttnn, "deallocate", lambda x: None)
    monkeypatch.setattr(SV.ttnn, "synchronize_device", lambda m: None)
    monkeypatch.setattr(SV.ttnn, "ReplicateTensorToMesh", lambda m: None)

    class M_:
        mesh = None
        layers = {0: {"kind": "gdp"}, 1: {"kind": "dsa", "mixer": object()}, 3: {"kind": "dsa", "mixer": object()}}

    dsa = lambda: {"k": _Cache(128), "v": _Cache(128), "ik": _Cache(64), "kvp": _Cache(512)}  # noqa: E731
    st = {"layers": {0: {"S": None}, 1: dsa(), 3: dsa()}, "mtp": {"k": _Cache(128), "v": _Cache(128), "ik": _Cache(96)}}
    monkeypatch.setattr(SV, "CONTINUE", True)
    assert SV.warm_keep_front(M_(), st, True) == [64, 96, 128]
    assert [(w, p, f) for _, w, p, f in calls] == [(64, 0, 1), (96, 0, 1), (128, 0, 1)]
    assert all(x == ("x", (1, 1, 32, w)) for x, w, _, _ in calls)
    calls.clear()
    assert SV.warm_keep_front(M_(), st, False) == [64, 128]  # no drafter
    monkeypatch.setattr(SV, "CONTINUE", False)
    assert SV.warm_keep_front(M_(), st, True) == [] and len(calls) == 2
