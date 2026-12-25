# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N54 S3b merge gate, no device: tools/n13_lanes_gate.py's own main() and call sequence at 4 packed lanes (smoke +
swap parts) on a fake model whose lane state is its token history held in a lane tensor, with the real
model.swap_lane_states / lane_tensors and SharedBlockPool; and its arguments at 2 lanes as before S3b (the R2
lanes.json comparison).

- A stream whose state did not move with it gives other tokens (the fake decoders read the history from the lane's
  tensor), so the smoke's same-as-alone check fails when a swap is broken (negative control).
- The swap part passes on the real swap and fails when the swap forgets the table rows or a tensor's contents;
  tools/n54_lanes4_check.py (the gate's check of this output) passes and fails with it.

    PYTHONPATH=$PWD python -m pytest models/demos/blackhole/nc95/tests/test_n54_s3_lanes_gate_no_device.py
"""

from __future__ import annotations

import argparse
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.nc95.tests import n54_fake_residency as FR
from models.demos.blackhole.nc95.tools import n13_lanes_gate as LG
from models.demos.blackhole.nc95.tools import n54_lanes4_check as L4
from models.demos.blackhole.nc95.tt.model import NC95Device as REAL_DEVICE  # (main's NC95Device is faked below)
from models.demos.blackhole.nc95.tt import paged_pool as S

PRE_S3B_ARGS = {"prompts", "out", "pair", "parts", "tf_steps", "tf_rows", "bisect_rows", "kl", "tf_arms", "max_new",
                "max_ctx", "trace_mb"}  # n13_lanes_gate's args before S3b (R2 lanes.json "args")
BS = 64


class Parsed(Exception):
    pass


def parsed(monkeypatch, argv):
    orig = argparse.ArgumentParser.parse_args

    def pa(self, *a, **k):
        raise Parsed(orig(self, *a, **k))

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", pa)
    monkeypatch.setattr(sys, "argv", ["n13_lanes_gate.py"] + argv)
    with pytest.raises(Parsed) as e:
        LG.main()
    monkeypatch.undo()
    return e.value.args[0]


def test_two_lane_args_are_as_before(monkeypatch):
    ns = parsed(monkeypatch, ["--prompts", "p.json", "--tf-steps", "200", "--tf-arms", "b1again", "b2", "b2same",
                              "--tf-rows", "3", "--out", "g.json"])
    assert set(LG.out_args(ns)) == PRE_S3B_ARGS and ns.pair == ["long", "code"]
    ns4 = parsed(monkeypatch, ["--prompts", "p", "--out", "o", "--lanes", "4", "--pair", "a", "b", "c", "d",
                               "--max-new-each", "1", "2", "3", "4", "--tf-arms", "b3", "b4"])
    assert set(LG.out_args(ns4)) == PRE_S3B_ARGS | {"lanes", "max_new_each"}


# ---------------------------------------------------------------------------------------------- the fake model
def _f(hist):
    return (sum(hist[-3:]) * 31 + len(hist)) % 997 + 3  # never EOS (2)


class FT:
    """a fake device tensor (ints)"""

    def __init__(self, vals):
        self.vals, self.shape, self.dtype, self.layout = list(vals), (1, len(vals)), "int", "row"

    def memory_config(self):
        return "dram"


class FakeTTNN:
    def __init__(self):
        self.copies = 0

    def copy(self, src, dst):
        self.copies += 1
        dst.vals = list(src.vals)

    def allocate_tensor_on_device(self, shape, dtype, layout, mesh, mc):
        return FT([0] * shape[1])

    def deallocate(self, t):
        pass

    def Shape(self, s):
        return tuple(s)

    def synchronize_device(self, mesh):
        pass

    def get_device_tensors(self, x):
        return [x, x]  # two cards

    def to_torch(self, x):
        return torch.tensor(x.vals, dtype=torch.int64)


class FakeModel:
    """lane state: the token history in the state's h_last_buf tensor (moved by the real swap, as on the device),
    GDP S / window, small K / V; blocks on a real SharedBlockPool"""

    def __init__(self, lanes, break_swap=None):
        self.M, self.lanes, self.load_s, self.mesh = SimpleNamespace(NC95Device=REAL_DEVICE), lanes, 0.0, "mesh"
        self.layers = {0: {"kind": "gdp"}, 1: {"kind": "dsa"}}
        self.paged_shared_blocks, self._kv_warm = 64, False
        self._pools = SimpleNamespace(pool=S.SharedBlockPool(65, BS, 4096, lanes=lanes), sync=lambda: None)
        self.break_swap = break_swap

    def new_state(self, lane):
        pv = SimpleNamespace(lane=lane)
        return {"pos": 0, "lane": lane, "h_last_buf": FT([]),
                "layers": {0: {"fused": True, "S": FT([lane, 1]), "win": FT([lane, 2])},
                           1: {"k": FT([lane, 5]), "v": FT([lane, 6]), "pv": pv, "kvp": "shared"}}}

    def lane_tensors(self, st):
        return self.M.NC95Device.lane_tensors(self, st)

    def swap_lane_states(self, sa, sb, one_way=False):
        if self.break_swap == "contents":  # negative control: the tensors stay, only the rows / positions trade
            sa["pos"], sb["pos"] = sb["pos"], sa["pos"]
            self._pools.pool.swap(sa["lane"], sb["lane"])
            return 0
        n = self.M.NC95Device.swap_lane_states(self, sa, sb, one_way=one_way)
        if self.break_swap == "tables":  # negative control: the table rows swapped back
            self._pools.pool.swap(sa["lane"], sb["lane"])
        return n

    def reset_state(self, st):
        pool = self._pools.pool
        if st["lane"] in pool.lanes:
            pool.finish(st["lane"])
        st["h_last_buf"].vals, st["pos"] = [], 0
        for k, x in (("S", 1), ("win", 2)):
            st["layers"][0][k].vals = [st["lane"], x]

    def prefill(self, toks, st, seg=None, mtp=True, params=None):
        pool = self._pools.pool
        if st["lane"] not in pool.lanes:
            pool.admit(st["lane"])
        pool.ensure(st["lane"], len(toks) + 1)
        hist = list(toks)
        t0 = _f(hist)
        hist.append(t0)
        st["h_last_buf"].vals, st["pos"] = hist, len(toks)
        st["layers"][0]["S"].vals = [sum(toks) % 1000, len(toks)]
        st["layers"][1]["k"].vals = [len(toks), toks[0]]
        return t0, None

    def release_traces(self, force=False):
        pass

    def key_arange(self, smax):
        return None


def _hist(st):
    return st["h_last_buf"].vals


def _steps(st):
    return 1 + len(_hist(st)) % 3


class One:
    def __init__(self, st):
        self.st, self.traces, self.warm = st, {}, True

    def start(self, g_last, P):
        return []

    def step(self, tok, drafts, p, params=None):
        h = _hist(self.st)
        if h[-1] != tok:  # the lane's state is not this stream's (a broken move): tokens follow the state
            pass
        out = []
        for _ in range(_steps(self.st)):
            out.append(_f(h))
            h.append(out[-1])
        return out, []


class Group:
    def __init__(self, states):
        self.states, self.traces, self.warm = states, {}, True

    def step(self, toks, drafts, ps, params=None):
        em = []
        for st in self.states:
            h, out = _hist(st), []
            for _ in range(_steps(st)):
                out.append(_f(h))
                h.append(out[-1])
            em.append(out)
        return em, [[] for _ in em]


from models.demos.blackhole.nc95.tt.lanes import LaneDriver  # noqa: E402  (the real class; main's import is faked)


def make_driver(m, spec=True, **kw):
    d = LaneDriver.__new__(LaneDriver)
    d.m, d.spec, d.seg, d.use_trace, d.B, d.laws, d.cache = m, True, None, True, m.lanes, None, None
    d.states = [m.new_state(l) for l in range(m.lanes)]
    d.one = [One(st) for st in d.states]
    d.multi = Group(d.states)
    d.packed = m.lanes > 2
    d.multi_n = {n: Group(d.states[:n]) for n in range(2, m.lanes)} if d.packed else {}
    d.multi_n[m.lanes] = d.multi
    d.swaps, d.smax, d.log = [], 4096, []
    return d


PROMPTS = [{"id": "long", "tokens": list(range(3, 300))}, {"id": "code", "tokens": list(range(5, 49))},
           {"id": "ctx1k", "tokens": list(range(7, 107))}, {"id": "math", "tokens": list(range(11, 74))}]


def run_main(monkeypatch, tmp_path, break_swap=None, extra=(), resident=False):
    from models.demos.blackhole.nc95.tt import lanes as LN
    from models.demos.blackhole.nc95.tt import model as M
    from models.demos.blackhole.nc95.tt import residency as RS
    from models.demos.blackhole.nc95.tt import runtime as R

    if resident:  # N52 residency on (its reads on tests/n54_fake_residency's mesh): the swap's eager section
        FR.install(monkeypatch)
    else:  # the gate's lanes4 job: NC95_TRACE_RESIDENT unset
        monkeypatch.setattr(RS, "RESIDENT", False)
    fk = FakeTTNN()
    import ttnn

    for name in ("copy", "allocate_tensor_on_device", "deallocate", "Shape", "synchronize_device",
                 "get_device_tensors", "to_torch"):
        monkeypatch.setattr(ttnn, name, getattr(fk, name))
    monkeypatch.setattr(R, "open_mesh", lambda *a, **k: "mesh")
    monkeypatch.setattr(R, "close_mesh", lambda mesh: None)
    monkeypatch.setattr(R, "dram_view", lambda mesh: {"free_gb": 1.0})
    holder = {}

    def dev(mesh, max_ctx, lanes):
        holder["m"] = FakeModel(lanes, break_swap)
        return holder["m"]

    monkeypatch.setattr(M, "NC95Device", dev)
    monkeypatch.setattr(LN, "LaneDriver", lambda m, spec=True, **kw: make_driver(m, spec))
    p = tmp_path / "p.json"
    p.write_text(json.dumps(PROMPTS))
    o = tmp_path / "o.json"
    argv = ["--prompts", str(p), "--out", str(o), "--lanes", "4", "--pair", "long", "code", "ctx1k", "math",
            "--parts", "smoke", "swap", "--max-new-each", "40", "20", "120", "80", *extra]  # the gate's
    monkeypatch.setattr(sys, "argv", ["n13_lanes_gate.py"] + argv)
    LG.main()
    return json.loads(o.read_text()), holder["m"]


@pytest.mark.parametrize("resident", [False, True])
def test_four_lanes_smoke_and_swap_pass(monkeypatch, tmp_path, resident):
    out, m = run_main(monkeypatch, tmp_path, resident=resident)
    on = out["smoke"]["on"]
    assert "off" not in out["smoke"] and out["args"]["smoke_off"] == 0
    for q in PROMPTS:
        assert on[q["id"]]["same"], q["id"]
    assert on["swaps"] and on["swap_times"] and all(t["s"] >= 0 for t in on["swap_times"])
    assert on["code"]["n_lanes"] == 20 and set(on["live_count_steps"]) >= {"4", "3"}
    assert [x[:2] for x in on["swaps"][:2]] == [[1, 3], [0, 2]]  # code (lane 1) ends: 3 -> 1; long (lane 0): 2 -> 0
    assert L4.check(out, min_swaps=2)  # the gate's check on this run
    assert any(on[q]["moves"] for q in ("long", "ctx1k", "math"))  # code (lane 1) ends first: a lane above moves down
    sw = out["swap"]
    assert sw["ok"] and sw["distinct"] and [s["step"] for s in sw["steps"]] == ["full", "back", "oneway"]
    assert all(s["ok"] and s["swap"] is not None for s in sw["steps"]) and sw["tensors"] == 5
    assert not m._pools.pool.lanes  # every lane reset at the end


@pytest.mark.parametrize("resident", [False, True])
@pytest.mark.parametrize("brk", ["contents", "tables"])
def test_a_broken_swap_fails_the_gate(monkeypatch, tmp_path, brk, resident):
    out, _ = run_main(monkeypatch, tmp_path, break_swap=brk, resident=resident)
    assert not out["swap"]["ok"] and not L4.check(out, min_swaps=2)
    bad = [s["step"] for s in out["swap"]["steps"] if not s["ok"]]
    assert "full" in bad
    if brk == "contents":  # the moved streams continue from another stream's history
        assert not all(out["smoke"]["on"][q["id"]]["same"] for q in PROMPTS)


def test_four_lane_arguments_refused_when_inconsistent(monkeypatch, tmp_path):
    for argv in (["--lanes", "4", "--pair", "a", "b"], ["--lanes", "2", "--parts", "swap"],
                 ["--lanes", "2", "--tf-arms", "b3"], ["--lanes", "4", "--pair", "a", "b", "c", "d", "--smoke-off", "1"],
                 ["--lanes", "4", "--pair", "a", "b", "c", "d", "--max-new-each", "1", "2"]):
        monkeypatch.setattr(sys, "argv", ["n13_lanes_gate.py", "--prompts", "p", "--out", "o", *argv])
        with pytest.raises(SystemExit):
            LG.main()
