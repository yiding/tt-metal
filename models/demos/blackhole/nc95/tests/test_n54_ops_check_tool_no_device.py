# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device run of the N35 ops check tool ITSELF (tools/n35_ops_check.main, --lanes 2 --replicas) on N54 S2's shared
pool: the tool's own step sequence, its own replica / rows_hash reads, its own checks. Only the device is faked.

S2 runs 3 and 4 failed on the cards at steps a rewritten copy of the sequence did not reproduce (run 4: the tool's
`ops.reset` gave lane 0's blocks back while the prefix cache kept the lane's record; the next prefill's spill read a
lane with no blocks). So this runs main() with:
  - the real NC95DeviceBackend prefill / release / retry-cold paths (_prefill_section, _prefill, _retry_cold,
    _release_section, _lane_idle), its real PrefixCache, real core.hand_back;
  - the cache's device ops = test_n54_held_rows_no_device.StrictOps (the prefix-cache host fake on one real
    SharedBlockPool, 2,048-row blocks, lanes x max_ctx rows as the queue's shared arm), whose saves / restores run the
    real Transfers row path with NC95_PREFIX_VERIFY on and are checked against the lanes' token histories;
  - fakes for: the mesh, NC95Device (the hand-out hooks onto the pool), the decoders (spec_step / plain_step write the
    lanes' rows through the pool), the GDP states the rollback check reads (S / win set from snap / hist), ttnn.
The tool's json must say ok. Imports ttnn before faking it (the modules the tool imports are loaded first)."""

import json
import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace

import pytest
import torch

from models.demos.blackhole.nc95.tests import test_n54_held_rows_no_device as H
from models.demos.blackhole.nc95.tests.test_n54_held_rows_no_device import fakes  # noqa: F401 (fixture)
from models.demos.blackhole.nc95.tt import paged_pool as S

# every module the tool imports, loaded with the real ttnn before the fakes fixture replaces it
from models.demos.blackhole.nc95.tools import n35_ops_check as T  # noqa: E402
from models.demos.blackhole.nc95.tools import nc95_vllm as nv  # noqa: E402
from models.demos.blackhole.nc95.tools import common  # noqa: E402,F401
from models.demos.blackhole.nc95.tt import decode, gdp, model  # noqa: E402,F401
from models.demos.blackhole.nc95.tt import prefix_cache as PC  # noqa: E402
from models.demos.blackhole.nc95.tt import prefix_store as PS  # noqa: E402
from models.demos.blackhole.nc95.tt import residency as RS  # noqa: E402
from models.demos.blackhole.nc95.tt import runtime as R  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import kv_write  # noqa: E402,F401

SEG, MAX_CTX, BS, LANES = 8192, 16384, 2048, 2


def _gdp_state(g):
    """one GDP state's tensors the rollback check reads (2 cards, equal); snap / hist refreshed at every step"""

    def ft(*shape):
        v = torch.randn(*shape, generator=g)
        return H.FT([v.clone() for _ in range(H.CARDS)])

    return {"S": ft(1, 2, 4, 4), "snap": ft(3, 2, 4, 4), "win": ft(1, 1, 3, 8), "hist": ft(1, 1, 6, 8)}


class ToolOps(H.StrictOps):
    """StrictOps + the GDP tensors of the rollback check + the tool's direct mtp_row (its hidden comes from before
    a reset: no history check, the row is written)"""

    def __init__(self, kr, lanes, nblocks, room, seg):
        super().__init__(kr, lanes, nblocks, room)
        self.seg = seg
        self.g = torch.Generator().manual_seed(7)
        self.gdp = [[_gdp_state(self.g), _gdp_state(self.g)] for _ in range(lanes)]
        self.chunk_rows_calls = 0

    def _refresh(self, lane):
        for s in self.gdp[lane]:
            for k in ("snap", "hist"):
                v = torch.randn(*s[k].shape, generator=self.g)
                for c in s[k].cards:
                    c.copy_(v)

    def decode(self, lane, e, mtp=True):
        r = super().decode(lane, e, mtp)
        self._refresh(lane)
        return r

    def prefill(self, lane, tokens, mtp, params, hook):
        if self.st[lane]["pos"] > 0:  # an own continuation's packed-cache row write (the tool forces one to fail)
            from models.demos.blackhole.nc95.tt.fused import kv_write as KW

            KW.chunk_rows(None, None, self.st[lane]["pos"])
        return super().prefill(lane, tokens, mtp, params, hook)

    def rollback(self, lane, a):
        super().rollback(lane, a)
        for s in self.gdp[lane]:
            for c, sn, hi in zip(s["S"].cards, s["snap"].cards, s["hist"].cards):
                c.copy_(sn[a: a + 1])
            for c, hi in zip(s["win"].cards, s["hist"].cards):
                c.copy_(hi[:, :, a + 1: a + 4])

    def mtp_row(self, lane, j, token, hidden):
        self.calls.append(("mtp_row", lane, j))
        dr = self.st[lane]["dr"]
        del dr[j:]
        dr.append(token)
        self._write(lane, j, j + 1)


class FakeModel:
    """NC95Device's surface the backend and the tool touch: the shared pool's hand-out hooks onto ops.pool"""

    serving = None
    paged_shared_blocks = 1 + LANES * (MAX_CTX // BS)
    kv_idle_release = None

    def __init__(self, ops):
        self.ops = ops
        self.mesh = SimpleNamespace(num_program_cache_entries=lambda: 0, get_num_devices=lambda: H.CARDS,
                                    set_program_cache_misses_allowed=lambda b: None)
        self.masks = {}

    def kv_busy(self, st):
        if st["lane"] in self.ops.pool.lanes:
            self.ops.pool.set_busy(st["lane"])

    def kv_idle(self, st):
        if st["lane"] in self.ops.pool.lanes:
            self.ops.pool.set_idle(st["lane"])

    def kv_finish(self, st):
        self.ops.finish(st["lane"])


class Dec:
    def __init__(self, ops, lane):
        self.ops, self.lane = ops, lane

    def start(self, g_last, P):
        return [0] * 2


def _at(ops, lane, t0, p):
    """a decoder step at the caller's position p with input token t0 (the device writes rows from p: a caller that
    cut its tokens back after a rollback steps from there); never past the lane's state"""
    s = ops.st[lane]
    assert p <= s["pos"], ("step past the lane's state", lane, p, s["pos"])
    s["pos"], s["pending"] = int(p), int(t0)


def make_backend(nv, ops, cache):
    """the real NC95DeviceBackend with its decoders faked (as the card run: one SpecDecoder per lane + the lanes one)"""

    class Backend(nv.NC95DeviceBackend):
        def __init__(self, m, lanes, depth, spec=True, **kw):
            self.m, self.lanes, self.k, self.spec, self.seg = m, lanes, depth, spec, SEG
            self.loading, self.laws, self.multi, self.plain = {}, None, None, [None] * lanes
            self.states = [{"lane": l, "pos": 0} for l in range(lanes)]
            self.one = [Dec(ops, l) for l in range(lanes)]
            self.cache, self.cache_mode, self.last_prefix = cache, "on", None
            self.stats = {"spec_b1": 0, "spec_multi": 0, "plain": 0, "prefill": 0, "hand_back": {},
                          "hand_back_errors": 0, "prefill_retries": 0}
            self.serving = {"seg": SEG, "open_s": 0.0, "decode_s": 0.0, "rollback_warm": lanes, "rollback_warm_s": 0.0,
                            "forbidden": True, "programs": 0, "keep_front_warm": None}
            cache.ops.on_change = self._state_changed
            m.kv_idle_release = self._release_idle

        def spec_step(self, steps, masks=None):
            out = {}
            for l, (t0, drafts, p, params) in sorted(steps.items()):
                _at(ops, l, t0, p)
                em = [6000 + (p + i) % 900 for i in range(self.k + 1)]
                ops.decode(l, em)
                out[l] = (em, [em[-1]] * self.k)
            return out

        def plain_step(self, lane, t0, p, params, mask=None):
            _at(ops, lane, t0, p)
            tok = 7000 + p % 900
            ops.decode(lane, [tok], mtp=False)
            x = torch.zeros(9000)
            x[tok] = 1
            return x

    return Backend


@pytest.fixture
def tool_env(fakes, monkeypatch, tmp_path):
    """the fakes main() runs against (modules the tool imports loaded with the real ttnn first)"""
    ops = ToolOps(fakes, LANES, 1 + LANES * (MAX_CTX // BS), MAX_CTX, SEG)
    ops.pool = S.SharedBlockPool(1 + LANES * (MAX_CTX // BS), BS, MAX_CTX, lanes=LANES, release=ops._release)
    for lane in range(LANES):  # page views onto the pool replaced above, 2,048-row blocks
        for s in ops.states[lane]:
            s["pv"] = H._pv(ops.pool, lane, MAX_CTX)
    rows = ops.pool.nblocks * BS
    for t in ops.kvp + ops.ik:
        t.cards = [torch.full((1, 1, rows, H.W), -7, dtype=torch.int32) for _ in range(H.CARDS)]
        t.shape = tuple(t.cards[0].shape)
    T_ = H._transfers(fakes)
    for p in T_.staging.pairs:
        for t in (p.kv, p.ik):
            t.cards = [torch.zeros(t.shape, dtype=torch.int32) for _ in range(H.CARDS)]
    ops.T = T_
    cache = PC.PrefixCache(ops, LANES, SEG, budget=1 << 40)
    ops.cache = cache
    m = FakeModel(ops)
    Backend = make_backend(nv, ops, cache)
    states_of = {}

    def dsa_states(mm, st):
        return ops.states[st["lane"]]

    def gdp_states(mm, st):
        return ops.gdp[st["lane"]]

    monkeypatch.setattr(PS, "dsa_states", dsa_states)
    monkeypatch.setattr(PS, "dsa_tensors", lambda s: [s["kvp"], s["ik"]])
    monkeypatch.setattr(PS, "gdp_states", gdp_states)
    monkeypatch.setattr(PS, "settle", lambda states: None)
    monkeypatch.setattr(R, "open_mesh", lambda tp, **kw: m.mesh)
    monkeypatch.setattr(R, "close_mesh", lambda mesh: None)
    monkeypatch.setattr(model, "NC95Device", lambda mesh, **kw: m)
    monkeypatch.setattr(nv, "NC95DeviceBackend", Backend)
    monkeypatch.setattr(RS, "section", lambda mm, name, *a, **k: nullcontext())
    monkeypatch.setattr(gdp, "_inside", nullcontext)
    kw = ModuleType("kv_write")
    kw.chunk_rows = lambda *a, **k: None
    import models.demos.blackhole.nc95.tt.fused as F

    monkeypatch.setitem(sys.modules, "models.demos.blackhole.nc95.tt.fused.kv_write", kw)
    monkeypatch.setattr(F, "kv_write", kw, raising=False)
    tt = sys.modules["ttnn"]  # (the fakes fixture's)
    tt.Tensor = H.FT
    return SimpleNamespace(T=T, ops=ops, cache=cache, out=tmp_path / "ops.json", states_of=states_of)


def test_the_ops_check_tool_passes_on_the_shared_pool(tool_env, monkeypatch):
    e = tool_env
    monkeypatch.setattr(sys, "argv", ["n35_ops_check", "--lanes", "2", "--replicas", "--allow-misses",
                                      "--out", str(e.out)])
    rc = e.T.main()
    out = json.loads(e.out.read_text())
    assert "error" not in out, (out.get("error"), out.get("traceback", "")[-1500:])
    assert rc == 0 and out["ok"], {k: out.get(k) for k in ("missed", "wrong_mode", "retry", "shared_prefix")}
    assert out["replicas"] and all(not r["bad"] for r in out["replicas"])
    assert e.ops.pool.stats["dry"] == 0 and all(r["ok"] for r in e.ops.T.verify) and e.ops.T.verify
    e.ops.pool.check()
