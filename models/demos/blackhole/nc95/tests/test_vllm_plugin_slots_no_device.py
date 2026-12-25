# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device: the real plugin slot bookkeeping beside the real nc95 adapter, 1-4 streams with chunked prefill.

The 4-stream soak (2026-12-25, note "2026-12-25 - nc95 vllm slot map") crashed: a chunked prompt's second chunk named
slot 1 while the adapter held the prompt in slot 3. The S3 gates drove the adapter with VC.FakeRunner / CH.ChunkRunner,
which keep each request in one slot themselves and send no slot_remap, so the plugin's slot choice
(TTModelRunner._alloc_prefill_state_slots) and its gathers (_decode_state_slot_remap, note_decode_state_slots_settled,
_release_model_request) never ran against the adapter.

Here they do. The runner is CH.ChunkRunner with vLLM's row order: each decode puts the decoding requests on rows in a
random order (swaps, 3- and 4-cycles), the plugin builds the gather, the adapter applies it; prompts load in chunks
with decode steps between them; requests arrive at random times, finish, are cancelled (also mid-prompt) and are
preempted mid-prompt (restarted from 0). After every step the plugin's slot -> request map must equal the adapter's
(slot_lane, reqs[lane].slot, partial.slot), and every request's tokens must be the bench's (a request that read
another's state would not be): the silent-mixing check.

Needs the plugin importable (the vLLM venv, plugin source first on PYTHONPATH); skipped in the tt-metal env.

    source /data/venvs/vllm-q38fn/bin/activate
    PYTHONPATH=$PWD:<plugin>/src python -m pytest models/demos/blackhole/nc95/tests/test_vllm_plugin_slots_no_device.py
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.nc95.tests import test_n54_chunked_prefill_no_device as CH
from models.demos.blackhole.nc95.tests import test_n54_packed_lanes_no_device as PK
from models.demos.blackhole.nc95.tests import test_vllm_core_no_device as VC
from models.demos.blackhole.nc95.tools import nc95_vllm_core as core

TTModelRunner = pytest.importorskip("vllm_tt_plugin.model_runner").TTModelRunner

fake_types = VC.fake_types  # the plugin value types (autouse fixture)
K, V = VC.K, VC.V


@pytest.fixture
def resident(monkeypatch):
    monkeypatch.setenv(core.TRACE_RESIDENT_ENV, "1")
    monkeypatch.setattr(core, "residency_built", lambda: True)


class _Remapping:
    """the adapter as the runner sees it: the step's slot_remap on decode_forward, and the plugin's settle once the
    adapter accepted the decode (TTModelRunner settles there too, before any release)"""

    def __init__(self, m):
        self._m, self.remap, self.plug = m, None, None

    def decode_forward(self, **kw):
        out = self._m.decode_forward(slot_remap=self.remap, **kw)
        TTModelRunner.note_decode_state_slots_settled(self.plug)
        return out

    def __getattr__(self, name):
        return getattr(self._m, name)


class PluginRunner(CH.ChunkRunner):
    """CH.ChunkRunner whose slots come from the plugin's bookkeeping and whose decode rows come in vLLM's order"""

    def __init__(self, model, lanes, chunk, rng, cancel=0.03, preempt=0.03):
        super().__init__(_Remapping(model), lanes, chunk, rng=rng)
        self.adapter = model
        self.plug = SimpleNamespace(tt_per_lane_max_num_seqs=lanes, _req_state_slot={}, _proposed_draft_token_ids={},
                                    _pending_state_slot_settle=None, _pending_state_slot_moves=None, requests={},
                                    model=model)
        self.m.plug = self.plug
        self.cancel, self.preempt = cancel, preempt
        self.future, self.cancelled = [], set()
        self.cycles = set()

    # -- the plugin's side
    def _end(self, rid, preempted=False):
        TTModelRunner._release_model_request(self.plug, rid)
        out = SimpleNamespace(finished_req_ids=set() if preempted else {rid},
                              preempted_req_ids={rid} if preempted else set())
        TTModelRunner._release_dead_state_slots(self.plug, out)
        if not preempted:
            self.plug.requests.pop(rid, None)

    def check(self):
        """the plugin's slot -> request equals the adapter's, and the runner's own view"""
        m = self.adapter
        plug = {slot: rid for rid, slot in self.plug._req_state_slot.items()}
        assert len(plug) == len(self.plug._req_state_slot), self.plug._req_state_slot
        rid_of = {id(r): r.rid for r in self.slots if r is not None}
        dev = {}
        for slot, lane in enumerate(m.slot_lane):
            if lane is not None:
                req = m.reqs[lane]
                assert req is not None and req.slot == slot and req.lane == lane, (slot, lane)
                dev[slot] = rid_of.get(id(self.slots[slot]))
                assert dev[slot] is not None, ("the adapter holds a request in a slot the runner has empty", slot)
        if m.partial is not None:
            assert m.partial.slot not in dev and self.pa is not None
            dev[m.partial.slot] = self.pa[1].rid
            assert m.partial.slot == self.pa[0]
        assert plug == dev, f"plugin {plug} vs adapter {dev}"

    # -- vLLM's side
    def _prefill_turn(self):
        if self.pa is None:
            busy = sum(s is not None for s in self.slots)
            if busy >= self.lanes or not self.waiting:
                return False
            self.pa = [None, self.waiting.pop(0), 0]
        _, req, done = self.pa
        self.plug.requests.setdefault(req.rid, None)
        (slot,) = TTModelRunner._alloc_prefill_state_slots(self.plug, [req.rid])
        self.pa[0] = slot
        P = len(req.prompt)
        end = min(P, done + self.chunk)
        tokens = torch.tensor([req.prompt], dtype=torch.int64)
        sp = None if end < P or req.host else self._params([req])
        res = self.m.prefill_forward(tokens=tokens, prompt_lens=[end], start_pos=[done], sequence_lens=[P],
                                     empty_slots=[slot], sampling_params=sp)
        self.kinds.append("prefill")
        if end < P:
            self.pa[2] = end
            self.chunk_steps += 1
            return True
        self.pa = None
        assert self.slots[slot] is None
        self.slots[slot] = req
        self.out[req.rid] = []
        t = int(res[0, 0].argmax()) if sp is None else int(res[0, 0])
        self._commit(slot, [t], {})
        self.drafts[slot], self.counts[slot] = [], 1
        self._finish()
        return True

    def _gather(self):
        """vLLM's rows for this decode: the decoding requests in a random order; the plugin's gather brings each
        request's state to its row, so the runner's per-slot lists follow"""
        live = [r for r in self.slots if r is not None]
        self.rng.shuffle(live)
        remap = TTModelRunner._decode_state_slot_remap(self.plug, [r.rid for r in live])
        self.m.remap = remap
        if remap is None:
            return
        remap = remap.tolist()
        seen, cyc = set(), []
        for i in range(self.lanes):
            n, j = 0, i
            while j not in seen and remap[j] != j:
                seen.add(j)
                j, n = remap[j], n + 1
            if n:
                cyc.append(n)
        self.cycles.add(tuple(sorted(cyc)))
        self.slots = [self.slots[s] for s in remap]
        self.drafts = [self.drafts[s] for s in remap]
        self.counts = [self.counts[s] for s in remap]
        assert [r.rid for r in self.slots[: len(live)]] == [r.rid for r in live]
        if self.pa is not None and self.pa[0] is not None:
            self.pa[0] = remap.index(self.pa[0])

    def _finish(self):
        for s in range(self.lanes):
            r = self.slots[s]
            if r is not None and self.done.get(r.rid):
                assert self.plug._req_state_slot.get(r.rid) == s
                self._end(r.rid)
                self.slots[s] = None
                self.drafts[s], self.counts[s] = [], 1

    def _interrupt(self):
        """vLLM ends a request early: a client cancel (decoding or mid-prompt), or a preemption mid-prompt"""
        x = self.rng.random()
        if x < self.cancel:
            pool = [r for r in self.slots if r is not None] + ([self.pa[1]] if self.pa and self.pa[0] is not None else [])
            if pool:
                req = self.rng.choice(pool)
                self._end(req.rid)
                self.cancelled.add(req.rid)
                self.done[req.rid] = True
                if self.pa is not None and self.pa[1] is req:
                    self.pa = None
                    self.out.setdefault(req.rid, [])
                else:
                    s = self.slots.index(req)
                    self.slots[s] = None
                    self.drafts[s], self.counts[s] = [], 1
        elif x < self.cancel + self.preempt and self.pa is not None and self.pa[0] is not None:
            req = self.pa[1]
            self._end(req.rid, preempted=True)
            self.pa = None
            self.waiting.insert(0, req)

    def step(self):
        while self.future and self.rng.random() < 0.3:
            self.waiting.append(self.future.pop(0))
        self._interrupt()
        self.check()
        self.step_i += 1
        live = any(s is not None for s in self.slots)
        self.turn += 1
        if (self.pa is not None or self.waiting) and (self.turn % 2 == 1 or not live) and self._prefill_turn():
            self.check()
            return
        if not live:
            return
        self._gather()
        w, self.waiting = self.waiting, []
        self.step_i -= 1
        VC.FakeRunner.step(self)
        self.waiting = w
        self.check()

    def run(self, max_steps=20000):
        for _ in range(max_steps):
            if not self.future and not self.waiting and self.pa is None and all(s is None for s in self.slots):
                return self.out
            self.step()
        raise AssertionError("runner did not finish")


def _workload(lanes, chunk, seed):
    rng = random.Random(7919 * lanes + 31 * chunk + seed)
    dev = PK.PackedChunkDevice(lanes) if lanes >= 3 else CH.ChunkDevice(lanes)
    m = CH.Chunked(dev, lanes=lanes, depth=K, speculative=True, max_model_len=4096, vocab=V)
    dev.m = m
    run = PluginRunner(m, lanes, chunk, rng)
    reqs = []
    for i in range(5 * lanes):
        kw = {"temperature": 1.0, "seed": rng.randrange(1, 999)} if rng.random() < 0.5 else {}
        if rng.random() < 0.3:
            kw["ignore_eos"] = True
        reqs.append(VC.Req(f"r{i}", VC.prompt(1000 * seed + 10 * lanes + i, rng.randrange(8, 60)),
                           max_tokens=rng.randrange(1, 50), **kw))
    run.future = list(reqs)
    out = run.run()
    for q in reqs:
        want = VC.expected(q)
        if q.rid in run.cancelled:
            assert out[q.rid] == want[: len(out[q.rid])], q.rid
        else:
            assert out[q.rid] == want, q.rid
    assert m.partial is None and all(lane is None for lane in m.slot_lane)
    assert run.plug._req_state_slot == {}
    return run, m


@pytest.mark.parametrize("lanes", [1, 2, 3, 4])
@pytest.mark.parametrize("chunk", [7, 16])
def test_plugin_slots_and_adapter_agree_under_chunked_traffic(resident, lanes, chunk):
    runs = [_workload(lanes, chunk, seed) for seed in range(6)]
    chunks = sum(r.chunk_steps for r, _ in runs)
    assert chunks > 0
    if lanes == 4:
        cycles = set().union(*(r.cycles for r, _ in runs))
        assert any(3 in c for c in cycles) and any(4 in c for c in cycles), cycles
        assert sum(m.counters["lane_swaps"] for _, m in runs) > 0
        assert sum(m.counters["prefill_aborted"] for _, m in runs) > 0
