# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of N54 S3a chunked prefill (vLLM chunked prefill, one prompt under way; q38fn W18 option W).

Model side: model.chunk_passes (a chunk ending at `stop` runs the whole prompt's plan passes ending at or below it;
the next chunk resumes exactly the remaining plan, so the chunks together run the unchunked passes).
Cache side: PrefixCache.begin / advance / abort on the host fake of test_prefix_cache_no_device (its prefill asserts
the state holds exactly the prompt's prefix before every call), extended with the `stop` keyword.
"""

import random

import pytest

from models.demos.blackhole.nc95.tests.test_prefix_cache_no_device import ROOM, SEG, FakeOps, _t0, _toks
from models.demos.blackhole.nc95.tt import prefix_cache as PC
from models.demos.blackhole.nc95.tt.model import chunk_passes, plan_continue


class ChunkOps(FakeOps):
    """FakeOps whose prefill takes stop (model.NC95Device.prefill's N54 S3a keyword)."""

    def prefill(self, lane, tokens, mtp, params, hook, stop=None):
        s = self.st[lane]
        start, P = s["pos"], len(tokens)
        passes = chunk_passes(P, start, self.seg, self.room, stop)
        self.calls.append(("prefill", lane, start, P, stop, len(passes)))
        if not passes:  # a chunk below the first pass end: computes nothing, touches nothing
            return None, None
        assert list(s["gdp"][0]) == tokens[:start], "GDP state is not the prompt's prefix"
        assert s["kv"][:start] == tokens[:start], "KV rows are not the prompt's prefix"
        if mtp:
            assert all(x is None or x == t for x, t in zip(s["dr"][: max(0, start - 1)], tokens[1:start])), "drafter rows"
            self.stale = start > 0 and (len(s["dr"]) < start or s["dr"][start - 1] != tokens[start])
            if self.stale:
                del s["dr"][start - 1 :]
                s["dr"].append(None)
        done = passes[-1][0] + passes[-1][1] + passes[-1][2] == P
        t0 = _t0(tokens) if done else None
        hist = list(s["gdp"][1])
        for a, f, n, F in passes:
            b = a + f + n
            del s["kv"][a + f :]
            s["kv"] += tokens[a + f : b]
            if mtp:
                del s["dr"][a + f :]
                s["dr"] += tokens[a + f + 1 : b + 1] if b < P else tokens[a + f + 1 : P] + [t0]
            hist.append((a, f, n, F))
            s["gdp"] = (tuple(tokens[:b]), tuple(hist))
            s["pos"] = b
            if hook is not None and b < P:
                hook(b)
        if not done:
            return None, None
        s["pending"], s["snaps"] = t0, None
        return t0, "g"


def _cache(lanes=2, **kw):
    ops = ChunkOps(lanes)
    return ops, PC.PrefixCache(ops, lanes, SEG, budget=kw.pop("budget", 1 << 40), **kw)


def _chunked(c, lane, prompt, chunk, mtp=True, first=0):
    """vLLM's chunks [first + k*chunk, ...) of the whole prompt (vLLM does not know the cached start)"""
    P = len(prompt)
    e = min(P, first + chunk)
    r = c.begin(lane, prompt, mtp=mtp, stop=e)
    while r is None:
        e = min(P, e + chunk)
        r = c.advance(lane, stop=e)
    return r


# ---------------------------------------------------------------------------------------------- chunk_passes


@pytest.mark.parametrize("seed", range(4))
def test_chunks_concatenate_to_the_unchunked_plan(seed):
    rng = random.Random(seed)
    for _ in range(300):
        P = rng.randrange(2, 3000)
        start = rng.randrange(0, P)
        whole = plan_continue(P, start, SEG, ROOM)
        got, pos = [], start
        stops = sorted({rng.randrange(1, P + 1) for _ in range(rng.randrange(1, 8))} | {P})
        for stop in stops:
            if stop <= pos:  # a chunk ending at or below the position reached: nothing to run
                assert pos == P or chunk_passes(P, pos, SEG, ROOM, stop) == []
                continue
            ps = chunk_passes(P, pos, SEG, ROOM, stop)
            assert all(a + f + n <= stop for a, f, n, _ in ps)
            got += ps
            if ps:
                pos = ps[-1][0] + ps[-1][1] + ps[-1][2]
        assert got == whole and pos == P


def test_a_stop_below_the_first_pass_end_runs_nothing():
    assert chunk_passes(1000, 0, SEG, ROOM, 100) == []
    assert chunk_passes(1000, 0, SEG, ROOM, 128) == [(0, 0, 128, 128)]
    assert chunk_passes(1000, 300, SEG, ROOM, 383) == []  # the off-grid first pass ends at the grid point 384
    assert chunk_passes(1000, 300, SEG, ROOM, None) == plan_continue(1000, 300, SEG, ROOM)


# ---------------------------------------------------------------------------------------------- PrefixCache


@pytest.mark.parametrize("chunk", [64, 128, 200, 384])
def test_chunked_cold_prefill_equals_the_whole_one(chunk):
    prompt = _toks(1000, 1)
    ow, cw = _cache()
    t_w, _, d_w = cw.prefill(0, prompt, mtp=True)
    oc, cc = _cache()
    t_c, _, d_c = _chunked(cc, 0, prompt, chunk)
    assert (t_c, d_c.mode) == (t_w, d_w.mode) == (_t0(prompt), "cold")
    assert oc.st[0] == ow.st[0], "the chunked state differs from the unchunked one"
    assert sorted(cc.store.entries) == sorted(cw.store.entries)  # same grid + prompt points
    assert cc.lanes[0] == cw.lanes[0] and not cc.partial
    assert cc.stats["prefills"] == 1 and cc.stats["chunks"] >= 1


def test_chunked_continuation_from_a_cached_prefix():
    ops, c = _cache()
    a = _toks(700, 2)
    c.prefill(0, a, mtp=True)
    c.prefill(0, _toks(300, 3), mtp=True)  # lane 0 takes another history: A spilled
    a2 = a + _toks(900, 4)
    # vLLM chunks from 0: the chunks below the cached start (700) compute nothing (W30's no-op intermediate chunks)
    n0 = len(ops.calls)
    t0, _, d = _chunked(c, 1, a2, 256)
    assert (d.mode, d.start) == ("host", 700) and t0 == _t0(a2)
    runs = [x for x in ops.calls[n0:] if x[0] == "prefill"]
    assert [x[5] for x in runs[:2]] == [0, 0] and runs[2][2] == 700  # stops 256, 512: nothing; 768: from 700
    assert ops.st[1]["gdp"][0] == tuple(a2)


def test_a_second_begin_on_the_lane_is_refused():
    _, c = _cache()
    c.begin(0, _toks(900, 5), mtp=True, stop=256)
    with pytest.raises(AssertionError, match="already under way"):
        c.begin(0, _toks(900, 6), mtp=True, stop=256)
    with pytest.raises(AssertionError, match="prompt under way"):
        c.prefill(0, _toks(900, 6), mtp=True)
    with pytest.raises(AssertionError, match="prompt under way"):
        c.end_turn(0, [1])
    with pytest.raises(AssertionError, match="prompt under way"):
        c.release_idle(0)


@pytest.mark.parametrize("mtp", [False, True])
def test_abort_keeps_only_written_rows_and_a_restart_continues(mtp):
    ops, c = _cache()
    p = _toks(1000, 7)
    assert c.begin(0, p, mtp=mtp, stop=300) is None  # passes to 256
    assert c.advance(0, stop=600) is None  # to 512
    assert ops.st[0]["pos"] == 512
    assert c.abort(0) == 512 and not c.partial
    L = c.lanes[0]
    assert L.pos == 512 and L.tokens == p[:513]
    assert all(e.point.h <= 512 for e in c.store.entries.values()), "a point claims rows the prompt never wrote"
    # the preempted request restarts from 0 (vLLM recompute): the lane continues its own rows, the state is checked
    t0, _, d = _chunked(c, 0, p, 384, mtp=mtp)
    assert (d.mode, d.start) == ("own", 512) and (d.drafter == "ok" or not mtp) and t0 == _t0(p)
    assert ops.st[0]["gdp"][1] == tuple(plan_continue(1000, 0, SEG, ROOM)), "the restart did not resume the cold plan"


def test_abort_before_any_pass_forgets_a_cold_lane():
    ops, c = _cache()
    p = _toks(1000, 8)
    assert c.begin(0, p, mtp=True, stop=50) is None
    assert c.abort(0) == 0 and c.lanes[0] is None and not c.store.lane_points(0)
    assert c.abort(0) == 0  # nothing under way: no-op


def test_a_failed_chunk_forgets_the_lane():
    ops, c = _cache()
    p = _toks(1000, 9)
    c.begin(0, p, mtp=True, stop=300)
    real = ops.prefill

    def boom(*a, **k):
        raise RuntimeError("pass failed")

    ops.prefill = boom
    with pytest.raises(RuntimeError):
        c.advance(0, stop=600)
    ops.prefill = real
    assert not c.partial and c.lanes[0] is None and not c.store.lane_points(0)
    assert c.last_decision is not None and c.last_decision.mode == "cold"


def test_decode_on_another_lane_between_chunks_leaves_the_loading_lane_alone():
    ops, c = _cache()
    b = _toks(400, 10)
    t0b, _, _ = c.prefill(1, b, mtp=True)
    p = _toks(1000, 11)
    c.begin(0, p, mtp=True, stop=256)
    for k, stop in enumerate((512, 768, 900)):
        before = {key: (list(v) if isinstance(v, list) else v) for key, v in ops.st[0].items()}
        ops.decode(1, [6000 + k, 6100 + k], True)  # lane 1 speculates between lane 0's chunks
        assert ops.st[0] == before
        assert c.advance(0, stop=stop) is None
    t0, _, d = c.advance(0, stop=1000)
    assert t0 == _t0(p) and ops.st[0]["gdp"][0] == tuple(p)


@pytest.mark.parametrize("seed", range(4))
def test_random_chunked_workload_matches_unchunked(seed):
    """the same request sequence (some aborted mid-way and restarted), chunked vs whole: same tokens, same final states"""
    rng = random.Random(500 + seed)
    ow, cw = _cache()
    oc, cc = _cache()
    bases = [_toks(rng.randrange(300, 1500), 600 + seed * 10 + i) for i in range(3)]
    for _ in range(20):
        lane = rng.randrange(2)
        base = rng.choice(bases)
        prompt = base[: rng.randrange(1, len(base))] + _toks(rng.randrange(1, 400), rng.randrange(10**6))
        chunk = rng.choice([64, 128, 256, 1000])
        if rng.random() < 0.25 and len(prompt) > chunk:  # preempted mid-way, then restarted (chunked side only)
            if cc.begin(lane, prompt, mtp=True, stop=chunk) is None:
                cc.abort(lane)
        tw, _, _ = cw.prefill(lane, prompt, mtp=True)
        tc, _, _ = _chunked(cc, lane, prompt, chunk)
        assert tw == tc == _t0(prompt)
        assert oc.st[lane]["gdp"][0] == ow.st[lane]["gdp"][0] == tuple(prompt)
        assert oc.st[lane]["kv"][: len(prompt)] == prompt
        # drafter rows: right or stale (None: acceptance only); which rows are stale depends on the cached starts
        assert all(x is None or x == t for x, t in zip(oc.st[lane]["dr"], prompt[1:] + [tc]))


# ---------------------------------------------------------------------------------------------- the vLLM adapter
# The fake runner of test_vllm_core_no_device, scheduling as the plugin does with prefill_reads_whole_sequence (one
# prefilling request; while its prompt is partial only its next chunk is scheduled, the decodes interleave 1:1:
# decode_interleave_prefill_steps 1 / decode_interleave_decode_steps 1).
import torch  # noqa: E402

from models.demos.blackhole.nc95.tests import test_vllm_core_no_device as VC  # noqa: E402
from models.demos.blackhole.nc95.tools import nc95_vllm_core as core  # noqa: E402

fake_types = VC.fake_types  # the plugin value types (autouse fixture)


class ChunkDevice(VC.FakeDevice):
    """FakeDevice with the chunk API: a chunk records the scheduled end; the lane's history is untouched until the
    chunk that ends the prompt (whose prefill must continue exactly the chunks' prompt)."""

    def __init__(self, lanes, **kw):
        super().__init__(lanes, **kw)
        self.loading = {}

    def prefill_chunk(self, lane, prompt, stop):
        self.log.append(("chunk", lane, stop))
        old = self.loading.get(lane)
        assert old is None or (old[0] == list(prompt) and stop > old[1]), "a chunk that does not continue the prompt"
        assert stop < len(prompt)
        self.loading[lane] = (list(prompt), stop)

    def abort_prefill(self, lane):
        self.log.append(("abort", lane))
        self.loading.pop(lane, None)

    def prefill(self, lane, prompt, params, spec, logits):
        ld = self.loading.pop(lane, None)
        assert ld is None or ld[0] == list(prompt), "the last chunk is another prompt"
        return super().prefill(lane, prompt, params, spec, logits)


class Chunked(core.NC95VLLMAdapter):
    model_capabilities = core.capabilities({"NC95_KV_PAGED": "1"})


class Unchunked(core.NC95VLLMAdapter):
    """the declarations without the paged pool, whatever this process's environment (the base class reads it at import:
    the suite also runs with NC95_KV_PAGED=1)"""

    model_capabilities = core.capabilities({})


class ChunkRunner(VC.FakeRunner):
    def __init__(self, model, lanes, chunk, **kw):
        super().__init__(model, lanes, **kw)
        self.chunk, self.pa, self.turn = chunk, None, 0
        self.chunk_steps = 0

    def _prefill_turn(self):
        if self.pa is None:
            free = [s for s in range(self.lanes) if self.slots[s] is None]
            if not free:
                return False
            self.pa = [free[0], self.waiting.pop(0), 0]
        slot, req, done = self.pa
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
        self.slots[slot] = req
        self.out[req.rid] = []
        t = int(res[0, 0].argmax()) if sp is None else int(res[0, 0])
        self._commit(slot, [t], {})
        self.drafts[slot], self.counts[slot] = [], 1
        self._finish()
        return True

    def step(self):
        self.step_i += 1
        live = any(s is not None for s in self.slots)
        self.turn += 1
        if (self.pa is not None or self.waiting) and (self.turn % 2 == 1 or not live) and self._prefill_turn():
            return
        if not live:
            return
        w, self.waiting = self.waiting, []
        self.step_i -= 1  # FakeRunner.step counts the step again
        super().step()
        self.waiting = w

    def run(self, max_steps=5000):
        for _ in range(max_steps):
            if not self.waiting and self.pa is None and all(s is None for s in self.slots):
                return self.out
            self.step()
        raise AssertionError("runner did not finish")


def _make(lanes=2):
    dev = ChunkDevice(lanes)
    m = Chunked(dev, lanes=lanes, depth=VC.K, speculative=True, max_model_len=4096, vocab=VC.V)
    return m, dev


@pytest.fixture
def resident(monkeypatch):
    monkeypatch.setenv(core.TRACE_RESIDENT_ENV, "1")
    monkeypatch.setattr(core, "residency_built", lambda: True)  # (N52 is merged under S3a; not yet in this tree)


def test_capabilities_only_with_the_paged_pool():
    assert core.capabilities({}) == core.BASE_CAPABILITIES
    c = core.capabilities({"NC95_KV_PAGED": "1"})
    assert c["supports_chunked_prefill"] and c["prefill_reads_whole_sequence"]
    assert {k: v for k, v in c.items() if k not in ("supports_chunked_prefill", "prefill_reads_whole_sequence")} == {
        k: v for k, v in core.BASE_CAPABILITIES.items() if k != "supports_chunked_prefill"}


def test_chunked_prefill_needs_trace_residency(monkeypatch):
    monkeypatch.delenv(core.TRACE_RESIDENT_ENV, raising=False)
    monkeypatch.setattr(core, "residency_built", lambda: True)
    with pytest.raises(core.NC95VLLMError, match="NC95_TRACE_RESIDENT=1"):
        _make()
    monkeypatch.setenv(core.TRACE_RESIDENT_ENV, "1")
    monkeypatch.setattr(core, "residency_built", lambda: False)
    with pytest.raises(core.NC95VLLMError, match="tt/residency.py"):
        _make()
    Unchunked(ChunkDevice(1), lanes=1, depth=VC.K, speculative=True, max_model_len=4096, vocab=VC.V)


@pytest.mark.parametrize("chunk", [7, 16, 1000])
def test_chunked_newcomer_while_another_lane_decodes_gives_the_bench_tokens(resident, chunk):
    m, dev = _make()
    run = ChunkRunner(m, 2, chunk)
    a = VC.Req("a", VC.prompt(1, 20), max_tokens=60, ignore_eos=True)
    b = VC.Req("b", VC.prompt(2, 50), max_tokens=30, ignore_eos=True)
    run.add(a)
    run.add(b)
    out = run.run()
    assert out["a"] == VC.expected(a) and out["b"] == VC.expected(b)
    if chunk < 50:
        # a's decode steps ran between b's chunks; no decode named b's slot while it loaded
        kinds = [x[0] for x in dev.log]
        first, last = kinds.index("chunk"), len(kinds) - 1 - kinds[::-1].index("chunk")
        assert "spec" in kinds[first:last] and run.chunk_steps >= 2
        assert m.counters["prefill_chunked"] >= 1 and m.counters["prefill_chunks"] == run.chunk_steps
    assert m.partial is None


def test_second_prompt_while_one_is_under_way_is_a_contract_error(resident):
    m, dev = _make()
    p1, p2 = VC.prompt(3, 40), VC.prompt(4, 30)
    m.prefill_forward(tokens=torch.tensor([p1]), prompt_lens=[16], start_pos=[0], sequence_lens=[40], empty_slots=[0])
    with pytest.raises(core.NC95VLLMError, match="under way"):
        m.prefill_forward(tokens=torch.tensor([p2]), prompt_lens=[30], start_pos=[0], sequence_lens=[30],
                          empty_slots=[1], sampling_params=VC.FakeRunner(m, 2)._params([VC.Req("x", p2)]))
    with pytest.raises(core.NC95VLLMError, match="does not continue"):  # a gap in the chunks
        m.prefill_forward(tokens=torch.tensor([p1]), prompt_lens=[40], start_pos=[20], sequence_lens=[40],
                          empty_slots=[0])
    with pytest.raises(core.NC95VLLMError, match="continues no prompt"):
        Chunked(ChunkDevice(2), lanes=2, depth=VC.K, speculative=True, max_model_len=4096,
                vocab=VC.V).prefill_forward(tokens=torch.tensor([p1]), prompt_lens=[40], start_pos=[16],
                                            sequence_lens=[40], empty_slots=[0])


def test_unchunked_adapter_refuses_a_chunk():
    m = Unchunked(ChunkDevice(1), lanes=1, depth=VC.K, speculative=True, max_model_len=4096, vocab=VC.V)
    p = VC.prompt(5, 40)
    with pytest.raises(core.NC95VLLMError, match="not declared|prefill_reads_whole_sequence"):
        m.prefill_forward(tokens=torch.tensor([p]), prompt_lens=[16], start_pos=[0], sequence_lens=[40], empty_slots=[0])
    with pytest.raises(core.NC95VLLMError, match="from 0 only"):  # (without sequence_lens a chunk from 0 looks whole)
        m.prefill_forward(tokens=torch.tensor([p]), prompt_lens=[40], start_pos=[16], empty_slots=[0])


def test_release_mid_prompt_aborts_and_frees_the_lane(resident):
    m, dev = _make()
    p = VC.prompt(6, 40)
    m.prefill_forward(tokens=torch.tensor([p]), prompt_lens=[16], start_pos=[0], sequence_lens=[40], empty_slots=[1])
    lane = m.partial.lane
    assert lane not in [l for l in range(2) if m._free(l)]  # the loading lane is taken
    m.release_request(1)  # vLLM aborted the request
    assert m.partial is None and ("abort", lane) in dev.log and m.counters["prefill_aborted"] == 1
    assert m._free(lane)


def test_preempted_restart_from_zero_aborts_then_starts_again(resident):
    m, dev = _make()
    p = VC.prompt(7, 40)
    kw = dict(tokens=torch.tensor([p]), sequence_lens=[40], empty_slots=[0])
    m.prefill_forward(prompt_lens=[16], start_pos=[0], **kw)
    m.prefill_forward(prompt_lens=[32], start_pos=[16], **kw)
    m.prefill_forward(prompt_lens=[16], start_pos=[0], **kw)  # recomputed from 0 on the same slot
    assert ("abort", 0) in dev.log and m.partial.done == 16 and m.counters["prefill_aborted"] == 1
    sp = VC.FakeRunner(m, 2)._params([VC.Req("x", p)])
    out = m.prefill_forward(prompt_lens=[40], start_pos=[16], sampling_params=sp, **kw)
    assert int(out[0, 0]) == VC.truth(p, 0) and m.partial is None and m.reqs[0] is not None


def test_slot_remap_moves_the_prompt_under_way(resident):
    m, dev = _make()
    p = VC.prompt(8, 40)
    m.prefill_forward(tokens=torch.tensor([p]), prompt_lens=[16], start_pos=[0], sequence_lens=[40], empty_slots=[1])
    m.apply_remap([1, 0])
    assert m.partial.slot == 0


def test_open_check_refuses_chunking_when_one_pass_does_not_fit_beside_the_table():
    nv = pytest.importorskip("models.demos.blackhole.nc95.tools.nc95_vllm")
    from types import SimpleNamespace

    from models.demos.blackhole.nc95.tt.model import PREFILL_SEG_FRAC, prefill_need_mb

    need = prefill_need_mb(8192)
    assert abs(need - 1048.6) < 0.1  # the coordinator's number

    def dev(largest_mb, resident=True):
        rb = PREFILL_SEG_FRAC * largest_mb
        return SimpleNamespace(emb_dev=SimpleNamespace(resident=resident), _budgets=lambda: (rb, rb + 805))

    largest, got = nv.require_resident_prefill_fit(dev(1600.0), 8192)
    assert abs(largest - 1600.0) < 1e-6 and got == need
    with pytest.raises(core.NC95VLLMError, match=r"720\.5 MB .* 1048\.6 MB"):  # today's 262k open (N33)
        nv.require_resident_prefill_fit(dev(720.5), 8192)
    assert nv.require_resident_prefill_fit(dev(10.0, resident=False), 8192) is None


# ---------------------------------------------------------------------------------------------- on the shared pool
from models.demos.blackhole.nc95.tests import test_n54_idle_lanes_no_device as IL  # noqa: E402


class PooledChunkOps(IL.PooledOps):
    """the idle-lane tests' pooled fake with the chunk keyword: a chunk grows the lane's table for its passes only"""

    def prefill(self, lane, tokens, mtp, params, hook, stop=None):
        for a, f, n, F in chunk_passes(len(tokens), self.st[lane]["pos"], self.seg, self.room, stop):
            self.grow(lane, min(a + F, self.room))
        return ChunkOps.prefill(self, lane, tokens, mtp, params, hook, stop=stop)


def _pooled(nblocks):
    ops = PooledChunkOps(2, nblocks)
    cache = PC.PrefixCache(ops, 2, SEG, budget=1 << 40)
    ops.cache = cache
    return ops, cache


def test_chunks_beside_a_growing_decode_on_the_shared_pool():
    """lane 1 decodes (and grows) between lane 0's chunks: lane 0's table always covers every row it wrote before the
    next writes (the pass's padded rows are grown first), its state is untouched by the decodes, no dry pool"""
    ops, c = _pooled(1 + 48)  # 3,072 rows
    b = _toks(500, 40)
    ops.pool.admit(1)
    t0b, _, _ = c.prefill(1, b, mtp=True)
    p = _toks(1500, 41)
    gen = [6000 + i for i in range(60)]
    r, stop, i = c.begin(0, p, mtp=True, stop=256), 256, 0
    while r is None:
        pos = ops.st[0]["pos"]
        assert ops.pool.covers(0, 0, pos) and 0 not in ops.pool.idle
        before = {k: (list(v) if isinstance(v, list) else v) for k, v in ops.st[0].items()}
        ops.decode(1, gen[i : i + 3])
        i += 3
        assert ops.st[0] == before
        ops.pool.check()
        stop = min(len(p), stop + 256)
        r = c.advance(0, stop=stop)
    assert r[0] == _t0(p) and ops.st[0]["gdp"][0] == tuple(p)
    assert ops.pool.stats["dry"] == 0 and ops.pool.covers(0, 0, len(p))
    ops.pool.check()


def test_an_aborted_prompt_goes_idle_and_its_rows_come_back_from_the_host():
    """abort mid-chunks: the lane keeps exactly the written rows (idle, reclaimable); when another stream takes its
    blocks they go to the host with no point past the written rows, and the restarted prompt restores them (rows
    checked by the fake) instead of prefilling them again"""
    ops, c = _pooled(1 + 24)  # 1,536 rows
    p = _toks(1200, 50)
    ops.pool.admit(0)
    assert c.begin(0, p, mtp=True, stop=700) is None  # passes to 640
    assert c.abort(0) == 640
    assert all(e.point.h <= 640 for e in c.store.entries.values())
    ops.pool.set_idle(0)  # the backend's hand-back of an own continuation (_lane_idle: kv_idle)
    ops.pool.admit(1)
    c.prefill(1, _toks(1100, 51), mtp=True)  # needs lane 0's blocks
    assert [l for l, _ in ops.released] == [0] and ops.released[0][1] == 640
    assert all(e.point.h <= 640 for e in c.store.entries.values() if e.point.where == "host")
    ops.pool.set_idle(1)
    t0, _, d = c.prefill(0, p, mtp=True)
    assert (d.mode, d.start) == ("host", 640) and t0 == _t0(p)
    assert ops.pool.stats["dry"] == 0 and ops.pool.stats["sync_spill"] == 0
    ops.pool.check()


# ------------------------------------------------------------------------------ with N53 device grammars (on 78fd2d68)
from models.demos.blackhole.nc95.tests import test_n53_grammar_no_device as G  # noqa: E402


class GChunkDevice(ChunkDevice, G.GDevice):
    """the chunk API over N53's grammar fake (masked spec steps, host-drawn first token of a structured request)"""


class GChunkRunner(ChunkRunner):
    """ChunkRunner whose request holds its slot from the prompt's last chunk on, as vLLM's: the grammar front then sees
    a structured prefill (host-sampled first token) on the chunk that ends the prompt"""

    def _prefill_turn(self):
        if self.pa is None:
            free = [s for s in range(self.lanes) if self.slots[s] is None]
            if not free:
                return False
            self.pa = [free[0], self.waiting.pop(0), 0]
        if self.pa[2] + self.chunk >= len(self.pa[1].prompt):
            self.slots[self.pa[0]] = self.pa[1]
        return super()._prefill_turn()


@pytest.mark.parametrize("structured", [{"s"}, {"a", "s"}])
@pytest.mark.parametrize("chunk", [7, 16])
def test_grammar_request_loads_in_chunks_while_another_stream_speculates(resident, structured, chunk):
    """a structured request prefills in chunks on one lane while the other lane's stream speculates (plain or itself
    structured, its steps masked); each request's tokens are its unchunked grammar truth, the loading lane's decoders
    are untouched until its last chunk, and the structured request speculates once it decodes"""
    dev = GChunkDevice(2)
    m = Chunked(dev, lanes=2, depth=VC.K, speculative=True, max_model_len=4096, vocab=VC.V)
    assert m.device_grammar_enabled
    f = G.Front(m, structured)
    run = f.run = GChunkRunner(f, 2, chunk)
    a = VC.Req("a", VC.prompt(11, 6), temperature=1.0, seed=7, max_tokens=60)  # one call (below a chunk)
    s = VC.Req("s", VC.prompt(12, 50), temperature=1.0, seed=8, max_tokens=40)
    run.add(a)
    run.add(s)
    out = run.run()
    for r in (a, s):
        assert out[r.rid] == G.want(r, structured, 0, f.host_first), r.rid
    log = dev.log
    chunks = [i for i, x in enumerate(log) if x[0] == "chunk"]
    assert len(chunks) == run.chunk_steps >= 2 and all(log[i][1] == log[chunks[0]][1] for i in chunks)
    lane = log[chunks[0]][1]
    between = log[chunks[0]:chunks[-1]]
    assert any(x[0] == "spec" for x in between)  # the other stream speculated between the chunks
    assert all(lane not in x[1] for x in between if x[0] == "spec")  # never the loading lane
    after = log[chunks[-1]:]
    assert any(x[0] == "spec" and lane in x[1] and lane in x[2] for x in after)  # s decodes masked and speculates
    assert m.counters["masked_steps"] > 5 and m.counters["prefill_chunked"] == 1 and m.partial is None
    assert m.counters["plain_id_steps"] == m.counters["plain_logits_steps"] == 0
