# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N54 S3b host part, no device: 3-4 packed lanes (note "2026-12-25 - nc95 n54 paged pool and four streams" §10.13).

- The adapter (tools/nc95_vllm_core): every step's speculating lanes are 0..n-1 (forced ride-along, EOS / 2R lanes sit
  out, lanes swap to pack), on the fake device and runner of test_vllm_core_no_device: the tokens are the B=1 bench's,
  with greedy / sampled / host-sampled requests, EOS, ignore_eos (a lane that sat out rejoins), stop ids, changed drafts,
  and the queue bound (< 2R at a step; <= 2K with full drafts).
- Lane swaps through the prefix cache: the adapter on the cache device of test_vllm_prefix_no_device (each spec step
  asserts the lane's state holds exactly its history, each prefill that the state holds the cached prefix) and on the
  chunk device of test_n54_chunked_prefill_no_device (a prompt under way moves between chunks); PrefixCache.swap_lanes
  on the pooled host fake (records, points, image marks, a prompt under way, idle release after a move).
- The backend (tools/nc95_vllm.NC95DeviceBackend): one lanes decoder per live count, the N52 key plan at open (4
  step_s + 4 chain_h at 4 lanes), the packed step refusal, swap_lanes (one-way for an empty lane, cache / loading
  relabel, both lanes' decoder inputs dropped); model.swap_lane_states on fake tensors; the launcher limits.

    PYTHONPATH=$PWD python -m pytest models/demos/blackhole/nc95/tests/test_n54_packed_lanes_no_device.py
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.nc95.tests import test_n54_chunked_prefill_no_device as CH
from models.demos.blackhole.nc95.tests import test_vllm_core_no_device as VC
from models.demos.blackhole.nc95.tests import test_vllm_prefix_no_device as PX
from models.demos.blackhole.nc95.tests.test_n54_idle_lanes_no_device import PooledOps
from models.demos.blackhole.nc95.tests.test_prefix_cache_no_device import SEG, _toks
from models.demos.blackhole.nc95.tools import nc95_vllm_core as core
from models.demos.blackhole.nc95.tt import paged_pool as S
from models.demos.blackhole.nc95.tt import prefix_cache as PC

fake_types = VC.fake_types  # the plugin value types (autouse fixture)
K, V, R = VC.K, VC.V, VC.K + 1


def expected(req, eos_every=0):
    """the bench's tokens (test_vllm_core_no_device.expected with the device's EOS rate)"""
    s = 0 if not req.sampled else req.seed
    hist, out = list(req.prompt), []
    while True:
        t = VC.truth(hist, s, eos_every)
        out.append(t)
        hist.append(t)
        if (t == core.EOS and not req.ignore_eos) or t in req.stop_ids or len(out) >= req.max_tokens:
            return out


class PackedChecks:
    """spec_step checks of the packed rule, against the adapter's records (self.m)"""

    m = None

    def _packed(self, steps):
        lanes = sorted(steps)
        assert lanes == list(range(len(lanes))), ("not packed", lanes)
        qs = getattr(self, "queues", None)
        if qs is None:
            qs = self.queues = []
        for lane in lanes:  # (a lane whose verify its queue does not cover steps even with EOS queued: vLLM needs the
            # bonus row; only lanes riding along are kept from stepping past EOS)
            req = self.m.reqs[lane]
            assert req is not None and req.lane == lane and req.mode == "spec"
            assert len(req.queue) < 2 * R, (lane, req.queue)
            qs.append(len(req.queue))
        for lane, req in enumerate(self.m.reqs):  # a speculating lane sits out only for EOS or the 2R cap
            if req is not None and req.mode == "spec" and lane not in steps:
                assert core.EOS in req.queue or len(req.queue) >= 2 * R, (lane, req.queue)


class PackedDevice(PackedChecks, VC.FakeDevice):
    def spec_step(self, steps):
        self._packed(steps)
        return super().spec_step(steps)


def make(lanes, eos_every=0, accept=0.7):
    dev = PackedDevice(lanes, eos_every=eos_every, accept=accept)
    m = core.NC95VLLMAdapter(dev, lanes=lanes, depth=K, speculative=True, max_model_len=4096, vocab=V)
    dev.m = m
    return m, dev


# ---------------------------------------------------------------------------------------------- the adapter
def _workload(lanes, eos_every, corrupt, seed):
    rng = random.Random(1000 * lanes + 10 * seed + eos_every)
    m, dev = make(lanes, eos_every=eos_every)
    run = VC.FakeRunner(m, lanes, corrupt_drafts=corrupt, rng=rng)
    reqs = []
    for i in range(4 * lanes):
        kw = {"temperature": 1.0, "seed": rng.randrange(1, 999)} if rng.random() < 0.5 else {}
        if rng.random() < 0.25:
            kw["ignore_eos"] = True
        if rng.random() < 0.2:
            kw["stop_ids"] = (3 + rng.randrange(V - 3),)
        reqs.append(VC.Req(f"r{i}", VC.prompt(100 * seed + i, rng.randrange(8, 40)), max_tokens=rng.randrange(1, 70), **kw))
        run.add(reqs[-1])
    out = run.run()
    for q in reqs:
        assert out[q.rid] == expected(q, eos_every), q.rid
    assert max(dev.queues) < 2 * R
    if corrupt == 0.0:
        assert max(dev.queues) <= 2 * K  # full drafts: the forced lanes' queues stay short (§10.13 I)
    assert any(n >= 3 for n in (len(x[1]) for x in dev.log if x[0] == "spec"))
    return m


@pytest.mark.parametrize("lanes", [3, 4])
@pytest.mark.parametrize("eos_every", [0, 17])
@pytest.mark.parametrize("corrupt", [0.0, 0.3])
def test_packed_lanes_give_the_bench_tokens(lanes, eos_every, corrupt):
    """greedy and device-sampled requests arriving and ending at different times, some ignoring EOS (they sit out with
    EOS queued, then rejoin), stop ids: every token is the bench's; each step's lanes are 0..n-1. Over 6 workloads:
    lanes swapped, lanes rode along (changed drafts), lanes sat out with EOS queued (EOS)"""
    c = sum((_workload(lanes, eos_every, corrupt, seed).counters for seed in range(6)), core.Counter())
    assert c["lane_swaps"] > 0
    assert c["ride_along"] > 0 or corrupt == 0.0
    assert c["packed_out_eos"] > 0 or eos_every == 0


@pytest.mark.parametrize("lanes", [3, 4])
def test_host_sampled_neighbour_steps_and_the_cap(lanes):
    """a host-sampled request (penalties) beside speculating ones: vLLM's steps are ordinary decodes (no drafts), the
    speculating lanes answer from their queues, sit out at 2R and rejoin; every token is the bench's"""
    m, dev = make(lanes, accept=0.5)
    run = VC.FakeRunner(m, lanes)
    reqs = [VC.Req(f"g{i}", VC.prompt(10 + i, 20 + i), max_tokens=500 + 10 * i) for i in range(lanes - 1)]
    for q in reqs:
        run.add(q)
    for _ in range(5):  # their prefill (device-sampled params) and a few speculative steps first
        run.step()
    assert "verify" in run.kinds
    reqs.append(VC.Req("h", VC.prompt(1, 12), max_tokens=400, penalty=0.4))
    run.add(reqs[-1])
    out = run.run()
    for q in reqs:
        assert out[q.rid] == expected(q), q.rid
    assert m.counters["packed_out_cap"] > 0 and max(dev.queues) < 2 * R
    assert m.counters["plain_logits_steps"] > 0


def test_a_lone_stream_on_a_higher_lane_moves_to_lane_0():
    """the only speculating stream steps on lane 0 (one[0]: the B=1 decoder): a stream admitted on lane 2 swaps down"""
    m, dev = make(3)
    run = VC.FakeRunner(m, 3)
    a, b, c = (VC.Req(x, VC.prompt(i, 10), max_tokens=n) for i, (x, n) in enumerate([("a", 3), ("b", 3), ("c", 40)]))
    for q in (a, b, c):
        run.add(q)
    out = run.run()
    assert all(out[q.rid] == expected(q) for q in (a, b, c))
    late = [x for x in dev.log if x[0] == "spec"][-5:]
    assert all(x[1] == (0,) for x in late)  # c alone at the end, on lane 0
    assert ("swap", 0, 2) in dev.log or ("swap", 1, 2) in dev.log


def test_two_lanes_keep_the_unpacked_rule():
    """B = 2 is not packed (run 5's rule): a lone step on lane 1 runs lane 1's own decoder, no swap"""
    m, dev = VC.make(lanes=2)
    assert not m.packed
    run = VC.FakeRunner(m, 2)
    a, b = VC.Req("a", VC.prompt(1, 10), max_tokens=2), VC.Req("b", VC.prompt(2, 10), max_tokens=50)
    run.add(a)
    run.add(b)
    out = run.run()
    assert out["b"] == VC.expected(b)
    assert ("spec", (1,)) in dev.log and not any(x[0] == "swap" for x in dev.log)


# ---------------------------------------------------------------------------------------------- with the prefix cache
class PackedCacheDevice(PackedChecks, PX.CacheDevice):
    """the cache device (StateOps state per lane + a real PrefixCache) whose lane swap moves the fake device state with
    the records, as NC95DeviceBackend.swap_lanes does"""

    def swap_lanes(self, a, b):
        super().swap_lanes(a, b)
        st = self.ops.st
        st[a], st[b] = st[b], st[a]
        self.cache.swap_lanes(a, b)

    def spec_step(self, steps):
        self._packed(steps)
        return super().spec_step(steps)


@pytest.mark.parametrize("lanes", [3, 4])
@pytest.mark.parametrize("seed", range(4))
def test_conversations_follow_their_lanes_through_swaps(lanes, seed):
    """multi-turn conversations, continued / stripped / new, short stops: lanes swap to pack, the cache's records move
    with them; every step's state assertion holds (the lane's state is its history), every prefill's too (the cached
    start is the lane's), the tokens are the bench's, and continued conversations still reuse their own history"""
    rng = random.Random(77 * lanes + seed)
    dev = PackedCacheDevice(lanes, budget=rng.choice([20_000, 1 << 40]))
    m = core.NC95VLLMAdapter(dev, lanes=lanes, depth=K, speculative=True, max_model_len=8000, vocab=V)
    dev.m = m
    convs = [VC.prompt(50 + i, rng.randrange(20, 90)) for i in range(lanes + 1)]
    for rnd in range(6):
        batch = []
        for i in rng.sample(range(len(convs)), lanes):
            kw = {"temperature": 1.0, "seed": rng.randrange(1, 1000)} if rng.random() < 0.3 else {}
            batch.append((i, VC.Req(f"r{rnd}.{i}", list(convs[i]), max_tokens=rng.choice([1, 3, 6, 15, 40]), **kw)))
        r = VC.FakeRunner(m, lanes)
        for _, q in batch:
            r.add(q)
        outs = r.run()
        for i, q in batch:
            assert outs[q.rid] == expected(q), (rnd, i)
            x = rng.random()
            if x < 0.7:
                convs[i] = convs[i] + outs[q.rid] + PX.user(rnd + i, rng.randrange(1, 20))
            elif x < 0.85:
                convs[i] = convs[i] + PX.user(rnd * 7 + i, rng.randrange(1, 20))
            else:
                convs[i] = VC.prompt(500 + 10 * rnd + i, rng.randrange(20, 90))
    assert m.counters["lane_swaps"] > 0 and dev.cache.stats.get("swaps", 0) == m.counters["lane_swaps"]
    assert PX.modes(dev).count("own") >= 3


def test_a_moved_conversation_continues_on_its_new_lane():
    m, dev = (lambda d: (core.NC95VLLMAdapter(d, lanes=3, depth=K, speculative=True, max_model_len=8000, vocab=V), d))(
        PackedCacheDevice(3))
    dev.m = m
    a, b, c = VC.prompt(1, 40), VC.prompt(2, 44), VC.prompt(3, 48)
    r = VC.FakeRunner(m, 3)
    for q in (VC.Req("a", a, max_tokens=2), VC.Req("b", b, max_tokens=2), VC.Req("c", c, max_tokens=30)):
        r.add(q)
    out = r.run()
    lane_c = [lane for lane, P, *_ in dev.decisions if P == len(c)][0]
    assert lane_c == 2 and m.counters["lane_swaps"] >= 1  # admitted on lane 2, stepped alone on lane 0
    now = next(lane for lane in range(3) if dev.cache.lanes[lane] is not None and len(dev.cache.lanes[lane].tokens) > 60)
    assert now != lane_c
    c2 = c + out["c"] + PX.user(3, 7)
    r = VC.FakeRunner(m, 3)
    q = VC.Req("c2", c2, max_tokens=5)
    r.add(q)
    assert r.run()["c2"] == expected(q)
    assert dev.decisions[-1][:3] == (now, len(c2), "own")


class PackedChunkDevice(PackedChecks, CH.ChunkDevice):
    def swap_lanes(self, a, b):
        super().swap_lanes(a, b)
        la, lb = self.loading.pop(a, None), self.loading.pop(b, None)
        if la is not None:
            self.loading[b] = la
        if lb is not None:
            self.loading[a] = lb

    def spec_step(self, steps):
        self._packed(steps)
        return super().spec_step(steps)


@pytest.mark.parametrize("lanes", [3, 4])
@pytest.mark.parametrize("chunk", [7, 16])
def test_prompts_under_way_move_with_their_lane(CH_resident, lanes, chunk):
    dev = PackedChunkDevice(lanes)
    m = CH.Chunked(dev, lanes=lanes, depth=K, speculative=True, max_model_len=4096, vocab=V)
    dev.m = m
    run = CH.ChunkRunner(m, lanes, chunk)
    reqs = [VC.Req(f"q{i}", VC.prompt(30 + i, 20 + 9 * i), max_tokens=[5, 40, 12, 60, 8, 30][i % 6], ignore_eos=True)
            for i in range(2 * lanes)]
    for q in reqs:
        run.add(q)
    out = run.run()
    for q in reqs:
        assert out[q.rid] == VC.expected(q), q.rid
    assert m.counters["lane_swaps"] > 0 and run.chunk_steps > 0 and m.partial is None


@pytest.fixture
def CH_resident(monkeypatch):
    monkeypatch.setenv(core.TRACE_RESIDENT_ENV, "1")
    monkeypatch.setattr(core, "residency_built", lambda: True)


# ---------------------------------------------------------------------------------------------- PrefixCache.swap_lanes
class SwapOps(PooledOps):
    """the pooled host fake with the backend's swap: the lanes' states and table rows trade places"""

    def swap(self, a, b):
        self.st[a], self.st[b] = self.st[b], self.st[a]
        self.pool.swap(a, b)


def _turn(ops, cache, lane, prompt, n_new):
    if lane in ops.pool.lanes:
        ops.pool.set_busy(lane)
    t0, _, d = cache.prefill(lane, prompt, mtp=True)
    gen = [t0] + [5000 + (len(prompt) + i) % 900 for i in range(n_new - 1)]
    v = None
    for i in range(1, len(gen), 3):
        v = ops.decode(lane, gen[i : i + 3])
    cache.end_turn(lane, gen, gen, v)
    ops.pool.set_idle(lane)
    return gen, d


def test_cache_swap_moves_records_points_and_marks():
    ops = SwapOps(3, 1 + 80)
    c = PC.PrefixCache(ops, 3, SEG, budget=1 << 40)
    ops.cache = c
    convs = [_toks(300 + 70 * i, 40 + i) for i in range(3)]
    gens = [_turn(ops, c, i, convs[i], 7)[0] for i in range(3)]
    pts = {i: sorted(e.point.h for e in c.store.lane_points(i)) for i in range(3)}
    rec = {i: list(c.lanes[i].tokens) for i in range(3)}
    c.kv_base[0] = ["image0", 64]
    ops.swap(0, 2)
    c.swap_lanes(0, 2)
    assert [list(c.lanes[i].tokens) for i in range(3)] == [rec[2], rec[1], rec[0]]
    assert sorted(e.point.h for e in c.store.lane_points(0)) == pts[2]
    assert sorted(e.point.h for e in c.store.lane_points(2)) == pts[0]
    assert c.kv_base[2] == ["image0", 64] and c.kv_base[0] is None
    c.kv_base[2] = None
    # each conversation's follow-up continues on the lane that now holds it (the fake's prefill asserts the state)
    for i, lane in ((2, 0), (0, 2), (1, 1)):
        follow = convs[i] + gens[i] + _toks(20, 90 + i)
        assert c.decide(lane, follow, mtp=True).mode == "own"
        _, d = _turn(ops, c, lane, follow, 4)
        assert (d.mode, d.start) == ("own", len(convs[i]) + len(gens[i]) - 1)  # (the last token pending)
    ops.pool.check()


def test_idle_release_after_a_swap_spills_the_moved_history():
    ops = SwapOps(3, 1 + 22)  # 1,408 rows: a third 600-row chat takes an idle lane back
    c = PC.PrefixCache(ops, 3, SEG, budget=1 << 40)
    ops.cache = c
    a, b = _toks(600, 1), _toks(500, 2)
    ga, _ = _turn(ops, c, 2, a, 6)
    _turn(ops, c, 1, b, 6)
    ops.swap(0, 2)  # lane 2's idle history (A) moves to lane 0
    c.swap_lanes(0, 2)
    assert set(ops.pool.idle) == {0, 1} and 2 not in ops.pool.lanes
    _turn(ops, c, 2, _toks(600, 3), 4)  # needs blocks: the idle lane used longest ago (A, now on lane 0) goes
    wh = [e.point.where for e in c.store.entries.values()]
    # A's points (moved to lane 0) all went to the host; the new chat's own points stay on lane 2, B's on lane 1
    assert ops.released[0] == (0, 605) and "lane:0" not in wh
    assert [e.point.where for e in c.store.entries.values() if e.point.h == 605] == ["host"]
    _, d = _turn(ops, c, 0, a + ga + _toks(30, 4), 3)  # A's follow-up restores from the host
    assert (d.mode, d.start) == ("host", 605)
    ops.pool.check()


def test_a_prompt_under_way_moves_between_chunks():
    ops, c = CH._cache(lanes=3)
    p = _toks(5 * SEG + 37, 7)
    assert c.begin(1, p, mtp=True, stop=2 * SEG + 5) is None
    ops.st[1], ops.st[2] = ops.st[2], ops.st[1]
    c.swap_lanes(1, 2)
    assert 2 in c.partial and 1 not in c.partial and c.partial[2].lane == 2
    r = c.advance(2, stop=4 * SEG)
    assert r is None
    t0, _, d = c.advance(2)
    assert d.mode == "cold" and c.lanes[2] is not None and c.lanes[1] is None
    hs = sorted(e.point.h for e in c.store.lane_points(2))
    assert hs[:4] == [SEG, 2 * SEG, 3 * SEG, 4 * SEG] and not c.store.lane_points(1)  # grid points saved under lane 2


# ---------------------------------------------------------------------------------------------- pool
def test_pool_swap_and_move():
    pool = S.SharedBlockPool(30, 64, 1024, lanes=4)
    for lane, rows in ((0, 100), (2, 300)):
        pool.admit(lane)
        pool.ensure(lane, rows)
    pool.set_idle(2)
    ids0, ids2, g = list(pool.lanes[0]), list(pool.lanes[2]), dict(pool.gen)
    pool.dirty = False
    pool.swap(0, 2)
    assert pool.lanes[0] == ids2 and pool.lanes[2] == ids0 and 0 in pool.idle and 2 not in pool.idle and pool.dirty
    assert pool.gen[0] == g[0] + 1 and pool.gen[2] == g[2] + 1
    pool.swap(3, 0)  # onto an empty row: a move
    assert 0 not in pool.lanes and pool.lanes[3] == ids2 and 3 in pool.idle
    pool.swap(1, 1)
    pool.in_flight = True
    with pytest.raises(S.PoolError, match="in flight"):
        pool.swap(0, 1)
    pool.in_flight = False
    with pytest.raises(S.PoolError, match="pool lanes 4"):
        pool.swap(0, 4)
    pool.check()


def test_packed_lookahead_and_reserve():
    assert S.packed_queue(2) == 5 and S.decode_rows_past_vllm(2, S.packed_queue(2)) == 5
    assert S.decode_rows_past_vllm(2) == 2  # the 1-2 lane rule (queue <= K)
    assert core.stream_reserve(2) == 2047 + 511  # the pad rows still rule at K = 2
    assert core.stream_reserve(200) == 2047 + 3 * 200 - 1


# ---------------------------------------------------------------------------------------------- launcher limits
def test_three_and_four_streams_need_the_paged_pool(monkeypatch):
    monkeypatch.delenv("NC95_KV_PAGED", raising=False)
    for n in (3, 4):
        d = core.spec_plan_decision("mtp", n, 2, 2)
        assert "NC95_KV_PAGED=1" in d["reject"]
        with pytest.raises(core.NC95VLLMError, match="NC95_KV_PAGED=1"):
            core.max_ctx_for(100_000, n)
    assert core.spec_plan_decision("mtp", 5, 2, 2)["reject"].startswith("nc95 serves --max-num-seqs 1 to 4")
    assert core.spec_plan_decision("mtp", 2, 2, 2) == {"k": 2}
    monkeypatch.setenv("NC95_KV_PAGED", "1")
    for n in (1, 2, 3, 4):
        assert core.spec_plan_decision("mtp", n, 2, 2) == {"k": 2}
    plan = core.shared_pool_plan(262_080, 4, 2, 2048, 524_288)
    assert plan["blocks"] == 256 and plan["budget"] == 256 * 2048 - 4 * (2047 + 511)
    with pytest.raises(core.NC95VLLMError, match="1 to 4 lanes"):
        core.NC95VLLMAdapter(VC.FakeDevice(5), lanes=5, depth=K, speculative=True, max_model_len=4096, vocab=V)
    with pytest.raises(core.NC95VLLMError, match="needs the MTP"):
        core.NC95VLLMAdapter(VC.FakeDevice(3), lanes=3, depth=K, speculative=False, max_model_len=4096, vocab=V)


def test_the_launcher_accepts_one_to_four_streams():
    import os
    import subprocess

    sh = os.path.join(os.path.dirname(core.__file__), "nc95_vllm_serve.sh")
    src = open(sh).read()
    assert '[[ ! "$max_num_seqs" =~ ^[1-4]$ ]]' in src
    assert 'if ((max_num_seqs > 2)) && [[ "${NC95_KV_PAGED:-0}" != 1 ]]; then' in src
    assert '[[ "$mtp" == 0 && "$max_num_seqs" != 1 ]]' in src
    # the guard lines alone, as bash runs them
    i, j = src.index('export NC95_KV_PAGED="${NC95_KV_PAGED:-1}"\n'), src.index('if ((user_spec)); then')
    guard = "mode=serve\n" + src[i:j].replace('if [[ "$mode" != offline ]]; then', "if true; then")
    for n, paged, rc in (("3", "1", 0), ("4", "1", 0), ("3", "0", 2), ("5", "1", 2), ("2", "0", 0)):
        p = subprocess.run(["bash", "-c", "set -euo pipefail\n" + guard + "\necho ok", "x", "--max-num-seqs", n],
                           env={"NC95_KV_PAGED": paged, "PATH": os.environ["PATH"]}, capture_output=True, text=True)
        assert p.returncode == rc, (n, paged, p.stderr)
    # N38 default launch (12-25): no --max-num-seqs is 4 streams with the pool (its default), 1 without it
    for paged, want in (("1", "4"), ("0", "1"), (None, "4")):
        env = {"PATH": os.environ["PATH"]} | ({} if paged is None else {"NC95_KV_PAGED": paged})
        p = subprocess.run(["bash", "-c", "set -euo pipefail\n" + guard + '\necho "$max_num_seqs"', "x"], env=env,
                           capture_output=True, text=True)
        assert p.returncode == 0 and p.stdout.split() == [want], (paged, p.stdout, p.stderr)


# ---------------------------------------------------------------------------------------------- the backend
@pytest.fixture
def wired(monkeypatch):
    from models.demos.blackhole.nc95.tests import test_vllm_backend_no_device as VB
    from models.demos.blackhole.nc95.tools import nc95_vllm as nv
    from models.demos.blackhole.nc95.tt import decode as D
    from models.demos.blackhole.nc95.tt import lanes as LN
    from models.demos.blackhole.nc95.tt import serving as SV
    from models.demos.blackhole.nc95.tt.fused import samp_ctl as SC

    VB.Rec.made = []

    class Multi(VB.Rec):
        def __init__(self, m, states, **kw):
            super().__init__(m, states, **kw)
            self.B, self.calls = len(states), []

        def step(self, t0s, drafts, ps, params=None, **kw):
            self.calls.append(list(t0s))
            return [[t] for t in t0s], [[1] * K for _ in t0s]

    class One(VB.Rec):
        def step(self, t0, drafts, p, params=None, **kw):
            self.calls = getattr(self, "calls", []) + [t0]
            return [t0], [1] * K

    monkeypatch.setattr(D, "SpecDecoder", One)
    monkeypatch.setattr(D, "Decoder", VB.Plain)
    monkeypatch.setattr(LN, "LaneSpecDecoder", Multi)
    monkeypatch.setattr(SC, "SharedLaws", VB.Laws)
    monkeypatch.setattr(LN, "SHARED_LAWS", True)
    monkeypatch.setenv("NC95_VLLM_PREFIX_CACHE", "0")
    opened = {}

    def fake_open(m, states, decs, **kw):
        opened.update(decs=decs, **kw)
        return {"seg": 2048}

    monkeypatch.setattr(SV, "open_serving", fake_open)

    def make(lanes, open_serving=True):
        made = []
        m = SimpleNamespace(new_state=lambda mtp: made.append(1) or {"mtp": mtp, "lane": len(made) - 1},
                            prefill_seg=lambda: 2048, mesh="mesh", d=SimpleNamespace(vocab=131072), tp=2, swaps=[])

        def swap(a, b, one_way=False):  # model.swap_lane_states: the table rows trade places too
            m.swaps.append((a, b, one_way))
            pool = getattr(m, "_pools", None)
            if pool is not None:
                la, lb = pool.pool.lanes.pop(a["lane"], None), pool.pool.lanes.pop(b["lane"], None)
                if la is not None:
                    pool.pool.lanes[b["lane"]] = la
                if lb is not None:
                    pool.pool.lanes[a["lane"]] = lb
            return 7

        m.swap_lane_states = swap
        return nv.NC95DeviceBackend(m, lanes, K, True, open_serving=open_serving), opened, Multi, One

    return make


def test_one_lanes_decoder_per_live_count_and_the_key_plan(wired):
    be, opened, Multi, One = wired(4)
    assert be.packed and sorted(be.multi_n) == [2, 3, 4] and be.multi_n[4] is be.multi
    assert [d.B for d in be._multis()] == [2, 3, 4]
    assert all(d.args[1] == be.states[: d.B] for d in be._multis())  # lanes 0..n-1
    assert opened["decs"] == [be.one[0], *be._multis(), be.plain[0]] and opened["swaps"] is True
    rec = opened["record"]
    assert rec[0] is be.one[0] and rec[1:4] == [(be.one[l], "chain") for l in (1, 2, 3)] and rec[4:] == be._multis()
    # N52's key plan: step_s from one[0] and the 3 lanes decoders, chain_h from the 4 B=1 decoders
    assert sum(not isinstance(x, tuple) for x in rec) == 4 and sum(isinstance(x, tuple) or x is be.one[0] for x in rec) == 4
    be2, opened2, *_ = wired(2)
    assert not be2.packed and list(be2.multi_n) == [2] and opened2["record"] == [*be2.one, be2.multi]


def test_packed_steps_pick_the_live_counts_decoder(wired):
    be, *_ = wired(4, open_serving=False)
    for n in (2, 3, 4):
        res = be.spec_step({l: (10 + l, [1] * K, 100, None) for l in range(n)})
        assert sorted(res) == list(range(n)) and be.multi_n[n].calls[-1] == [10 + l for l in range(n)]
    assert be.spec_step({0: (5, [1] * K, 9, None)}) == {0: ([5], [1] * K)}
    for bad in ({1: (5, [1] * K, 9, None)}, {0: (1, [1] * K, 9, None), 2: (1, [1] * K, 9, None)}):
        with pytest.raises(core.NC95VLLMError, match="packed lanes"):
            be.spec_step(bad)


def test_backend_swap_relabels_and_copies_one_way_into_an_empty_lane(wired, monkeypatch):
    be, *_ = wired(3, open_serving=False)
    m = be.m
    m._pools = SimpleNamespace(pool=SimpleNamespace(lanes={0: [1], 2: [2, 3]}))
    be.cache = PC.PrefixCache(SwapOps(3, 1 + 8), 3, SEG)
    be.cache.lanes[2] = PC.LaneState([1, 2, 3], 2, True)
    be.loading = {0: {"n0": 1, "s0": 0}}
    changed = []
    monkeypatch.setattr(be, "_state_changed", changed.append)
    be.swap_lanes(1, 2)  # lane 1 holds nothing: lane 2's state is copied into it
    assert m.swaps == [(be.states[1], be.states[2], True)]
    assert be.cache.lanes[1].tokens == [1, 2, 3] and be.cache.lanes[2] is None and sorted(changed) == [1, 2]
    be.swap_lanes(0, 2)  # lane 0: a prompt under way, lane 2 now empty
    assert m.swaps[-1] == (be.states[2], be.states[0], True) and be.loading == {2: {"n0": 1, "s0": 0}}
    m._pools.pool.lanes = {0: [1], 1: [2]}
    be.swap_lanes(0, 1)  # both hold something: a two-way swap
    assert m.swaps[-1][2] is False and be.stats["swaps"] == 3
    be.swap_lanes(0, 0)
    assert be.stats["swaps"] == 3 and [e["one_way"] for e in be.stats["swap_events"]] == [True, True, False]


def test_state_change_drops_every_lanes_decoders_inputs(wired):
    be, *_ = wired(4, open_serving=False)
    be.laws = None
    for d in [*be._multis(), be.one[2], be.plain[2]]:
        d._dev_next = (1, (2,))
    be._state_changed(2)
    assert all(d._dev_next is None for d in [*be._multis(), be.one[2], be.plain[2]])


# ---------------------------------------------------------------------------------------------- model.swap_lane_states
class FT:
    """a fake device tensor: a list of values with a shape"""

    def __init__(self, vals, dtype="bf16"):
        self.vals, self.shape, self.dtype, self.layout = list(vals), (1, len(vals)), dtype, "tile"

    def memory_config(self):
        return "dram"


@pytest.fixture
def fake_ttnn(monkeypatch):
    from models.demos.blackhole.nc95.tt import model as M

    log = {"alloc": 0, "free": 0, "copies": 0}

    def copy(src, dst):
        log["copies"] += 1
        dst.vals = list(src.vals)

    def alloc(shape, dtype, layout, mesh, mc):
        log["alloc"] += 1
        return FT([None] * shape[1], dtype)

    def free(t):
        log["free"] += 1

    monkeypatch.setattr(M.ttnn, "copy", copy)
    monkeypatch.setattr(M.ttnn, "allocate_tensor_on_device", alloc)
    monkeypatch.setattr(M.ttnn, "deallocate", free)
    monkeypatch.setattr(M.ttnn, "Shape", lambda s: tuple(s))
    return M, log


def _fake_model(M, pool):
    m = SimpleNamespace(layers={0: {"kind": "gdp"}, 1: {"kind": "dsa"}, 2: {"kind": "gdp"}}, mesh="mesh",
                        paged_shared_blocks=8, _kv_warm=False,
                        _pools=SimpleNamespace(pool=pool, synced=0))
    m._pools.sync = lambda: setattr(m._pools, "synced", m._pools.synced + 1)
    m.lane_tensors = lambda st: M.NC95Device.lane_tensors(m, st)
    return m


def _state(M, lane, tag, snap=True):
    def gdp():
        s = {"fused": True, "S": FT([tag, 1]), "win": FT([tag, 2])}
        if snap:
            s.update(snap=FT([tag, 3, 3]), hist=FT([tag, 4]))
        return s

    pv = SimpleNamespace(lane=lane)
    return {"pos": 100 + lane, "lane": lane, "h_last_buf": FT([tag, 9]),
            "layers": {0: gdp(), 1: {"k": FT([tag, 5]), "v": FT([tag, 6]), "pv": pv, "kvp": "shared"}, 2: gdp()},
            "mtp": {"k": FT([tag, 7]), "v": FT([tag, 8]), "pv": pv, "kvp": "shared"}}


def _vals(M, m, st):
    return [t.vals for t in M.NC95Device.lane_tensors(m, st)]


def test_swap_lane_states_trades_contents_rows_and_positions(fake_ttnn):
    M, log = fake_ttnn
    pool = S.SharedBlockPool(20, 64, 512, lanes=4)
    for lane, rows in ((0, 70), (3, 200)):
        pool.admit(lane)
        pool.ensure(lane, rows)
    ids0, ids3 = list(pool.lanes[0]), list(pool.lanes[3])
    m = _fake_model(M, pool)
    a, b = _state(M, 0, "A"), _state(M, 3, "B")
    va, vb = _vals(M, m, a), _vals(M, m, b)
    assert len(va) == 2 * 4 + 2 * 2 + 1  # GDP S / win / snap / hist x 2, small K / V x 2 (target + MTP), h_last_buf
    n = M.NC95Device.swap_lane_states(m, a, b)
    assert _vals(M, m, a) == vb and _vals(M, m, b) == va and n == 3 * len(va)
    assert (a["pos"], b["pos"]) == (103, 100) and pool.lanes[0] == ids3 and pool.lanes[3] == ids0
    assert m._pools.synced == 1 and log["alloc"] == log["free"] >= 1  # scratch per shape, all freed
    assert a["layers"][1]["kvp"] == "shared" and a["lane"] == 0  # the shared caches and table rows stay put
    c = _state(M, 1, "C")
    with pytest.raises(ValueError, match="still holds blocks"):
        M.NC95Device.swap_lane_states(m, a, c, one_way=True)  # lane 0 holds blocks: no one-way copy onto it
    M.NC95Device.swap_lane_states(m, c, a, one_way=True)  # into empty lane 1
    assert _vals(M, m, c) == vb and pool.lanes[1] == ids3 and 0 not in pool.lanes and c["pos"] == 103


def test_swap_lane_states_refuses_flat_caches_and_mismatched_states(fake_ttnn):
    M, _ = fake_ttnn
    m = _fake_model(M, S.SharedBlockPool(20, 64, 512, lanes=4))
    a, b = _state(M, 0, "A"), _state(M, 1, "B", snap=False)
    with pytest.raises(ValueError, match="tensors"):
        M.NC95Device.swap_lane_states(m, a, b)
    del a["layers"][1]["pv"]
    with pytest.raises(ValueError, match="NC95_KV_PAGED=1"):
        M.NC95Device.lane_tensors(m, a)


def test_record_resident_chain_entries():
    """the open's recording: a (SpecDecoder, "chain") entry runs start, step, start (chain_h captured at the second
    start, no step key); anything else as an entry is refused"""
    from models.demos.blackhole.nc95.tt import residency as RS
    from models.demos.blackhole.nc95.tt import serving as SV

    class Spec(SV.SpecDecoder):
        def __init__(self):
            self.dev, self.use_trace, self.smax, self.R, self.k, self.traces, self.calls = True, True, 64, 3, 2, {}, []

        def start(self, g, p):
            self.calls.append("start")
            return [1, 1]

        def step(self, t0, drafts, p, params=None):
            self.calls.append("step")
            return [t0], [1, 1]

    m = SimpleNamespace(mesh="mesh", d=SimpleNamespace(dim=8))
    st = SimpleNamespace(stats={"captures": 0})
    orig = (SV._g0, SV.ttnn.synchronize_device, RS.state)
    try:
        SV._g0, SV.ttnn.synchronize_device, RS.state = (lambda m: None), (lambda mesh: None), (lambda m: st)
        full, chain = Spec(), Spec()
        out = SV.record_resident(m, [full, (chain, "chain")])
        assert full.calls == ["start", "step", "start", "step"] and chain.calls == ["start", "step", "start"]
        assert set(out) == {"0:Spec", "1:Spec:chain"}
        with pytest.raises(ValueError, match="'chain' takes a SpecDecoder"):
            SV.record_resident(m, [(SimpleNamespace(), "chain")])
    finally:
        SV._g0, SV.ttnn.synchronize_device, RS.state = orig


# ------------------------------------------------------------------------------- the card tools' driver (LaneDriver)
def _f(hist):
    return (sum(hist[-3:]) * 31 + len(hist)) % 997 + 3  # never EOS (2)


class _DrvState(dict):
    pass


class _DrvModel:
    """a model whose lane state is its token history: a step's tokens are a function of the state it reads, so a
    stream whose state did not move with it (or moved onto the wrong lane) gives other tokens"""

    def __init__(self, lanes):
        self.lanes, self.swaps = lanes, []

    def reset_state(self, st):
        st["hist"] = []

    def prefill(self, toks, st, seg=None, mtp=True, params=None):
        st["hist"] = list(toks)
        t0 = _f(st["hist"])
        st["hist"].append(t0)
        return t0, None

    def swap_lane_states(self, sa, sb, one_way=False):
        self.swaps.append((sa["lane"], sb["lane"], one_way))
        if one_way:
            sa["hist"], sb["hist"] = list(sb["hist"]), list(sb["hist"])
        else:
            sa["hist"], sb["hist"] = sb["hist"], sa["hist"]
        return 1

    def release_traces(self, force=False):
        pass


def _emit_n(st):
    return 1 + len(st["hist"]) % 3  # 1..3 tokens a step (accepted drafts + 1)


class _DrvOne:
    def __init__(self, st, log):
        self.st, self.log, self.traces, self.warm = st, log, {}, True

    def start(self, g_last, P):
        return []

    def step(self, tok, drafts, p, params=None):
        assert self.st["hist"][-1] == tok and len(self.st["hist"]) - 1 == p, "the lane's state is not this stream's"
        self.log.append(("one", self.st["lane"]))
        out = []
        for _ in range(_emit_n(self.st)):
            out.append(_f(self.st["hist"]))
            self.st["hist"].append(out[-1])
        return out, []


class _DrvGroup:
    def __init__(self, states, log):
        self.states, self.log, self.traces, self.warm = states, log, {}, True

    def step(self, toks, drafts, ps, params=None):
        assert len(toks) == len(self.states)
        self.log.append(("group", tuple(st["lane"] for st in self.states)))
        em = []
        for st, tok, p in zip(self.states, toks, ps):
            assert st["hist"][-1] == tok and len(st["hist"]) - 1 == p, "the lane's state is not this stream's"
            out = []
            for _ in range(_emit_n(st)):
                out.append(_f(st["hist"]))
                st["hist"].append(out[-1])
            em.append(out)
        return em, [[] for _ in em]


def _driver(lanes):
    from models.demos.blackhole.nc95.tt.lanes import LaneDriver

    d = LaneDriver.__new__(LaneDriver)
    d.m, d.spec, d.seg, d.use_trace, d.B, d.laws, d.cache = _DrvModel(lanes), True, None, True, lanes, None, None
    d.states = [_DrvState(lane=l, hist=[]) for l in range(lanes)]
    log = d.steplog = []
    d.one = [_DrvOne(st, log) for st in d.states]
    d.multi = _DrvGroup(d.states, log)
    d.packed = lanes > 2
    d.multi_n = {n: _DrvGroup(d.states[:n], log) for n in range(2, lanes)} if d.packed else {}
    if d.packed:
        d.multi_n[lanes] = d.multi
    d.swaps, d.smax, d.log = [], 1 << 20, []
    return d


def _ref(req):
    hist = list(req["tokens"])
    gen = []
    while len(gen) < req["max_new"]:
        gen.append(_f(hist))
        hist.append(gen[-1])
    return gen


@pytest.mark.parametrize("lanes", [3, 4])
def test_lane_driver_packs_live_lanes(lanes):
    """the card tools' LaneDriver at 3-4 lanes: requests of different lengths end at different times; every group step
    runs on lanes 0..n-1 (the first n states), a lone stream on lane 0's B=1 decoder, holes filled by slot swaps
    (one way onto an empty lane); every request's tokens are its own stream's"""
    d = _driver(lanes)
    rng = random.Random(lanes)
    reqs = [{"id": f"r{i}", "tokens": [rng.randrange(3, 900) for _ in range(rng.randrange(5, 30))],
             "max_new": rng.randrange(5, 80)} for i in range(3 * lanes)]
    out = {s["id"]: s["gen"] for s in d.run(reqs)}
    # and a fresh driver where the low lanes end first (lane 0's request shortest): holes below the live lanes
    d2 = _driver(lanes)
    tail = [{"id": f"t{i}", "tokens": [7 + i] * (4 + i), "max_new": 6 + 25 * i} for i in range(lanes)]
    out.update({s["id"]: s["gen"] for s in d2.run(tail)})
    for r in reqs + tail:
        assert out[r["id"]] == _ref(r), r["id"]
    assert d2.swaps and any(ow for _, _, ow in d2.swaps)
    for kind, ls in d.steplog + d2.steplog:
        assert (kind == "one" and ls == 0) or (kind == "group" and ls == tuple(range(len(ls)))), (kind, ls)
    assert {len(ls) for k, ls in d.steplog + d2.steplog if k == "group"} >= {2, lanes}


def test_lane_driver_two_lanes_unpacked():
    d = _driver(2)
    reqs = [{"id": "a", "tokens": [5, 6, 7], "max_new": 3}, {"id": "b", "tokens": [8, 9], "max_new": 40}]
    out = {s["id"]: s["gen"] for s in d.run(reqs)}
    assert all(out[r["id"]] == _ref(r) for r in reqs)
    assert not d.swaps and ("one", 1) in d.steplog
