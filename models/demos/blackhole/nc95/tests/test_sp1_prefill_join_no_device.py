# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of SP1: several short prompts prefilled in lockstep, and the answer how much a prompt has left.

  - tt/prefill_join: who joins (total tokens, rows alive at once, a prompt that would reuse an earlier member's points);
  - tt/stream.Plan with several users: one upload per layer, the buffer freed only after the last user;
  - PrefixCache.prefill_group over N34's host fake: states, points and answers as one prompt after another;
  - the backend and the adapter: outputs per row, starts after all passes, a failed group, an abort, the switches off;
  - NC95Device.prefill_group on stubs: every prompt runs a block before any runs the next one.
"""

from __future__ import annotations

import logging
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.demos.blackhole.nc95.tests.test_prefix_cache_no_device import ROOM, SEG, FakeOps, _t0, _toks
from models.demos.blackhole.nc95.tools import nc95_vllm_core as core
from models.demos.blackhole.nc95.tt import prefill_join as PJ
from models.demos.blackhole.nc95.tt import prefix_cache as PC
from models.demos.blackhole.nc95.tt import stream as ST
from models.demos.blackhole.nc95.tt.model import plan_continue

nv = pytest.importorskip("models.demos.blackhole.nc95.tools.nc95_vllm")


# ------------------------------------------------------------------------------------------------------- the rule
def cand(tokens, start=0, forms=None):
    return PJ.Candidate(tokens, start, forms or tuple(p[3] for p in plan_continue(len(tokens), start, SEG, ROOM)))


RULE = PJ.Rule(max_tokens=100, max_rows=SEG, grid=SEG, max_prompts=4)


def test_the_limits_of_a_group():
    a, b = cand(_toks(40, 1), forms=(64,)), cand(_toks(60, 2), forms=(64,))
    assert RULE.admits([], cand(_toks(3000, 3)))  # alone: anything
    assert RULE.admits([a], b)  # exactly 100 tokens, 128 rows
    assert not RULE.admits([a], cand(_toks(61, 2), forms=(64,)))
    assert not RULE.admits([a, cand(_toks(1, 4), forms=(32,))], cand(_toks(1, 5), forms=(64,)))  # 160 rows
    ones = [cand(_toks(1, 10 + i), forms=(32,)) for i in range(5)]
    assert RULE.admits(ones[:3], ones[3]) and not RULE.admits(ones[:4], ones[4])


def test_only_the_tokens_left_count():
    long = _toks(1000, 6)
    assert cand(long, 960).left == 40
    assert RULE.admits([cand(long, 960)], cand(_toks(60, 7), forms=(64,)))


def test_rows_alive_at_once_are_the_largest_round():
    assert PJ.round_rows([]) == 0
    assert PJ.round_rows([(64, 32), (32,), (32, 64, 128)]) == 128
    assert PJ.round_rows([(64, 32), (32,), (32, 64)]) == 128


def test_a_prompt_that_would_reuse_an_earlier_ones_points_stays_out():
    base = _toks(300, 8)
    a = cand(base)  # leaves points at 128, 256 and 300
    assert PJ.gives_longer_start(a, cand(base + _toks(5, 9)), SEG)  # its end
    assert PJ.gives_longer_start(a, cand(base[:200] + _toks(50, 9)), SEG)  # its grid point 128
    assert not PJ.gives_longer_start(a, cand(base[:100] + _toks(50, 9)), SEG)  # no point below 100
    assert not PJ.gives_longer_start(a, cand(base[:200] + _toks(50, 9), start=128), SEG)  # has it already
    assert PJ.gives_longer_start(a, cand(base[:290] + _toks(50, 9), start=128), SEG)  # 256 is longer
    # points at or below the earlier prompt's own start are in the cache already: nothing new
    assert not PJ.gives_longer_start(cand(base, 256), cand(base[:290] + _toks(50, 9)), SEG)
    # the same prompt twice: its end is the whole prompt, which leaves nothing to compute; the grid point counts
    assert PJ.gives_longer_start(a, cand(list(base)), SEG)
    assert not PJ.gives_longer_start(cand(base[:100]), cand(base[:100]), SEG)


@pytest.mark.parametrize("seed", range(3))
def test_a_longer_start_is_what_the_cache_would_find(seed):
    """against the cache itself: B's start with and without A's prefill before it"""
    rng = random.Random(seed)
    for _ in range(60):
        base = _toks(700, rng.randrange(1000))
        a = base[: rng.randrange(1, 700)]
        b = base[: rng.randrange(1, 700)] + _toks(rng.randrange(0, 200), 5000 + rng.randrange(1000))
        cache = PC.PrefixCache(FakeOps(2), 2, SEG, budget=1 << 40)
        before = cache.decide(1, b, True).start
        cache.prefill(0, a, mtp=True)
        assert PJ.gives_longer_start(cand(a), cand(b, before), SEG) == (cache.decide(1, b, True).start > before)


@pytest.mark.parametrize("n", [0, 1, 4095, 4096, 4097, 9000])
def test_common_prefix(n):
    a = _toks(9000, 11)
    b = a[:n] + [1] + a[n + 1 :]
    assert PJ.common_prefix(a, b) == n and PJ.common_prefix(a[:n], a) == n


def test_switches():
    assert not PJ.switch("X", {}) and not PJ.switch("X", {"X": "0"}) and PJ.switch("X", {"X": "1"})
    with pytest.raises(ValueError):
        PJ.switch("X", {"X": "yes"})
    assert PJ.positive("X", 7, {}) == 7 and PJ.positive("X", 7, {"X": "9"}) == 9
    with pytest.raises(ValueError):
        PJ.positive("X", 7, {"X": "0"})


# ------------------------------------------------------------------------------------------------ the shared upload
def test_a_layer_is_uploaded_once_and_freed_after_its_last_user():
    order = list(range(9, 16))
    one, three = ST.Plan(order), ST.Plan(order)
    one.begin()
    three.begin(3)
    for o in order:
        one.weights(o)
        assert one.done(o)
        for user in range(3):
            three.weights(o)
            n = len(three.log)
            assert three.done(o) == (user == 2)
            assert user == 2 or len(three.log) == n, "the buffer was handed on before the last user"
    uploads = [a for a in three.log if a[0] == "upload"]
    assert [a[1] for a in uploads] == list(range(7))
    assert uploads == [a for a in one.log if a[0] == "upload"]
    assert [a for a in three.log if a[0] == "free"] == [a for a in one.log if a[0] == "free"]
    three.log.clear()
    one.log.clear()
    one.begin()
    three.begin()  # the next pass has one user again
    assert three.log == one.log and three.done(9) is True


def test_a_failed_group_leaves_no_user_count():
    p = ST.Plan([1, 2, 3])
    p.begin(2)
    p.weights(1)
    p.done(1)
    p.begin(2)
    assert p.done(1) is False and p.done(1) is True


# ---------------------------------------------------------------------------------------------------- the cache
class GroupOps(FakeOps):
    """N34's fake with the group call: each prompt's passes on its own lane, its first token drawn in its last round"""

    def __init__(self, lanes):
        super().__init__(lanes)
        self.fail = False
        self.kept = {}

    def pass_forms(self, P, start):
        return tuple(p[3] for p in plan_continue(P, start, self.seg, self.room))

    def prefill(self, lane, tokens, mtp, params, hook, stop=None):
        t0, _ = super().prefill(lane, tokens, mtp, params, hook)
        draw(t0, params)
        return t0, ("g", lane)

    def prefill_group(self, jobs, mtp):
        self.calls.append(("group", tuple(lane for lane, *_ in jobs)))
        rounds = [len(self.pass_forms(len(t), self.st[lane]["pos"])) for lane, t, _, _ in jobs]
        order = sorted(range(len(jobs)), key=lambda i: (rounds[i], i))
        out = [None] * len(jobs)
        for place, i in enumerate(order):
            lane, tokens, params, hook = jobs[i]
            if self.fail and place == 1:
                raise RuntimeError("pass failed")
            t0, g = self.prefill(lane, tokens, mtp, params, hook)
            if mtp:
                self.keep_g_last(lane, g)
            out[i] = (t0, place)
        return out

    def keep_g_last(self, lane, g):
        assert g == ("g", lane)
        self.kept[lane] = g


def draw(t0, params):
    """the model's host draw, which the backend taps for vLLM's logits"""
    from models.demos.blackhole.nc95.tt import sampling as SM

    if params is not None and not params.greedy and not params.device_ok:
        SM.host_sample(torch.nn.functional.one_hot(torch.tensor(t0), 4000).float(), params, 0)


def cache_of(lanes=4, **kw):
    ops = GroupOps(lanes)
    return ops, PC.PrefixCache(ops, lanes, SEG, budget=kw.pop("budget", 1 << 40), **kw)


def _history(caches, rng):
    """the same few conversations on every cache"""
    texts = [_toks(rng.randrange(100, 900), 40 + i) for i in range(5)]
    for i, t in enumerate(texts):
        for c in caches:
            c.prefill(i % 4, t, mtp=True)
    return texts


@pytest.mark.parametrize("seed", range(8))
def test_a_group_leaves_what_one_after_another_leaves(seed):
    rng = random.Random(seed)
    og, cg = cache_of()
    os_, cs = cache_of()
    texts = _history([cg, cs], rng)
    for _ in range(6):
        n = rng.randrange(2, 5)
        lanes = rng.sample(range(4), n)
        items = [(lane, rng.choice(texts)[: rng.randrange(1, 900)] + _toks(rng.randrange(1, 300), rng.randrange(9999)), None)
                 for lane in lanes]
        starts = [cg.decide(lane, t, True).start for lane, t, _ in items]
        if any(PJ.gives_longer_start(cand(items[i][1], starts[i]), cand(items[j][1], starts[j]), SEG)
               for j in range(n) for i in range(j)):
            continue
        got = cg.prefill_group(items, mtp=True)
        want = [cs.prefill(lane, t, mtp=True) for lane, t, _ in items]
        assert [r["t0"] for r in got] == [w[0] for w in want] == [_t0(t) for _, t, _ in items]
        assert [(r["decision"].mode, r["decision"].start) for r in got] == [(w[2].mode, w[2].start) for w in want]
        assert sorted(r["order"] for r in got) == list(range(n))
        assert og.st == os_.st and cg.lanes == cs.lanes and not cg.partial
        assert set(cg.store.entries) == set(cs.store.entries)
        assert {k: v for k, v in cg.stats.items() if not k.startswith("group")} == cs.stats
        assert og.kept.keys() >= set(lanes)


def test_a_failed_group_forgets_all_its_lanes_and_no_other():
    ops, c = cache_of()
    keep = _toks(300, 60)
    c.prefill(3, keep, mtp=True)
    c.prefill(0, _toks(300, 61), mtp=True)
    ops.fail = True
    with pytest.raises(RuntimeError):
        c.prefill_group([(0, _toks(300, 61) + [5], None), (1, _toks(50, 62), None)], mtp=True)
    assert not c.partial and c.lanes[0] is c.lanes[1] is None
    assert not c.store.lane_points(0) and not c.store.lane_points(1)
    assert c.lanes[3].tokens[:300] == keep and c.store.lane_points(3)


def test_a_prompt_that_no_longer_fits_runs_after_the_others():
    ops, c = cache_of()
    a, b = _toks(40, 63), _toks(500, 64)
    got = c.prefill_group([(0, a, None), (1, b, None)], mtp=True, fits=lambda forms: PJ.round_rows(forms) <= SEG)
    assert ("group", (0,)) in ops.calls and [r["order"] for r in got] == [0, 1]
    assert [r["t0"] for r in got] == [_t0(a), _t0(b)] and c.stats["group_late"] == 1
    assert set(ops.kept) == {0, 1}  # its drafter output too waits in the lane's buffer


# ------------------------------------------------------------------------------------------- what a prompt has left
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("seed", range(4))
def test_cached_start_is_the_best_decision(seed, strict):
    rng = random.Random(100 + seed)
    _, c = cache_of(strict_cold=strict)
    texts = _history([c], rng)
    before = list(c.store.entries), c.store.stats.lookups
    asks = []
    for _ in range(60):
        t = rng.choice(texts)[: rng.randrange(1, 900)] + _toks(rng.randrange(1, 60), rng.randrange(9999))
        free = rng.sample(range(4), rng.randrange(1, 5))
        start, point = c.cached_start(PC.PromptKeys(np.array(t, dtype=np.int32), SEG), free, True)
        assert point is None or point.point.h == start
        asks.append((t, free, start))
    assert (list(c.store.entries), c.store.stats.lookups) == before  # nothing was touched
    for t, free, start in asks:
        assert start == max(c.decide(lane, t, True).start for lane in free)


def test_a_held_point_is_not_evicted():
    ops, c = cache_of(budget=30_000)
    a = _toks(300, 70)
    c.prefill(0, a, mtp=True)
    c.prefill(0, _toks(200, 71), mtp=True)  # a's points go to the host with one image
    be = backend(ops, c)
    prompt = np.array(a + [9, 9], dtype=np.int32)
    assert be.tokens_left(prompt, [1]) == 2
    (held,) = c.store.held
    for i in range(12):  # far more than the budget holds
        c.prefill(2, _toks(300, 80 + i), mtp=True)
        c.prefill(3, _toks(300, 180 + i), mtp=True)
    assert c.store.stats.evicted and any(e is held for e in c.store.entries.values())
    _, _, d = c.prefill(1, prompt.tolist(), mtp=True)
    assert d.start == 300
    be.drop_holds()
    for i in range(12):
        c.prefill(2, _toks(300, 280 + i), mtp=True)
    assert not any(e is held for e in c.store.entries.values())


def test_a_prompts_keys_are_hashed_once(monkeypatch):
    ops, c = cache_of()
    a = _toks(900, 72)
    c.prefill(0, a, mtp=True)
    be = backend(ops, c)
    from models.demos.blackhole.nc95.tt import prefix as PX

    calls = []
    real = PX.chain_hash
    monkeypatch.setattr(PX, "chain_hash", lambda *x, **k: calls.append(1) or real(*x, **k))
    p, q = np.array(a + [1], dtype=np.int32), np.array(a[:500] + [1], dtype=np.int32)
    assert be.tokens_left(p, [1]) == 1 and calls  # (lane 0 itself is compared by its tokens, without a key)
    assert be.tokens_left(q, [0]) == 501 - 384
    calls.clear()
    assert be.tokens_left(p, [1]) == 1 and be.tokens_left(q, [0]) == 117 and not calls


# --------------------------------------------------------------------------------------------- backend and adapter
def backend(ops, cache, lanes=4, joins=True):
    from models.demos.blackhole.nc95.tt.sampling import SamplingParams

    be = object.__new__(nv.NC95DeviceBackend)
    calls = ops.calls
    be.states = [{"lane": i} for i in range(lanes)]
    be.m = SimpleNamespace(masks={}, cache_rows=lambda: ROOM, can_join=lambda: joins, emb_dev=None,
                           group_fits=lambda rows, seg: rows <= seg, serving=None,
                           kv_busy=lambda st: calls.append(("busy", st["lane"])),
                           take_g_last=lambda st: ops.kept[st["lane"]])
    be.lanes, be.spec, be.seg, be.cache, be.cache_mode, be.serving = lanes, True, SEG, cache, "on", {}
    be.logits_params = SamplingParams(temperature=1.0, top_p=0.5, seed=0)

    def start(lane):
        def f(g, P):
            assert g == ("g", lane)
            calls.append(("start", lane))
            return [P, P + 1]

        return SimpleNamespace(start=f)

    be.one, be.multi, be.plain, be.laws = [start(i) for i in range(lanes)], None, [None] * lanes, None
    be.stats = {"prefill": 0, "hand_back": {}, "hand_back_errors": 0, "prefill_retries": 0}
    be.last_prefix, be.loading = None, {}
    ops.on_change = be._state_changed
    return be


def adapter(monkeypatch, join=True, tokens=100, **kw):
    monkeypatch.setenv("NC95_TRACE_RESIDENT", "1")
    env = {"NC95_KV_PAGED": "1", "NC95_PREFILL_JOIN": "1" if join else "0", "NC95_PREFILL_JOIN_TOKENS": str(tokens)}

    class Adapter(core.NC95VLLMAdapter):
        model_capabilities = core.capabilities(env)

    ops, cache = cache_of(**kw)
    be = backend(ops, cache)
    m = Adapter(be, lanes=4, depth=2, speculative=True, max_model_len=ROOM - 100, vocab=4000)
    return ops, cache, be, m


def call(m, prompts, host=False, slots=None):
    n = len(prompts)
    T = max(map(len, prompts))
    tokens = torch.zeros(n, T, dtype=torch.int64)
    for i, p in enumerate(prompts):
        tokens[i, : len(p)] = torch.tensor(p)
    sp = None if host else SimpleNamespace(temperature=[0.0] * n, top_k=[1] * n, top_p=[1.0] * n, min_p=[0.0] * n,
                                           presence_penalty=[0.0] * n, frequency_penalty=[0.0] * n,
                                           repetition_penalty=[1.0] * n, seed=[-1] * n, enable_log_probs=[False] * n)
    lens = [len(p) for p in prompts]
    out = m.prefill_forward(tokens=tokens, prompt_lens=lens, sequence_lens=lens, sampling_params=sp,
                            empty_slots=list(range(n)) if slots is None else slots)
    return [int(r.argmax()) for r in out[:, 0]] if host else out[:, 0].tolist()


def groups(ops):
    return [c[1] for c in ops.calls if c[0] == "group"]


@pytest.mark.parametrize("host", [False, True])
def test_a_call_with_short_prompts_runs_them_together(monkeypatch, host, caplog):
    prompts = [_toks(n, 90 + n) for n in (30, 20, 25)]
    ops, _, be, m = adapter(monkeypatch)
    o1, _, _, m1 = adapter(monkeypatch, join=False)
    with caplog.at_level(logging.INFO):
        assert call(m, prompts, host) == call(m1, prompts, host) == [_t0(p) for p in prompts]
    assert len(groups(ops)) == 1 and not groups(o1)
    assert ops.st == o1.st
    assert [(r.lane, r.slot, r.toks, r.nxt, r.mode) for r in m.reqs[:3]] == \
        [(r.lane, r.slot, r.toks, r.nxt, r.mode) for r in m1.reqs[:3]]
    kinds = [c[0] for c in ops.calls]
    assert kinds.index("busy") < kinds.index("group")
    assert host or min(i for i, k in enumerate(kinds) if k == "start") > max(
        i for i, k in enumerate(kinds) if k == "prefill"), "a trace replayed while passes were still to run"
    assert m.counters["prefill_groups"] == 1 and m.counters["prefill_joined"] == 3 and be.stats["prefill"] == 3
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("nc95 prefill: lane")]
    assert sum("joined 3 prompts 75 tokens" in x for x in lines) == 3 and len(lines) == 6


def test_logits_go_to_their_own_rows_when_the_order_of_draws_differs(monkeypatch):
    """the first prompt needs two rounds, so its first token is drawn last"""
    ops, _, _, m = adapter(monkeypatch, tokens=1000)
    ops_forms = ops.pass_forms
    ops.pass_forms = lambda P, start: (32, 32) if P == 90 else ops_forms(P, start)
    prompts = [_toks(90, 1), _toks(20, 2)]
    assert call(m, prompts, host=True) == [_t0(p) for p in prompts] and len(groups(ops)) == 1


def test_the_rule_splits_a_call(monkeypatch):
    ops, _, _, m = adapter(monkeypatch, tokens=60)
    prompts = [_toks(30, 3), _toks(30, 4), _toks(10, 5), _toks(20, 6)]
    assert call(m, prompts) == [_t0(p) for p in prompts]
    assert [len(g) for g in groups(ops)] == [2, 2]


def test_a_shared_text_is_prefilled_once(monkeypatch):
    text = _toks(200, 7)
    prompts = [text + _toks(10, 8), text + _toks(10, 9)]
    ops, cache, _, m = adapter(monkeypatch, tokens=4000)
    o1, c1, _, m1 = adapter(monkeypatch, join=False)
    assert call(m, prompts) == call(m1, prompts)
    assert not groups(ops) and cache.stats["reused"] == c1.stats["reused"] == 128


def test_a_failed_group_is_prefilled_one_by_one(monkeypatch, caplog):
    ops, cache, be, m = adapter(monkeypatch)
    ops.fail = True
    prompts = [_toks(30, 10), _toks(20, 11), _toks(25, 12)]
    with caplog.at_level(logging.ERROR):
        assert call(m, prompts) == [_t0(p) for p in prompts]
    assert be.stats["group_failures"] == 1 and "prefill_groups" not in m.counters
    assert sum("each is prefilled alone" in r.getMessage() for r in caplog.records) == 1
    assert [r.prompt for r in m.reqs[:3]] == prompts and all(L is not None for L in cache.lanes[:3])


def test_a_member_whose_client_left_does_not_touch_the_others(monkeypatch):
    """the engine handles an abort after the step: the lane is released, the others keep theirs"""
    ops, cache, _, m = adapter(monkeypatch)
    prompts = [_toks(30, 13), _toks(20, 14), _toks(25, 15)]
    call(m, prompts)
    others = {i: (dict(ops.st[i]), cache.lanes[i]) for i in (0, 2)}
    m.release_request(1)
    assert m.reqs[1] is None and m.reqs[0] is not None and m.reqs[2] is not None
    assert {i: (dict(ops.st[i]), cache.lanes[i]) for i in (0, 2)} == others


def test_switched_off_the_calls_are_the_old_ones(monkeypatch):
    ops, cache, be, m = adapter(monkeypatch, join=False)
    for name in ("prefill_group", "join_candidate", "join_fits", "tokens_left", "drop_holds"):
        monkeypatch.setattr(be, name, lambda *a, **k: pytest.fail("used while switched off"), raising=False)
    call(m, [_toks(30, 16), _toks(20, 17)])
    assert m.prefill_tokens_left(np.arange(5)) is None and not cache.store.held
    caps = core.capabilities({"NC95_KV_PAGED": "1"})
    assert core.JOIN_CAPABILITY not in caps and caps == core.capabilities({"NC95_KV_PAGED": "1", "NC95_PREFILL_JOIN": "0"})
    assert core.JOIN_CAPABILITY not in core.capabilities({"NC95_PREFILL_JOIN": "1"})  # no chunked prefill: no effect
    on = core.capabilities({"NC95_KV_PAGED": "1", "NC95_PREFILL_JOIN": "1", "NC95_PREFILL_JOIN_TOKENS": "77"})
    assert on.pop(core.JOIN_CAPABILITY) == {"prompts": 4, "tokens": 77} and on == caps


def test_the_hook_answers_and_its_hold_ends_with_the_step(monkeypatch):
    monkeypatch.setenv("NC95_PREFILL_SKIP_CACHED", "1")
    _, cache, _, m = adapter(monkeypatch, join=False)
    a = _toks(300, 18)
    call(m, [a])
    m.release_request(0)
    asked = np.array(a + [4, 4, 4], dtype=np.int32)
    assert m.prefill_tokens_left(asked) == 3
    assert m.prefill_tokens_left(np.array(a[:290], dtype=np.int32)) == 290 - 256 and cache.store.held
    call(m, [a + [4, 4, 4]])
    assert not cache.store.held and cache.stats["reused"] == 300


def test_the_hook_with_every_lane_taken_counts_the_stored_points(monkeypatch):
    monkeypatch.setenv("NC95_PREFILL_SKIP_CACHED", "1")
    _, _, _, m = adapter(monkeypatch, join=False)
    prompts = [_toks(200 + i, 20 + i) for i in range(4)]
    call(m, prompts)
    assert m.prefill_tokens_left(np.array(prompts[2] + [4], dtype=np.int32)) == 1


# ------------------------------------------------------------------------------------------------- the model's loop
class Tensor:
    def __init__(self, what, rows, log):
        self.what, self.rows, self.log, self.freed = what, rows, log, False
        self.shape = (1, 1, rows, 8)


def model(monkeypatch, blocks=5, lanes=4):
    from models.demos.blackhole.nc95.tt import model as M
    from models.demos.blackhole.nc95.tt.fused import row_pick

    m = object.__new__(M.NC95Device)
    log = m.log = []

    def free(t):
        assert not t.freed, ("freed twice", t.what)
        t.freed = True

    def copy(a, b):
        assert not a.freed
        b.value = a.what

    monkeypatch.setattr(M, "ttnn", SimpleNamespace(deallocate=free, copy=copy, multiply=lambda x, o: Tensor("S", x.rows, log)))
    monkeypatch.setattr(row_pick, "run", lambda h, row: Tensor(("row", h.what, row), 1, log))
    monkeypatch.setattr(M.resid, "run", lambda S, reads, shards: (S, [Tensor("r", S.rows, log)]))
    monkeypatch.setattr(M.R, "card_tensors", lambda t: [t])
    m.lanes, m.max_ctx, m.masks, m.ones3, m.vocab_ar = lanes, ROOM, {}, None, None
    m.paged_shared_blocks = 8
    m.layers = {i: {} for i in range(blocks)}
    m.ops = SimpleNamespace(ds_drop=lambda: log.append(("drop",)))
    m.cache_path = SimpleNamespace(prompt_begin=lambda passes: log.append(("begin", len(passes))),
                                   note_prompt=lambda: log.append(("note",)))
    m.can_join = lambda: True
    m.group_fits = lambda rows, seg: rows <= seg
    m.release_traces = lambda: None
    m.kv_grow = lambda st, end: log.append(("grow", st["lane"], end))
    m.pass_pos = lambda a, n, F, seg, f, slot=0: SimpleNamespace(a=a, nreal=n, F=F, front=f, slot=slot)
    m.embed = lambda toks: Tensor(("emb", tuple(toks)), len(toks), log)
    m._reads_of = lambda bi: None
    m._ds_att = lambda outs: outs
    m.head_top1 = lambda h, ar: h
    m.pick_top1 = lambda h: [_t0(m.tokens_at[h.what[1]])]
    m.tokens_at = {}

    def block(bi, S, outs, st, pos, nxt, trace, free_, xcfg):
        assert not outs[0].freed
        free(outs[0])
        log.append(("block", bi, st["lane"], pos.a, pos.slot))
        what = ("h", st["lane"], pos.a) if nxt is None else "r"
        return S, [Tensor(what, S.rows, log)]

    def mtp_x(e, h, st, pos, own_e):
        assert own_e and not h.freed
        free(e)
        log.append(("mtp", st["lane"], pos.a, e.what[1][pos.front : pos.nreal]))
        return Tensor(("g", st["lane"], pos.a), h.rows, log)

    m._fused_block, m.mtp_x = block, mtp_x
    return m


def state(lane, pos=0):
    return {"lane": lane, "pos": pos, "h_last_buf": Tensor("hb", 1, None), "g_last_buf": Tensor("gb", 1, None)}


def test_every_prompt_runs_a_block_before_any_runs_the_next(monkeypatch):
    m = model(monkeypatch)
    prompts = [_toks(20, 1), _toks(150, 2), _toks(30, 3)]
    starts = [0, 100, 0]  # the second one crosses the grid point 128: two rounds
    hooks, jobs = [], []
    for i, (t, s) in enumerate(zip(prompts, starts)):
        st = state(i, s)
        last = plan_continue(len(t), s, SEG, ROOM)[-1][0]
        m.tokens_at[("h", i, last)] = t
        jobs.append({"tokens": t, "st": st, "params": None,
                     "hook": lambda st, b: hooks.append((st["lane"], b, len(m.log)))})
    out = m.prefill_group(jobs, SEG, True)
    assert out == [(_t0(prompts[0]), 0), (_t0(prompts[1]), 2), (_t0(prompts[2]), 1)]
    rounds = [[0, 1, 2], [1]]
    blocks = [(x[1], x[2]) for x in m.log if x[0] == "block"]
    assert blocks == [(bi, lane) for members in rounds for bi in range(5) for lane in members]
    assert [x[1] for x in m.log if x[0] == "begin"] == [3, 1] and m.log.count(("note",)) == 1
    # every member's blocks of KV are there before the first pass
    first = m.log.index(("begin", 3))
    assert {x[1] for x in m.log[:first] if x[0] == "grow"} == {0, 1, 2}
    # equal forms (32 rows: lanes 0, 2 and the front of lane 1) have a mask buffer each
    slots = {x[2]: x[4] for x in m.log if x[0] == "block" and x[1] == 0 and x[3] in (0, 96)}
    assert len(set(slots.values())) == 3
    # the grid hook of lane 1 ran once, at 128, after the whole round
    (h,) = hooks
    assert h[:2] == (1, 128) and all(x[0] != "block" or i < h[2] or x[2] == 1 for i, x in enumerate(m.log))
    # drafter rows: token j + 1, the first token at the end
    rows = {(x[1], x[2]): x[3] for x in m.log if x[0] == "mtp"}
    assert rows[(0, 0)] == tuple(prompts[0][1:] + [_t0(prompts[0])])
    assert rows[(1, 96)] == tuple(prompts[1][101:129])
    assert rows[(1, 128)] == tuple(prompts[1][129:] + [_t0(prompts[1])])
    for j, t in zip(jobs, prompts):
        st = j["st"]
        assert st["pos"] == len(t) and st["h_last"] is st["h_last_buf"]
        last = plan_continue(len(t), 0, SEG, ROOM)[-1][0]
        assert st["h_last_buf"].value[1] == ("h", st["lane"], last) and st["g_last_buf"].value[1] == ("g", st["lane"], last)


def test_mask_slots_are_made_for_the_forms_a_group_can_hold(monkeypatch):
    m = model(monkeypatch)
    made = []
    m.row_mask = lambda F, n, front=0, slot=0: made.append((F, slot))
    assert m.join_masks([32, 64, 128], SEG) == 4
    assert made == [(32, 1), (32, 2), (32, 3), (64, 1)]


def test_a_failed_block_drops_the_shards_and_raises(monkeypatch):
    m = model(monkeypatch)
    m._fused_block = lambda *a: (_ for _ in ()).throw(RuntimeError("block"))
    with pytest.raises(RuntimeError, match="block"):
        m.prefill_group([{"tokens": _toks(9, i), "st": state(i), "params": None, "hook": None} for i in range(2)], SEG, True)
    assert m.log[-1] == ("drop",)


# ------------------------------------------------------------------------------------------------------ the gate's tool
GRID = 8192


class LongOps(GroupOps):
    def __init__(self, lanes):
        super().__init__(lanes)
        self.seg, self.room = GRID, 262144
        self.short, self.grouped, self.uploads = SimpleNamespace(limit=512, passes=0), False, 0

    def count(self, jobs):
        """the passes that take the short way (tt/short_pass.py), and the uploads of the others"""
        plans = [[n for _, _, n, _ in plan_continue(len(t), self.st[lane]["pos"], self.seg, self.room)] for lane, t in jobs]
        for i in range(max(map(len, plans))):
            brief = sum(p[i] for p in plans if i < len(p)) <= self.short.limit
            self.short.passes, self.uploads = self.short.passes + brief, self.uploads + (not brief)

    def prefill(self, lane, tokens, *a, **kw):
        if not self.grouped:
            self.count([(lane, tokens)])
        return super().prefill(lane, tokens, *a, **kw)

    def prefill_group(self, jobs, mtp):
        self.count([(lane, t) for lane, t, _, _ in jobs])
        self.grouped = True
        try:
            return super().prefill_group(jobs, mtp)
        finally:
            self.grouped = False


def _gate(monkeypatch, tmp_path, join, tokens=8192, run=True):
    """sp1_group_gate's check over the host fakes: the rounds, their groups and starts"""
    import json

    from models.demos.blackhole.nc95.tools import n35_sim_smoke as SM
    from models.demos.blackhole.nc95.tools import pad_poison_gate as PG
    from models.demos.blackhole.nc95.tools import sp1_group_gate as SG

    monkeypatch.setenv("NC95_TRACE_RESIDENT", "1")
    monkeypatch.setattr(core, "spec_types", lambda: SimpleNamespace(DraftOutput=SM.DraftOutput, VerifyOutput=SM.VerifyOutput))
    env = {"NC95_KV_PAGED": "1", "NC95_PREFILL_JOIN": "1" if join else "0", "NC95_PREFILL_JOIN_TOKENS": str(tokens)}

    class Adapter(core.NC95VLLMAdapter):
        model_capabilities = core.capabilities(env)

    ops = LongOps(4)
    cache = PC.PrefixCache(ops, 4, GRID, budget=1 << 40)
    be = backend(ops, cache, joins=join)
    be.seg = GRID

    def spec_step(steps, masks=None):
        out = {}
        for lane, (_, dr, p, _) in steps.items():
            e = [int(dr[0]), (int(dr[0]) * 7 + p) % 3000 + 10]
            ops.decode(lane, e)
            out[lane] = (e, [(p * 3) % 3000 + 10, 5])
        return out

    def swap(a, b):
        ops.st[a], ops.st[b] = ops.st[b], ops.st[a]
        cache.swap_lanes(a, b)

    be.spec_step, be.swap_lanes = spec_step, swap
    pool = SimpleNamespace(stats={"idle_release_rows": 0}, idle=[])

    def release_idle(lane):
        pool.stats["idle_release_rows"] += cache.lanes[lane].pos
        cache.release_idle(lane)

    pool._release_idle = release_idle
    be.m._pools = SimpleNamespace(pool=pool, sync=lambda: None)
    be.m._first_token = lambda *a: None
    be.m.cache_path = SimpleNamespace(short=ops.short)
    m = Adapter(be, lanes=4, depth=2, speculative=True, max_model_len=262144 - 100, vocab=4000)
    monkeypatch.setattr(SG.TR, "counters", lambda m_, be_: {"captures": 0, "mismatch": 0, "stream_uploads": ops.uploads})
    pending = set()  # as on the cards (N29): a decode step leaves its commit pending; the state can't be read before it is settled

    def digest(m_, be_):
        assert not pending, ("GDP states read with a pending commit, lanes", pending)
        return [repr(hash(s["gdp"])) for s in ops.st]

    decode = ops.decode
    ops.decode = lambda lane, e: pending.add(lane) or decode(lane, e)

    def settle(m_, be_):
        assert all(r is None for r in m.reqs), "settled while replies are open: the next step would not run as served"
        pending.clear()

    monkeypatch.setattr(SG, "settle_idle", settle)
    monkeypatch.setattr(PG, "gdp_digest", digest)
    monkeypatch.setattr(PG, "kv_digest", lambda m_, be_: [hash(tuple(s["kv"][: s["pos"]])) for s in ops.st])
    monkeypatch.setattr(PG, "Device", lambda *a, null_block: SimpleNamespace(null_check=lambda: {"bad": [], "checked": 1}))
    monkeypatch.setattr(SG, "Capture", _gate_capture(SG))
    path = tmp_path / "prompts.json"
    rng = random.Random(5)
    texts = {"ctx262k": 180_000, "ctx32k": 30_000, "ctx8k": 8000, "ctx8k_b": 8000}
    path.write_text(json.dumps([{"id": i, "tokens": [rng.randrange(10, 3000) for _ in range(n)]} for i, n in texts.items()]))
    a = SG.arguments(["--mode", "check", "--prompts", str(path), "--out", "x", "--steps", "6"])
    a.fake_mesh = True
    if not run:
        return SG, m, be, a
    out = {"verdict": {}}
    SG.check(a, be.m, be, m, out)
    return SG, out


def _gate_capture(SG):
    class Capture(SG.Capture):
        def __init__(self, m, be, ad):
            self.got, admit = {}, ad._admit

            def admitted(req, result, host, out, seed, started, prefix, note):
                self.got[req.lane] = {**{k: prefix[k] for k in ("mode", "start")}, "slot": req.slot, "lane": req.lane}
                return admit(req, result, host, out, seed, started, prefix, note)

            ad._admit = admitted

    return Capture


def test_the_card_gates_rounds_have_the_groups_and_starts_they_name(monkeypatch, tmp_path):
    SG, one = _gate(monkeypatch, tmp_path, False)
    SG, many = _gate(monkeypatch, tmp_path, True)
    print({n: (r["prefill_groups"], r["prefill_joined"]) for n, r in many["info"].items()}, many["modes"])
    assert all(one["verdict"].values()) and all(many["verdict"].values()), (one["verdict"], many["verdict"], many["info"])
    assert not SG.differences(one["rounds"], many["rounds"])
    for x in (one, many):  # both arms take the same way in each round
        assert {n: r["short_passes"] > 0 for n, r in x["info"].items()} == dict(cold4=False, follow=False, deep=True, host=True, grid=True, shared=True, logits=True, equal4=False)
    assert SG.differences({"a": [1, 2]}, {"a": [1, 3]}) == ["/a[1]"] and SG.differences({}, {"b": 1}) == ["/b missing"]


def test_the_timed_points():
    from models.demos.blackhole.nc95.tools import sp1_group_gate as SG

    assert SG.sizes_of("1x2000+3x100") == [2000, 100, 100, 100] and SG.sizes_of("1x100+1x2000") == [100, 2000]
    assert len(SG.POINTS) == 23 and all(len(SG.sizes_of(p)) <= 4 for p in SG.POINTS)


def test_the_timed_run_over_the_fakes(monkeypatch, tmp_path):
    """every arm takes its path: one group per point with the switch on, none with it off"""
    SG, m, be, a = _gate(monkeypatch, tmp_path, True, run=False)
    a.points, a.reps, out = ["1x64", "2x200", "1x2000+3x100"], 1, {"verdict": {}}
    m.counters.clear()
    SG.timed(a, be.m, be, m, out)
    assert all(out["verdict"].values()) and len(out["times"]) == 12
    assert [(r["point"], r["arm"], r["joined"], r["pause_s"] is None) for r in out["times"]] == [
        (p, arm, k if arm == "on" else 0, four) for p, k, four in (("1x64", 0, False), ("2x200", 2, False), ("1x2000+3x100", 4, True))
        for arm in ("off", "on", "on", "off")]
    starts = [c for c in be.cache.ops.calls if c[0] == "prefill"][-16:]
    assert all(c[2] == GRID for c in starts), starts  # every follow-up starts at its history's end
