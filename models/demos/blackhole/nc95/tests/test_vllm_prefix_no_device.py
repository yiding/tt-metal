# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N35 stage 5 no-device tests: the vLLM adapter (tools/nc95_vllm_core.py) prefilling through N34's real
tt/prefix_cache.PrefixCache, under the fake plugin runner of test_vllm_core_no_device.

The backend is that file's FakeDevice (tokens: a function of the history and seed) plus N34's FakeOps
(test_prefix_cache_no_device: every device structure as token lists; its prefill asserts the state holds exactly the
prompt prefix it starts from). Every device call of the adapter is mirrored on the FakeOps lane state: spec steps
write the rows of the step's tokens (verify snapshots, drafter rows), plain steps write one row without drafter rows,
a host-sampled first token replaces the argmax the prefill kept. So a wrong hand-back (emitted / raw / verify / ahead /
keep from the adapter's queue bookkeeping) shows up as a failed state assertion on the next prefill, not as a count.

    PYTHONPATH=$PWD python -m pytest models/demos/blackhole/nc95/tests/test_vllm_prefix_no_device.py
"""

from __future__ import annotations

import random

import pytest

from models.demos.blackhole.nc95.tests.test_prefix_cache_no_device import FakeOps
from models.demos.blackhole.nc95.tests.test_vllm_core_no_device import (  # noqa: F401 (fake_types: autouse fixture)
    K,
    V,
    FakeDevice,
    FakeRunner,
    Req,
    expected,
    fake_types,
    prompt,
)
from models.demos.blackhole.nc95.tools import nc95_vllm_core as core
from models.demos.blackhole.nc95.tt.prefix_cache import PrefixCache

SEG = 32  # small grid: grid points inside short prompts


class StateOps(FakeOps):
    """FakeOps whose prefill keeps the first token the adapter's backend got (force), not FakeOps' own"""

    force = None

    def prefill(self, lane, tokens, mtp, params, hook):
        t, g = super().prefill(lane, tokens, mtp, params, hook)
        if self.force is not None:
            s = self.st[lane]
            s["pending"], t = self.force, self.force
            if mtp:
                s["dr"][len(tokens) - 1] = self.force
        return t, g


class CacheDevice(FakeDevice):
    """FakeDevice + N34's PrefixCache over StateOps, wired like tools/nc95_vllm.NC95DeviceBackend"""

    def __init__(self, lanes, spec=True, strict=False, budget=1 << 40, host_t0_skew=False, **kw):
        super().__init__(lanes, **kw)
        self.spec = spec  # the server's MTP (the backend prefills with it, whatever the request's mode)
        self.ops = StateOps(lanes, seg=SEG, room=8192)
        self.cache = PrefixCache(self.ops, lanes, SEG, budget=budget, strict_cold=strict)
        self.skew = host_t0_skew
        self.decisions, self.hand = [], []
        self.use_delivered = True

    def choose_lane(self, prompt, free, spec):
        return core.choose_lane(self.cache, prompt, free, self.spec)

    def prefill(self, lane, prompt, params, spec, logits):
        t0, lg, nxt = super().prefill(lane, prompt, params, spec, logits)
        true = int(lg.argmax()) if logits else t0
        # a host-sampled request: the model's capture kept a token vLLM may not draw (skew: never the one it draws)
        self.ops.force = 3 + (true - 3 + 1) % (V - 3) if logits and self.skew else true
        got, _, d = self.cache.prefill(lane, prompt, mtp=self.spec)
        assert got == self.ops.force
        self.decisions.append((lane, len(prompt), d.mode, d.start, d.drafter))
        return t0, lg, nxt

    def spec_step(self, steps):
        for lane, (t0, _, p, _) in steps.items():
            s = self.ops.st[lane]
            assert (s["pos"], s["pending"]) == (p, t0), (lane, s["pos"], s["pending"], p, t0)
        out = super().spec_step(steps)
        for lane, (em, _) in out.items():
            assert self.ops.decode(lane, em, mtp=True)[0] == steps[lane][2]
        return out

    def plain_step(self, lane, t0, p, params):
        s = self.ops.st[lane]
        assert s["pos"] == p, (lane, s["pos"], p)
        s["pending"] = t0  # the step writes row p with the token it is given (vLLM's draw on the host path)
        r = super().plain_step(lane, t0, p, params)
        nxt = int(r.argmax()) if params is None else int(r)  # host path: a stand-in for vLLM's coming draw
        self.ops.decode(lane, [nxt], mtp=False)  # the plain Decoder writes no drafter rows
        return r

    def release(self, lane, emitted=None, raw=None, verify=None, ahead=False, plain=False, delivered=None):
        super().release(lane, emitted, raw, verify, ahead, plain)
        what = core.hand_back(self.cache, lane, emitted, raw, verify, ahead, keep=not (self.spec and plain),
                              delivered=delivered if self.use_delivered else None)
        self.hand.append((lane, what))


def make(lanes=1, spec=True, **kw):
    dev = CacheDevice(lanes, spec=spec, **kw)
    m = core.NC95VLLMAdapter(dev, lanes=lanes, depth=K, speculative=spec, max_model_len=8000, vocab=V)
    return m, dev


def run(m, lanes, reqs, spec=True):
    r = FakeRunner(m, lanes, spec=spec)
    for q in reqs:
        r.add(q)
    return r.run()


def user(i, n):
    return [3 + (17 * i + 31 * j) % (V - 3) for j in range(n)]


def modes(dev):
    return [d[2] for d in dev.decisions]


def test_continued_conversation_reuses_the_lanes_own_history():
    m, dev = make()
    hist = prompt(1, 40)
    for turn in range(4):
        q = Req(f"t{turn}", list(hist), max_tokens=13 + 5 * turn)
        out = run(m, 1, [q])[q.rid]
        assert out == expected(q)
        hist = hist + out + user(turn, 9)
    assert modes(dev) == ["cold", "own", "own", "own"]
    s = dev.cache.stats
    assert s["reused"] > 0 and s["prefills"] == 4
    assert all(w == "end_turn" for _, w in dev.hand)


@pytest.mark.parametrize("seed", range(4))
def test_overshoot_is_rolled_back_from_the_verify_snapshots(seed):
    """short max_tokens / stop ids: the spec steps and the commit queue run past what vLLM takes"""
    m, dev = make()
    rng = random.Random(seed)
    hist = prompt(10 + seed, 50)
    for turn in range(6):
        q = Req(f"t{turn}", list(hist), max_tokens=rng.choice([1, 2, 3, 5, 8]))
        out = run(m, 1, [q])[q.rid]
        assert out == expected(q)
        hist = hist + out + user(turn + seed, rng.randrange(1, 12))
    # each next turn continues the lane, unless vLLM's stop cut the turn before the base row of the lane's last step
    # (max_tokens, which the model does not see): then the lane's prompt point
    for (_, P0, *_), (_, _, mode, start, _), (_, what) in zip(dev.decisions, dev.decisions[1:], dev.hand):
        assert (mode, what) == ("own", "end_turn") or (mode, start) == ("lane", P0), (mode, start, what)
    assert modes(dev).count("own") >= 3
    assert dev.cache.stats["rollbacks"] > 0


def test_stripped_history_restores_the_prompt_point():
    """the next turn drops the generated tokens (reasoning stripped): the lane's prompt point, not its own state"""
    m, dev = make()
    p1 = prompt(3, 70)
    run(m, 1, [Req("a", p1, max_tokens=20)])
    p2 = p1 + user(2, 15)
    q = Req("b", p2, max_tokens=10)
    assert run(m, 1, [q])["b"] == expected(q)
    lane, P, mode, start, _ = dev.decisions[-1]
    assert (mode, start) == ("lane", len(p1))


@pytest.mark.parametrize("skew", [False, True])
def test_host_sampled_requests_hand_back_their_prompt_only(skew):
    """penalties / logprobs: vLLM samples on the host; the plain steps write no drafter rows and the last host step
    ran ahead of vLLM's draw, so the lane is not continued but its prompt point is"""
    m, dev = make(host_t0_skew=skew)
    p1 = prompt(4, 60)
    q = Req("h", p1, max_tokens=9, penalty=0.5)
    out = run(m, 1, [q])["h"]
    assert out == expected(q)
    assert dev.hand[-1] == (0, "dropped")
    assert dev.cache.lanes[0] is None
    q2 = Req("s", p1 + out + user(5, 7), max_tokens=12)
    assert run(m, 1, [q2])["s"] == expected(q2)
    assert dev.decisions[-1][2:4] == ("lane", len(p1))


def test_no_mtp_server_continues_plain_turns():
    """MTP off: every step is plain, nothing to miss in the drafter rows; device-sampled plain turns continue"""
    m, dev = make(spec=False)
    hist = prompt(6, 45)
    for turn in range(3):
        q = Req(f"t{turn}", list(hist), max_tokens=7, temperature=1.0, seed=11 + turn)
        out = run(m, 1, [q], spec=False)[q.rid]
        assert out == expected(q)
        hist = hist + out + user(turn, 5)
    assert modes(dev) == ["cold", "own", "own"]


def test_two_lanes_follow_their_conversations():
    """B = 2: each conversation's next turn is admitted on the lane that holds it, whatever the arrival order"""
    m, dev = make(lanes=2)
    a, b = prompt(7, 40), prompt(8, 56)
    outs = run(m, 2, [Req("a1", a, max_tokens=11), Req("b1", b, max_tokens=14)], spec=True)
    lane_of = {P: lane for lane, P, *_ in dev.decisions}
    a2, b2 = a + outs["a1"] + user(1, 6), b + outs["b1"] + user(2, 4)
    qa, qb = Req("a2", a2, max_tokens=9), Req("b2", b2, max_tokens=9)
    outs2 = run(m, 2, [qb, qa])
    assert outs2["a2"] == expected(qa) and outs2["b2"] == expected(qb)
    last = {P: (lane, mode) for lane, P, mode, *_ in dev.decisions[2:]}
    assert last[len(a2)] == (lane_of[len(a)], "own")
    assert last[len(b2)] == (lane_of[len(b)], "own")


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("lanes", [1, 2])
def test_random_multi_turn_workload(seed, lanes):
    """conversations continued, stripped or new, greedy / sampled / host-sampled, short stops, small host budget
    (spills, host restores, LRU evictions): every prefill's state assertion holds and the tokens are the bench's"""
    rng = random.Random(100 * lanes + seed)
    m, dev = make(lanes=lanes, budget=rng.choice([4_000, 20_000, 1 << 40]), host_t0_skew=bool(seed % 2))
    convs = [prompt(50 + i, rng.randrange(20, 90)) for i in range(4)]
    for rnd in range(5):
        batch = []
        for i in rng.sample(range(len(convs)), lanes):
            kind = rng.random()
            kw = {}
            if kind < 0.3:
                kw = {"temperature": 1.0, "seed": rng.randrange(1, 1000)}
            elif kind < 0.4:
                kw = {"penalty": 0.3}
            batch.append((i, Req(f"r{rnd}.{i}", list(convs[i]), max_tokens=rng.choice([1, 3, 6, 15]), **kw)))
        if any(q.host for _, q in batch):  # the fake runner then draws every row of the batch by argmax: no seeds
            for _, q in batch:
                q.temperature = 0.0
        outs = run(m, lanes, [q for _, q in batch])
        for i, q in batch:
            assert outs[q.rid] == expected(q), (rnd, i)
            r = rng.random()
            if r < 0.6:
                convs[i] = convs[i] + outs[q.rid] + user(rnd + i, rng.randrange(1, 20))
            elif r < 0.85:
                convs[i] = convs[i] + user(rnd * 7 + i, rng.randrange(1, 20))  # generated part stripped
            else:
                convs[i] = prompt(500 + 10 * rnd + i, rng.randrange(20, 90))
    assert dev.cache.stats["prefills"] == 5 * lanes


def test_strict_cold_keeps_grid_starts_only():
    m, dev = make(strict=True)
    hist = prompt(9, 70)
    for turn in range(3):
        q = Req(f"t{turn}", list(hist), max_tokens=6)
        out = run(m, 1, [q])[q.rid]
        assert out == expected(q)
        hist = hist + out + user(turn, 30)
    for _, _, mode, start, _ in dev.decisions:
        assert mode in ("cold", "lane", "host") and start % SEG == 0


def test_backend_modes_from_the_environment():
    nv = pytest.importorskip("models.demos.blackhole.nc95.tools.nc95_vllm")
    assert nv.prefix_cache_mode({}) == "on"
    assert nv.prefix_cache_mode({nv.PREFIX_CACHE_ENV: "0"}) == "off"
    assert nv.prefix_cache_mode({nv.PREFIX_CACHE_ENV: "strict"}) == "strict"
    with pytest.raises(core.NC95VLLMError):
        nv.prefix_cache_mode({nv.PREFIX_CACHE_ENV: "yes"})
    ops = StateOps(2, seg=SEG)
    c = nv.make_cache(ops, 2, SEG, "strict", env={nv.PREFIX_BUDGET_ENV: "0.5"})
    assert c.strict_cold and c.store.budget == 1 << 29
    assert not nv.make_cache(ops, 2, SEG, "on", env={}).strict_cold


def test_hand_back_cases_directly():
    ops = StateOps(1, seg=SEG)
    c = PrefixCache(ops, 1, SEG)
    p = prompt(12, 40)
    t0, _, _ = c.prefill(0, p, mtp=True)
    assert core.hand_back(c, 0, [], [], None, False) == "prefill"
    assert c.lanes[0].pos == len(p)
    v = ops.decode(0, [5, 6, 7])  # rows t0, 5, 6 written; 7 pending
    assert core.hand_back(c, 0, [t0, 5], [t0, 5, 6, 7], v, False) == "end_turn"  # overshoot: rolled back
    assert c.lanes[0].tokens == p + [t0, 5] and c.lanes[0].pos == len(p) + 2
    assert c.stats["rollbacks"] == 1
    assert core.hand_back(PrefixCache(StateOps(1, seg=SEG), 1, SEG), 0, [1], [1], None, False) == "none"
