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
