# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N38 copy-out (PrefixCache "copy" mode): several requests branch at once from one text held by another lane.

Before: a point on a busy lane (decoding, or its prompt under way) was out of every other lane's reach
(HostStore._reachable) until that lane was spilled, so three branches sent together with a primer's lane busy went
cold (soak run 2: share / share_ext). Now the first branch copies the point's KV rows [0, h) out of that lane to a
host image (read only; the lane keeps running and keeps the point) and restores like a host hit; the other branches
restore from that image without another copy.

Checked on the host fakes of test_prefix_cache / test_n54_chunked_prefill (their prefill asserts the lane state holds
exactly the prompt's prefix before every pass):
  - bitwise: every branch's lane state (KV rows, drafter rows, GDP tokens + passes, position, first token) equals the
    one the existing spill-then-host path gives for the same tokens; with strict_cold (grid points only) it equals
    the cold prefill's (passes and drafter rows);
  - the source lane's state is untouched by the copy, keeps its points, and continues (decode, end_turn, own);
  - 1 primer + 3 simultaneous branches at 4 lanes (chunks interleaved), all non-cold, one copy;
  - the primer's lane reused by a branch (lane mode) while another branch copies from it;
  - the owner finishing, aborting its prompt under way, failing (forget), or being released (idle) while a branch
    is under way, and later lanes restoring from the image;
  - an image that does not fit the host budget: cold, nothing attached; a failed copy-mode prefill drops the image,
    not the owner's point;
  - choose_lane: on a tie the lane holding the point (no copy) first.
"""

from __future__ import annotations

import copy

import pytest

from models.demos.blackhole.nc95.tests.test_n54_chunked_prefill_no_device import ChunkOps, _chunked
from models.demos.blackhole.nc95.tests.test_prefix_cache_no_device import ROOM, SEG, _t0, _toks
from models.demos.blackhole.nc95.tests.test_vllm_core_no_device import fake_types  # noqa: F401 (autouse fixture)
from models.demos.blackhole.nc95.tools import nc95_vllm_core as core
from models.demos.blackhole.nc95.tt import prefix_cache as PC
from models.demos.blackhole.nc95.tt.model import plan_continue

PRIMER, CHUNK = 2953, 1024  # soak run 3's brs primer length; the branches add ~60 tokens


def _cache(lanes=4, **kw):
    ops = ChunkOps(lanes)
    return ops, PC.PrefixCache(ops, lanes, SEG, budget=kw.pop("budget", 1 << 40), **kw)


def _primer(salt=60):
    return _toks(PRIMER, salt)


def _branch(primer, i):
    return primer + _toks(60, 70 + i)


def _busy_primer(ops, c, lane=0, steps=2):
    """the primer prefilled on `lane` and decoding (no end_turn: the lane is busy)"""
    p = _primer()
    t0, _, d = c.prefill(lane, p, mtp=True)
    assert d.mode == "cold"
    gen = [t0]
    for k in range(steps):
        e = [5000 + 10 * k + j for j in range(3)]
        ops.decode(lane, e)
        gen += e
    return p, gen


def _state(ops, lane):
    s = ops.st[lane]
    return {k: copy.deepcopy(s[k]) for k in ("kv", "dr", "gdp", "pos", "pending")}


def _saves(ops, lane=None):
    return [x for x in ops.calls if x[0] == "save_kv" and (lane is None or x[1] == lane)]


def _ref(prompt, strict=False):
    """the same tokens through the existing path: the primer on lane 0, lane 0 spilled (it takes another history),
    then the branch on lane 1 from the host image"""
    ops, c = _cache(lanes=2, strict_cold=strict, copy_lanes=False)
    c.prefill(0, _primer(), mtp=True)
    c.prefill(0, _toks(300, 999), mtp=True)  # lane 0 takes another history: the primer's points spilled
    r = _chunked(c, 1, prompt, CHUNK)
    assert r[2].mode == "host", r[2]
    return _state(ops, 1), r


def _ref_own(prompt, lane=0):
    """the same tokens as the primer's own continuation on its lane (no other lane, no copy)"""
    ops, c = _cache(lanes=lane + 1, copy_lanes=False)
    t0, _, _ = c.prefill(lane, _primer(), mtp=True)
    c.end_turn(lane, [t0])
    r = _chunked(c, lane, prompt, CHUNK)
    assert r[2].mode == "own", r[2]
    return _state(ops, lane), r


# ---------------------------------------------------------------------------------------------- 1 primer + 3 branches


@pytest.mark.parametrize("strict", [False, True])
def test_one_primer_three_simultaneous_branches_all_restore_and_one_copy(strict):
    ops, c = _cache(strict_cold=strict)
    p, gen = _busy_primer(ops, c)
    src = _state(ops, 0)
    pts0 = {(e.point.h, e.point.kind) for e in c.store.lane_points(0)}
    br = [_branch(p, i) for i in range(3)]
    want_h = (PRIMER // SEG) * SEG if strict else PRIMER  # strict: grid points only
    # every branch's first chunk before any branch ends: the three run at once, chunks interleaved
    ds, out = {}, {}
    for i, lane in enumerate((1, 2, 3)):
        ds[lane] = c.decide(lane, br[i], True)
        assert c.begin(lane, br[i], mtp=True, stop=CHUNK) is None  # under way (no pass ends below the cached start)
    assert sorted(c.partial) == [1, 2, 3]
    e = {1: CHUNK, 2: CHUNK, 3: CHUNK}
    while c.partial:
        for lane in sorted(c.partial):
            e[lane] = min(len(br[lane - 1]), e[lane] + CHUNK)
            r = c.advance(lane, stop=e[lane])
            if r is not None:
                out[lane] = r
    modes = [out[lane][2].mode for lane in (1, 2, 3)]
    assert modes == ["copy", "host", "host"], modes
    assert all(out[lane][2].start == want_h for lane in (1, 2, 3)), [out[l][2].start for l in (1, 2, 3)]
    assert ds[1].mode == "copy" and ds[1].info["copy_from"] == 0
    assert len(_saves(ops, 0)) == 1 and _saves(ops, 0)[0][2] == want_h, _saves(ops)
    assert c.stats["copies"] == 1 and c.stats["copy_rows"] == want_h
    # the source lane: untouched, its points still its own (now with an image)
    assert _state(ops, 0) == src
    assert {(e.point.h, e.point.kind) for e in c.store.lane_points(0)} == pts0
    assert all(e.kv is not None for e in c.store.lane_points(0) if e.point.h <= want_h)
    # bitwise: the existing spill-then-host path (strict: also the cold passes and drafter rows)
    for i, lane in enumerate((1, 2, 3)):
        ref, rr = _ref(br[i], strict)
        assert _state(ops, lane) == ref, lane
        assert out[lane][0] == rr[0]
        if strict:
            P = len(br[i])
            assert ops.st[lane]["gdp"][1] == tuple(plan_continue(P, 0, SEG, ROOM)), "not the cold passes"
            assert ops.st[lane]["dr"] == br[i][1:] + [_t0(br[i])]
    # the primer continues on lane 0 and ends its turn; its follow-up continues on the lane
    ops.decode(0, [6001, 6002])
    gen = gen + [6001, 6002]
    c.end_turn(0, gen)
    d = c.decide(0, p + gen + _toks(20, 80), True)
    if not strict:  # (strict_cold takes no own continuation)
        assert d.mode == "own" and d.start == len(p) + len(gen) - 1


def test_choose_lane_prefers_the_lane_that_holds_the_point():
    """the primer finished on lane 2: a branch with every lane free takes lane 2 (lane mode, no copy); the next
    branch, lane 2 now busy with the first, copies from it (and a third restores from that image)"""
    ops, c = _cache()
    p = _primer()
    t0, _, _ = c.prefill(2, p, mtp=True)
    c.end_turn(2, [t0])
    b = [_branch(p, i) for i in range(3)]
    lane = core.choose_lane(c, b[0], [0, 1, 2, 3], True, prefer_empty=True)
    assert lane == 2 and c.decide(2, b[0], True).mode == "own"
    assert c.begin(2, b[0], mtp=True, stop=CHUNK) is None  # under way on lane 2 (its own continuation)
    lane1 = core.choose_lane(c, b[1], [0, 1, 3], True, prefer_empty=True)
    d1 = c.decide(lane1, b[1], True)
    assert (d1.mode, d1.start, d1.info.get("copy_from")) == ("copy", PRIMER, 2)
    r1 = _chunked(c, lane1, b[1], CHUNK)
    lane2 = core.choose_lane(c, b[2], [x for x in (0, 1, 3) if x != lane1], True, prefer_empty=True)
    r2 = _chunked(c, lane2, b[2], CHUNK)
    assert (r1[2].mode, r2[2].mode) == ("copy", "host") and len(_saves(ops, 2)) == 1
    r0 = c.advance(2)  # the first branch finishes on lane 2
    assert r0 is not None
    assert _state(ops, 2) == _ref_own(b[0], lane=2)[0]
    for lane, i in ((lane1, 1), (lane2, 2)):
        assert _state(ops, lane) == _ref(b[i])[0], lane


# ---------------------------------------------------------------------------------------------- the primer's lane reused


def test_primer_lane_reused_by_a_branch_while_another_branch_copies_from_it():
    ops, c = _cache()
    p = _primer()
    t0, _, _ = c.prefill(0, p, mtp=True)
    c.end_turn(0, [t0])
    b1, b2 = _branch(p, 1), _branch(p, 2)
    assert c.begin(0, b1, mtp=True, stop=PRIMER + 32) is None  # own continuation from the prompt end
    assert c.partial[0].d.mode == "own"
    d2 = c.decide(1, b2, True)
    assert d2.mode == "copy" and d2.start == PRIMER
    r2 = _chunked(c, 1, b2, CHUNK)
    r1 = c.advance(0)
    assert r1 is not None and r2[2].mode == "copy"
    assert _state(ops, 0) == _ref_own(b1)[0] and _state(ops, 1) == _ref(b2)[0]


# ---------------------------------------------------------------------------------------------- the owner ends mid-way


@pytest.mark.parametrize("how", ["finish", "abort", "fail", "idle"])
def test_the_owner_ending_while_a_branch_is_under_way(how):
    ops, c = _cache()
    p = _primer()
    if how == "abort":  # the primer's prompt still under way on lane 0 (grid points saved up to its last pass)
        long = p + _toks(1000, 90)  # (the fake's room: 4096 rows)
        assert c.begin(0, long, mtp=True, stop=3300) is None
        pos0 = c.partial[0].pos
        b = long[:pos0] + _toks(60, 91)
        want = pos0 // SEG * SEG  # its deepest grid point
    else:
        t0, _, _ = c.prefill(0, p, mtp=True)
        if how != "fail":
            c.end_turn(0, [t0])
        b, want = _branch(p, 5), PRIMER
    src = _state(ops, 0)
    assert c.begin(1, b, mtp=True, stop=CHUNK) is None
    assert c.partial[1].d.mode == "copy" and c.partial[1].d.start == want
    assert _state(ops, 0) == src
    held = [e for e in c.store.lane_points(0) if e.kv is not None]
    assert held and max(e.point.h for e in held) == want
    n0 = len(_saves(ops, 0))
    if how == "finish":  # the owner's lane takes another history (its imaged points go to the host with their image)
        c.prefill(0, _toks(400, 92), mtp=True)
    elif how == "abort":
        assert c.abort(0) > 0
    elif how == "fail":
        c.forget(0)
    else:
        c.release_idle(0)
    if how in ("finish", "idle"):
        # only the points past the image are copied again (none here: the primer's points all have it)
        assert len(_saves(ops, 0)) == n0, _saves(ops, 0)
    live = list(c.store.entries.values())
    if how in ("finish", "fail", "idle"):  # the imaged points go to the host with their image
        assert all(e.point.where == "host" and any(x is e for x in live) for e in held)
    else:  # abort: the owner's rows stay its continuation, the points its own
        assert all(e.point.where == "lane:0" for e in held)
    r = c.advance(1)
    assert r is not None
    # bitwise to a copy taken with the owner left alone
    ops2, c2 = _cache()
    if how == "abort":
        c2.begin(0, long, mtp=True, stop=3300)
    else:
        c2.prefill(0, p, mtp=True)
    r2 = _chunked(c2, 1, b, CHUNK)
    assert _state(ops, 1) == _state(ops2, 1) and r[0] == r2[0]
    # a later lane restores from the image (host), no copy
    d = c.decide(2, b[:want] + _toks(10, 93), True)
    assert d.mode == "host" and d.start == want
    if how == "abort":  # the owner's own rows stay its continuation: a restart continues (own)
        assert c.decide(0, long, True).mode == "own"


def test_a_spill_of_the_owner_later_copies_only_points_past_the_image():
    """the primer's turn point lies past the copied prompt point: a later spill of lane 0 copies with the copy as its
    base (the chunks below the mark shared)"""
    ops, c = _cache()
    p = _primer()
    t0, _, _ = c.prefill(0, p, mtp=True)
    em = [t0] + [5000 + j for j in range(40)]
    ops.decode(0, em[1:])
    c.end_turn(0, em)
    tp = len(p) + len(em) - 1
    assert any(e.point.kind == "turn" and e.point.h == tp for e in c.store.lane_points(0))
    _chunked(c, 1, _branch(p, 7), CHUNK)  # copies [0, PRIMER) from lane 0
    c.prefill(0, _toks(400, 94), mtp=True)  # lane 0 takes another history: the turn point is spilled
    sv = _saves(ops, 0)
    assert [x[2] for x in sv] == [PRIMER, tp]
    assert ("save_kv_base", 0, PRIMER // 32 * 32) in ops.calls
    d = c.decide(2, p + em + _toks(10, 95), True)
    assert d.mode == "host" and d.start == tp


def test_the_copy_out_is_logged_apart_from_a_spill_of_the_taking_lane():
    """the prefill log line sums the transfers by kind: the copy out is "kv_copy_d2h", a spill of the taking lane's
    own history stays "kv_rows_d2h" (soak run 4 reads the copy time per point from it)"""

    class T:
        timings = []

    class TimedOps(ChunkOps):
        def save_kv(self, lane, rows, base=None):
            T.timings.append(("kv_rows_d2h", rows, 0.001))
            return super().save_kv(lane, rows, base=base)

    ops = TimedOps(4)
    ops.T = T
    c = PC.PrefixCache(ops, 4, SEG, budget=1 << 40)
    p = _primer()
    c.prefill(0, p, mtp=True)
    c.prefill(1, _toks(500, 41), mtp=True)  # lane 1 holds another history: the branch's prefill spills it first
    n0 = len(T.timings)
    r = _chunked(c, 1, _branch(p, 5), CHUNK)
    assert r[2].mode == "copy"
    got = [(w, n) for w, n, _ in T.timings[n0:]]
    assert ("kv_copy_d2h", PRIMER) in got and ("kv_rows_d2h", 500) in got, got
    assert [w for w, _ in got].count("kv_copy_d2h") == 1


# ---------------------------------------------------------------------------------------------- budget and failures


def test_an_image_that_does_not_fit_goes_cold_and_attaches_nothing():
    ops, c = _cache(budget=11_500)  # points 1000 each (FakeOps), image 10000: the image does not fit with the points
    p = _primer()
    c.prefill(0, p, mtp=True)
    src = _state(ops, 0)
    r = _chunked(c, 1, _branch(p, 3), CHUNK)
    d = r[2]
    assert d.mode == "cold" and d.info.get("copy_failed") and d.start == 0
    assert all(e.kv is None for e in c.store.entries.values() if e.point.where == "lane:0")
    assert _state(ops, 0) == src and c.stats["copies"] == 0
    assert c.store.used <= c.store.budget


def test_a_failed_copy_mode_prefill_drops_the_image_not_the_owner_point():
    ops, c = _cache()
    p = _primer()
    c.prefill(0, p, mtp=True)
    b = _branch(p, 4)
    real = ops.prefill

    def boom(*a, **k):
        raise RuntimeError("pass failed")

    ops.prefill = boom
    with pytest.raises(RuntimeError):
        c.begin(1, b, mtp=True, stop=CHUNK)
    d = c.last_decision
    assert d.mode == "copy"
    e = d.entry
    assert e.kv is not None
    img = e.kv
    assert c.drop_failed(1, d)
    # the failed point gives up the image (N35: as a failed host point is dropped); the owner keeps the point, and the
    # image stays for the owner's other points that share it (as a host image's other points stay)
    assert e.kv is None and e.point.where == "lane:0" and any(x is e for x in c.store.entries.values())
    others = [x for x in c.store.entries.values() if x.kv is img]
    assert img.refs == len(others) and (img.tensors is not None) == bool(others)
    assert c.store.used == sum(x.nbytes for x in c.store.entries.values()) + (img.nbytes if others else 0)
    ops.prefill = real
    r = _chunked(c, 2, b, CHUNK)  # a later branch copies again
    assert r[2].mode == "copy" and len(_saves(ops, 0)) == 2


def test_copy_lanes_off_is_the_old_behaviour():
    ops, c = _cache(copy_lanes=False)
    p, _ = _busy_primer(ops, c)
    r = _chunked(c, 1, _branch(p, 1), CHUNK)
    assert r[2].mode == "cold" and not _saves(ops, 0)
