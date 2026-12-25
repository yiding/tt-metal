# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N48 step 2 (host only): a lane's KV image mark (PrefixCache.kv_base: the host image its caches came from and the row
below which they still equal it) drops to the lowest rewritten row in every case that rewrites rows, MTP rows included,
and a new history replaces or clears it. The fake's save_kv asserts the lane's KV and drafter rows below the mark
equal the base image's (tests/test_prefix_cache_no_device.FakeOps), so a missing drop fails at the next spill.
Also: shared_chunks (which chunks of the base a new row-range image takes by reference)."""

import random

import pytest

from models.demos.blackhole.nc95.tests.test_prefix_cache_no_device import SEG, _cache, _toks, _turn
from models.demos.blackhole.nc95.tt import prefix_store as PS


def _restored(c, ops, lane=0, n=300, salt=1, **kw):
    """A on `lane`, another history spills it, A's follow-up restores it from the host: returns (A, emitted, image)"""
    a = _toks(n, salt)
    em, _ = _turn(ops, c, lane, a, 6, **kw)
    _turn(ops, c, lane, _toks(90, salt + 50), 2)  # spill A
    img = next(e.kv for e in c.store.entries.values() if e.point.where == "host")
    return a, em, img


def _base_saves(ops):
    return [x for x in ops.calls if x[0] == "save_kv_base"]


def test_host_restore_sets_the_mark_and_a_continuation_lowers_it():
    ops, c = _cache(lanes=1)
    a, em, img = _restored(c, ops)
    a2 = a + em + _toks(40, 3)
    _, _, d = c.prefill(0, a2, mtp=True)
    assert d.mode == "host" and c.kv_base[0][0] is img
    assert c.kv_base[0][1] == (d.start - 1) // 32 * 32  # the drafter row start-1 and the pass's tile: rewritten
    _turn(ops, c, 0, _toks(80, 4), 2)  # spill again: shares the image's rows below the mark
    assert _base_saves(ops) == [("save_kv_base", 0, (d.start - 1) // 32 * 32)]


def test_mtp_row_rewrite_lowers_the_mark():
    ops, c = _cache(lanes=1, turn_points=False)
    a = _toks(250, 12)
    c.prefill(0, a, mtp=True)
    _turn(ops, c, 0, _toks(90, 13), 2)  # spill A (its prompt point keeps the hidden)
    _, _, d = c.prefill(0, a + [77777] + _toks(30, 14), mtp=True)  # token 250 differs: drafter row 249 rewritten
    assert (d.mode, d.drafter) == ("host", "rewrite") and ("mtp_row", 0, 249) in ops.calls
    assert c.kv_base[0][1] <= 249 // 32 * 32
    _turn(ops, c, 0, _toks(70, 15), 2)  # the fake checks the drafter rows below the mark at this spill
    assert _base_saves(ops) and _base_saves(ops)[-1][2] <= 249 // 32 * 32


def test_drop_lane_above_lowers_the_mark():
    ops, c = _cache(lanes=1)
    a, em, img = _restored(c, ops, n=600, salt=20)
    _, _, d = c.prefill(0, a + em + _toks(10, 21), mtp=True)  # host restore of A's turn point
    mark = c.kv_base[0][1]
    c._drop_lane_above(0, 200)
    assert c.kv_base[0][1] == min(mark, 192)


def test_overshoot_rollback_lowers_the_mark_to_the_kept_rows():
    ops, c = _cache(lanes=1)
    a, em, img = _restored(c, ops, n=400, salt=30)
    a2 = a + em + _toks(5, 31)
    em2, d = _turn(ops, c, 0, a2, 20, overshoot=3)  # end_turn rolls back to len(a2) + 20 and drops rows above
    assert any(x[0] == "rollback" for x in ops.calls)
    assert c.kv_base[0][1] <= (len(a2) - 1) // 32 * 32  # (the continuation's own drop is lower still)
    _turn(ops, c, 0, _toks(60, 32), 2)
    assert _base_saves(ops)


def test_new_history_replaces_or_clears_the_mark():
    ops, c = _cache(lanes=1)
    a, em, img = _restored(c, ops, salt=40)
    assert c.kv_base[0] is None  # the spill + cold prefill of another history: no base
    c.prefill(0, a + em + _toks(5, 41), mtp=True)
    assert c.kv_base[0][0] is img
    c.forget(0)  # a prefill without the cache
    assert c.kv_base[0] is None


def test_freed_base_image_is_not_used():
    ops, c = _cache(lanes=1)
    a, em, img = _restored(c, ops, salt=50)
    c.prefill(0, a + em + _toks(5, 51), mtp=True)
    img.tensors = None  # evicted meanwhile
    assert c.kv_mark(0) is None


@pytest.mark.parametrize("seed", range(6))
def test_random_workload_marks_stay_true(seed):
    """the fake asserts the rows below the mark at every spill with a base; the run must spill with bases"""
    rng = random.Random(500 + seed)
    ops, c = _cache(lanes=2)
    convs = []
    for step in range(40):
        lane = rng.randrange(2)
        if convs and rng.random() < 0.7:
            i = rng.randrange(len(convs))
            hist = convs[i] + _toks(rng.randrange(1, 200), 3000 * seed + step)
        else:
            hist, i = _toks(rng.choice([130, 300, 520]), 7) + _toks(rng.randrange(1, 300), 4000 * seed + step), None
        em, _ = _turn(ops, c, lane, hist, rng.randrange(1, 30), overshoot=rng.choice([0, 0, 2]), steps=rng.randrange(1, 4))
        if i is None:
            convs.append(hist + em)
        else:
            convs[i] = hist + em
    assert _base_saves(ops), "no spill used a base image"


class _Img:
    def __init__(self, rows, chunks, chunk=1024):
        self.rows, self.tensors = rows, PS.RowsPayload([("k", "i", lo, n) for lo, n in chunks], [], chunk)


def test_shared_chunks_whole_and_below_the_mark():
    img = _Img(3000, PS.chunk_spans(3000))  # chunks 0-1023, 1024-2047, 2048-3007
    assert [c[2] for c in PS.shared_chunks((img, 3000), 1024)] == [0, 1024]  # the partial last chunk is not shared
    assert [c[2] for c in PS.shared_chunks((img, 2047), 1024)] == [0]  # a chunk must end at or below the mark
    assert PS.shared_chunks((img, 1000), 1024) == []
    assert PS.shared_chunks(None, 1024) == []
    assert PS.shared_chunks((img, 3000), 512) == []  # another chunk size


def test_shared_chunks_bounded_by_image_rows():
    img = _Img(1500, PS.chunk_spans(1500))
    assert [c[2] for c in PS.shared_chunks((img, 5000), 1024)] == [0]


def test_min_host_prefers_cold_for_short_host_hits_and_drops_short_lanes():
    ops, c = _cache(lanes=1, min_host=1000)
    a = _toks(600, 60)
    em, _ = _turn(ops, c, 0, a, 4)
    _turn(ops, c, 0, _toks(90, 61), 2)  # A's points all < 1000: dropped, not spilled
    assert c.stats["spills"] == 0 and not any(x[0] == "save_kv" for x in ops.calls)
    _, _, d = c.prefill(0, a + em + _toks(5, 62), mtp=True)
    assert d.mode == "cold"


def test_min_host_keeps_long_host_hits_and_lane_hits():
    ops, c = _cache(lanes=1, min_host=500)
    a = _toks(700, 70)
    em, _ = _turn(ops, c, 0, a, 4)
    _, _, d = c.prefill(0, a[:300] + _toks(400, 71), mtp=True)  # a lane point (256) below min_host: still taken
    assert (d.mode, d.start) == ("lane", 256)
    ops2, c2 = _cache(lanes=1, min_host=500)
    em2, _ = _turn(ops2, c2, 0, a, 4)
    _turn(ops2, c2, 0, _toks(90, 72), 2)  # spilled: A's points reach 703 >= 500
    assert c2.stats["spills"] == 1
    _, _, d = c2.prefill(0, a + em2 + _toks(5, 73), mtp=True)
    assert d.mode == "host" and d.start >= 500
    _, _, d = c2.prefill(0, a[:400] + _toks(50, 74), mtp=True)  # only host points < 500 match: cold
    assert d.mode == "cold"


def _rows_image(rows, chunks):
    nb = sum(c[3] for c in chunks)
    return PS.KVImage(PS.RowsPayload(chunks, small=[], chunk=1024), rows, nbytes=nb)


@pytest.mark.parametrize("how", ["drop", "evict", "spill_none"])
def test_dropping_an_image_keeps_chunks_another_image_shares(how):
    """N35's cold retry drops the stored entry that failed (and LRU / lane drops do the same): an image whose chunks
    another image shares by reference must not take those chunks with it."""
    from models.demos.blackhole.nc95.tt.prefix import Point

    a_chunks = [([f"a{i}k"], [f"a{i}i"], lo, n) for i, (lo, n) in enumerate(PS.chunk_spans(3000))]
    a = _rows_image(3000, a_chunks)
    st = PS.HostStore(SEG, budget=10**9)
    pa = Point(b"A", 2999, "turn", "host" if how != "spill_none" else "lane:0")
    assert st.put(pa, kv=a if how != "spill_none" else None)
    shared = PS.shared_chunks((a, 3000), 1024)
    assert [c[2] for c in shared] == [0, 1024]
    b = _rows_image(4000, shared + [(["b2k"], ["b2i"], 2048, 1024), (["b3k"], ["b3i"], 3072, 928)])
    assert st.put(Point(b"B", 3999, "turn", "host"), kv=b)
    snap = [(list(k), list(i), lo, n) for k, i, lo, n in b.tensors.chunks]
    if how == "drop":
        st._drop((pa.h, pa.key))
    elif how == "evict":
        st.entries.move_to_end((3999, b"B"))  # A is the LRU victim
        assert st.reserve(st.budget - st.used + a.nbytes, keep=((3999, b"B"),))
    else:
        st.drop_lane(0)
    assert (pa.h, pa.key) not in st.entries
    assert b.stored and b.tensors is not None and b.refs == 1
    assert b.tensors.chunks[0] is shared[0] and b.tensors.chunks[1] is shared[1]
    assert [(list(k), list(i), lo, n) for k, i, lo, n in b.tensors.chunks] == snap
    if how != "spill_none":
        assert a.tensors is None and not a.stored  # A itself is freed (its payload reference only)


def test_lane_mode_spill_makes_the_new_image_the_lane_base():
    """N48 on N35's lane-mode spill: two conversations sharing a prefix alternate on one lane. Each lane-mode switch
    spills the other history's rows to one image; that image becomes the lane's base with the mark at the shared
    point (rows below it are kept), so the next switch shares its chunks there (FakeOps checks the lane's KV and MTP
    rows below the mark equal the base image at every such save)."""
    ops, c = _cache(lanes=1)
    x = _toks(300, 60)
    A, B = x + _toks(40, 61), x + _toks(1000, 62)
    emA, _ = _turn(ops, c, 0, A, 4)
    emB, dB = _turn(ops, c, 0, B, 4)
    assert (dB.mode, dB.start) == ("lane", 256)
    img = c.kv_base[0][0]
    assert img.stored and img.tensors is not None and c.kv_base[0][1] <= 256  # A's rows, shared below the point
    A1 = A + emA + _toks(30, 63)
    _, dA = _turn(ops, c, 0, A1, 4)
    B1 = B + emB + _toks(30, 64)
    _turn(ops, c, 0, B1, 4)
    A2 = A1 + _toks(20, 65)
    _turn(ops, c, 0, A2, 4)
    assert _base_saves(ops), "no later spill shared a base image's chunks"


def test_failed_lane_spill_keeps_no_stale_base():
    """a lane-mode spill whose image does not fit keeps the old base (or none): never an image that was not stored"""
    ops, c = _cache(lanes=1, budget=13000)
    x = _toks(300, 70)
    A, B = x + _toks(40, 71), x + _toks(1000, 72)
    _turn(ops, c, 0, A, 4)
    _, dB = _turn(ops, c, 0, B, 4)
    assert (dB.mode, dB.start) == ("lane", 256)
    b = c.kv_base[0]
    assert b is None or (b[0].stored and b[0].tensors is not None)


def test_identical_history_keeps_its_newest_points_on_the_host():
    """c1 servet (2026-12-24): two chats with the same tokens alternate on one lane, then a short prompt takes it. The
    second chat's prompt / turn points already exist (the first chat's, spilled to the host), so PrefixCache._save
    adds no lane point; the short prompt's release has nothing to spill and the newest points stay reachable."""
    ops, c = _cache(lanes=1)
    doc = _toks(1100, 80)
    A = doc + _toks(37, 81)
    emA, _ = _turn(ops, c, 0, A, 20)
    _, d = _turn(ops, c, 0, A, 20)  # the same prompt: the lane's own prompt point is not < P; lane mode at the grid
    assert (d.mode, d.start) == ("lane", 1024)
    A2 = A + emA + _toks(15, 82)
    _turn(ops, c, 0, A2, 20)
    _turn(ops, c, 0, A2, 20)
    newest = max(e.point.h for e in c.store.entries.values())
    _turn(ops, c, 0, _toks(22, 83), 5)
    top = [e for e in c.store.entries.values() if e.point.h == newest]
    assert top and all(e.point.where == "host" and e.kv is not None and e.kv.tensors is not None for e in top)
    _, _, d = c.prefill(0, A2 + _toks(5, 84), mtp=True)  # the newest chat's next prompt: its prompt point, host
    assert (d.mode, d.start) == ("host", len(A2))


@pytest.mark.parametrize("why", ["overshoot_no_snapshot", "plain_steps"])
def test_dropped_continuation_still_spills_the_points_up_to_the_prompt(why):
    """end_turn without a usable continuation (overshoot past the last snapshot; nc95_vllm_core.hand_back keep=False
    for plain / ahead steps) keeps the points up to the prompt on the lane with no LaneState. When another history
    takes the lane they are spilled (were dropped before 2026-12-24: the docstring's "they stay" held only until then)."""
    ops, c = _cache(lanes=1)
    A = _toks(700, 90)
    t0, _, _ = c.prefill(0, A, mtp=True)
    gen = [t0] + [5000 + i for i in range(9)]
    if why == "overshoot_no_snapshot":
        ops.decode(0, gen[1:], True)
        c.end_turn(0, gen[:6], gen, None)
    else:
        ops.decode(0, gen[1:], True)
        c.end_turn(0, gen, gen + [gen[-1]], None)
    assert c.lanes[0] is None
    kept = sorted(e.point.h for e in c.store.lane_points(0))
    assert kept and max(kept) == len(A)
    _turn(ops, c, 0, _toks(90, 91), 2)  # another history takes the lane
    assert all(e.point.where == "host" for e in c.store.entries.values() if e.point.h in kept)
    _, _, d = c.prefill(0, A + _toks(20, 92), mtp=True)
    assert (d.mode, d.start) == ("host", len(A))


class _Boom(RuntimeError):
    pass


def _failing_prefill(ops, after_hooks=1, smash_below=0):
    """FakeOps.prefill that raises part way: after `after_hooks` grid saves (rows and GDP written up to there), first
    overwriting `smash_below` rows below the pass's start (a lane-mode / own front tile or drafter row rewritten)"""
    real = ops.prefill

    def prefill(lane, tokens, mtp, params, hook):
        n = [0]
        s = ops.st[lane]
        start = s["pos"]

        def h(b):
            hook(b)
            n[0] += 1
            if n[0] >= after_hooks:
                for r in range(max(0, start - smash_below), start):
                    s["kv"][r] = -1
                    if r < len(s["dr"]):
                        s["dr"][r] = -1
                raise _Boom("pass failed")

        return real(lane, tokens, mtp, params, h)

    ops.prefill = prefill
    return real


@pytest.mark.parametrize("vllm_path", [False, True])
@pytest.mark.parametrize("case", ["cold", "lane_smash", "own_smash"])
def test_a_failed_prefill_leaves_no_lane_point_to_spill(case, vllm_path):
    """1bdfac71 spills a lane without a LaneState. A prefill that raises part way must leave nothing a later release
    could spill with overwritten rows: PrefixCache.prefill forgets the lane on any raise (a cold failure is not
    retried by nc95_vllm, so drop_failed does not run there). Cases: cold over another history (grid points of the
    failed pass were saved), lane mode and own mode with rows below the pass start rewritten before the raise."""
    ops, c = _cache(lanes=1)
    x = _toks(300, 100)
    X = x + _toks(60, 101)
    emX, _ = _turn(ops, c, 0, X, 6)
    if case == "cold":
        Y = _toks(500, 102)
    elif case == "lane_smash":
        Y = x + _toks(400, 103)  # lane mode at grid 256: X's points above are spilled first
    else:
        Y = X + emX + _toks(400, 104)  # own continuation of X
    real = _failing_prefill(ops, after_hooks=1, smash_below=0 if case == "cold" else 40)
    with pytest.raises(_Boom):
        c.prefill(0, Y, mtp=True)
    d = c.last_decision
    assert d.mode == {"cold": "cold", "lane_smash": "lane", "own_smash": "own"}[case]
    if vllm_path and d.mode != "cold":
        c.drop_failed(0, d)
    ops.prefill = real
    assert c.store.lane_points(0) == [] and c.lanes[0] is None and c.kv_base[0] is None
    n_saves = sum(1 for x_ in ops.calls if x_[0] == "save_kv")
    ops.reset(0)  # nc95_vllm resets the lane after a failure
    _turn(ops, c, 0, _toks(90, 105), 2)  # another history takes the lane: nothing of the failed lane to spill
    assert sum(1 for x_ in ops.calls if x_[0] == "save_kv") == n_saves
    for e in c.store.entries.values():  # every stored image holds its points' tokens (FakeOps rows are tokens)
        if e.kv is not None:
            assert -1 not in e.kv.tensors[0][: e.point.h]
            assert -1 not in e.kv.tensors[1][: max(0, e.point.h - 1)]
    _, _, d2 = c.prefill(0, X + emX + _toks(5, 106), mtp=True)  # X again: FakeOps checks the rows it restores
    assert d2.mode in ("host", "cold")
