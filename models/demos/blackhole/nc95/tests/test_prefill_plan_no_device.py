# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of the N32 fixed-form prefill plan and the serving warm sets (the nc95 counterparts of q38fn's
tests/test_streamed_prefill_padding_no_device.py: a padded pass never reaches past the context; the warm covers every
form the planner can run). Imports ttnn; opens no device.

For each config (max_ctx, seg) and every prompt length P of a sample (all P up to ~3 seg, all P in the last 3 seg
before max_ctx, a seeded random sample in between):
  - the plan covers exactly [0, P) (passes back to back from 0, real rows summing to P);
  - every pass starts tile-aligned, its real rows <= its form (a multiple of 32) and it ends <= the cache rows;
  - every (start, form) is in serving.serve_passes (so its form is warmed: serve_forms);
  - every DSA select pass's (form, key width) is in serving.dsa_combos;
  - the warm itself never runs past the cache rows (forms at 0, DSA combos at their start).
N34: prefills also continue a state from any position (prefix reuse; model.plan_continue): for every config, KVP on and
off, continuations from every grid point h (a multiple of seg), from h + f for every front f = 1..31 (the first pass's
front rows), and from random starts, to many lengths: every pass is tile-aligned within the cache, its (start, form)
is warmed, its DSA select (form, width) is warmed, and its dense attention (a continuation pass at a > 0 with
a + F <= topk) runs a warmed chunk at the fixed key width (serving.dense_cont_passes).
(q38fn counterparts: test_streamed_prefill_padding_no_device's continuation / padded-plan tests.)
"""

import random
from types import SimpleNamespace

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt import dsa as DSA  # noqa: E402
from models.demos.blackhole.nc95.tt import model as M  # noqa: E402
from models.demos.blackhole.nc95.tt import serving as S  # noqa: E402

TOPK = 2048
CONFIGS = [(ctx, seg, kvp) for ctx in (4096, 4100, 5000, 9216, 33792, 131072, 262144) for seg in (8192, 2048)
           for kvp in (True, False)]


class FakeModel:
    """the planner-facing surface of NC95Device: max_ctx, cache_rows, one DSA layer (topk) with its cache rows"""

    def __init__(self, max_ctx: int, kvp: bool = True):
        self.max_ctx = max_ctx
        self.layers = {3: {"kind": "dsa", "mixer": SimpleNamespace(topk=TOPK, smax=DSA.DSALayer.smax)}}
        # tt/dsa.DSALayer.new_state: with the packed cache (N30) the K / V tile caches have
        # min(max_ctx, topk) rows and the index-key cache (and kvp) max_ctx; without it (no such state
        # since NC95_DSA_KVP went) all three have max_ctx rows.
        # The cache length is the index-key cache's (DSALayer.smax).
        small = min(max_ctx, TOPK) if kvp else max_ctx
        self.state = {"layers": {3: {"k": SimpleNamespace(shape=(1, 1, small, 256)),
                                     "v": SimpleNamespace(shape=(1, 1, small, 256)),
                                     "ik": SimpleNamespace(shape=(1, 1, max_ctx, 128))}}}

    def cache_rows(self) -> int:
        return M.NC95Device.cache_rows(self)


def dsa_width(a: int, F: int, smax: int, gran: int) -> int | None:
    """the key width tt/dsa.prefill_select uses for a pass of form F at a (None: the composed dense chunks)"""
    if not (DSA.PREFILL_SELECT and (a + F > TOPK or DSA.PREFILL_SELECT >= 2) and smax >= TOPK):
        return None
    return max(TOPK, min(smax, -(-(a + F) // gran) * gran))


def lengths(max_ctx: int, seg: int, sample: int = 300) -> list[int]:
    lo = set(range(1, min(max_ctx, 3 * seg) + 1))
    hi = set(range(max(1, max_ctx - 3 * seg), max_ctx + 1))
    r = random.Random(max_ctx * 31 + seg)
    mid = {r.randint(1, max_ctx) for _ in range(sample)}
    return sorted(lo | hi | mid)


@pytest.mark.parametrize("max_ctx,seg,kvp", CONFIGS)
def test_plans_cover_tile_fit_and_are_warmed(max_ctx: int, seg: int, kvp: bool) -> None:
    m = FakeModel(max_ctx, kvp)
    room = m.cache_rows()
    smax = max_ctx
    gran = M.dsa_gran(seg)
    passes = S.serve_passes(m, seg)
    forms = set(S.serve_forms(m, seg))
    combos = S.dsa_combos(m, m.state, seg)
    for P in lengths(max_ctx, seg):
        plan = M.plan_prefill(P, seg, room)
        pos = 0
        for a, n, F in plan:
            assert a == pos, (P, plan)
            assert a % 32 == 0 and F % 32 == 0 and 0 < n <= F, (P, a, n, F)
            assert n <= seg and F <= max(seg, 32), (P, a, n, F)
            assert a + F <= room, ("a pass reaches past the cache rows", P, a, F, room)
            assert (a, F) in passes, ("pass not in the warmed set", P, a, F)
            assert F in forms
            W = dsa_width(a, F, smax, gran)
            if W is not None:
                assert (F, W) in combos, ("DSA (form, width) not warmed", P, a, F, W)
            pos += n
        assert pos == P, (P, plan)


@pytest.mark.parametrize("max_ctx,seg,kvp", CONFIGS)
def test_the_warm_never_runs_past_the_cache(max_ctx: int, seg: int, kvp: bool) -> None:
    m = FakeModel(max_ctx, kvp)
    room = m.cache_rows()
    # warm_prefill: every serve form at position 0
    assert all(F <= room for F in S.serve_forms(m, seg))
    # the DSA width warm: each combo at its representative start
    for (F, W), a in S.dsa_combos(m, m.state, seg).items():
        assert a % 32 == 0 and a + F <= room, (F, W, a, room)
        assert W == dsa_width(a, F, max_ctx, M.dsa_gran(seg)), (F, W, a)


@pytest.mark.parametrize("max_ctx,seg,kvp", CONFIGS)
def test_serve_sets_hold_only_reachable_passes(max_ctx: int, seg: int, kvp: bool) -> None:
    """no warmed pass is one no prompt runs (the warm set is the plan's, not a superset that could overhang)"""
    m = FakeModel(max_ctx, kvp)
    room = m.cache_rows()
    for a, F in S.serve_passes(m, seg):
        assert a % 32 == 0 and a + F <= room
    assert max(S.serve_forms(m, seg)) <= min(seg, room)


def test_small_contexts_take_only_the_forms_that_fit() -> None:
    # the max_ctx 4096 smoke config (qG smoke1): a 4608-row form must not be warmed into a 4096-row cache
    m = FakeModel(4096)
    assert max(S.serve_forms(m, 8192)) == 4096
    # a tail within 64 rows of the cache end runs a 32-row form (no assert)
    m = FakeModel(5000)
    plan = M.plan_prefill(5000, 8192, m.cache_rows())
    assert sum(n for _, n, _ in plan) == 5000 and plan[-1][2] == 32


@pytest.mark.parametrize(
    "largest_res_mb,largest_rel_mb,P,evicts",
    [
        (887.5, 887.5, 261632, True),  # qD 262k: the table's hole does not border the largest block (no budget gain)
        (729.2, 837.5, 130000, True),  # 2x131k
        (1682.7, 2488.1, 130000, False),  # 1x131k: the pass fits resident
        (3057.8, 3863.1, 32000, False),  # 32k
        (887.5, 887.5, 1000, False),  # a short prompt (one small form) never evicts
    ],
)
def test_fixed_segment_evicts_by_resident_largest(monkeypatch, largest_res_mb, largest_rel_mb, P, evicts):
    """(N33) fixed segment: the table is released iff the pass's estimated peak exceeds the largest free block with the
    table resident, whatever the release does to the largest block (qD d_o262k OOM: gain 0, no eviction)."""
    from models.demos.blackhole.nc95.tt import model as M

    monkeypatch.setattr(M, "EMB_EVICT", True)
    monkeypatch.setattr(M, "EMB_EVICT_FORCE", False)
    monkeypatch.setattr(M, "PREFILL_SEG_AUTO", False)
    m = M.NC95Device.__new__(M.NC95Device)
    m.emb_dev = SimpleNamespace(resident=True)
    m._budget_mb = (M.PREFILL_SEG_FRAC * largest_res_mb, M.PREFILL_SEG_FRAC * largest_rel_mb)
    assert m._prefill_evicts(P, 8192) is evicts


def _starts(max_ctx: int, seg: int, r: random.Random) -> list[int]:
    grid = list(range(seg, max_ctx, seg))
    out = {1, 31, 32, 33, max_ctx - 1, max_ctx - 31, max_ctx - 33} | {h + f for h in grid for f in (0, 1, 2, 3, 29, 30, 31)}
    out |= {r.randrange(1, max_ctx) for _ in range(60)}
    out |= {g + r.randrange(1, 32) for g in r.sample(grid, min(len(grid), 8))} if grid else set()
    return sorted(x for x in out if 0 < x < max_ctx)


@pytest.mark.parametrize("max_ctx,seg,kvp", CONFIGS)
def test_continuations_are_warmed(max_ctx: int, seg: int, kvp: bool) -> None:
    m = FakeModel(max_ctx, kvp)
    room = m.cache_rows()
    gran = M.dsa_gran(seg)
    passes = S.serve_passes(m, seg)
    forms = set(S.serve_forms(m, seg))
    combos = S.dsa_combos(m, m.state, seg)
    dense = {min(F, 128) for _, F in S.dense_cont_passes(m, m.state, seg)}
    r = random.Random(max_ctx * 7 + seg + kvp)
    checked = 0
    for start in _starts(max_ctx, seg, r):
        ends = {start + d for d in (1, 2, 31, 32, 33, 100, seg - start % seg, seg - start % seg + 1, seg + 5)}
        ends |= {r.randint(start + 1, max_ctx) for _ in range(6)} | {max_ctx}
        for P in sorted(e for e in ends if start < e <= max_ctx):
            plan = M.plan_continue(P, start, seg, room)
            pos = start
            for i, (a, f, n, F) in enumerate(plan):
                assert a % 32 == 0 and a + f == pos and f == (start % 32 if i == 0 else 0), (start, P, plan)
                assert 0 < n and f + n <= F and a + F <= room, ("a pass reaches past the cache rows", start, P, plan)
                assert (a, F) in passes and F in forms, ("pass not in the warmed set", start, P, a, F)
                W = dsa_width(a, F, max_ctx, gran)
                if W is not None:
                    assert (F, W) in combos, ("DSA (form, width) not warmed", start, P, a, F, W)
                elif a > 0:
                    assert a + F <= TOPK and min(F, 128) in dense, ("dense continuation chunk not warmed", start, P, a, F)
                pos += n
            assert pos == P, (start, P, plan)
            checked += 1
    assert checked > 100


@pytest.mark.parametrize("max_ctx,seg,kvp", CONFIGS)
def test_dense_continuation_warm_within_the_cache(max_ctx: int, seg: int, kvp: bool) -> None:
    m = FakeModel(max_ctx, kvp)
    for a, F in S.dense_cont_passes(m, m.state, seg):
        assert a == 32 and a + F <= min(TOPK, m.cache_rows()) and (a, F) in S.serve_passes(m, seg)


def test_cold_plan_is_unchanged_but_for_the_32_form() -> None:
    """plan_continue(P, 0) == N32's plan_prefill (its code below) on N34's forms (32 is a regular form now)"""

    def n32(P, pass_rows, room, forms):
        out, a = [], 0
        while a < P:
            n = min(pass_rows, P - a)
            fits = [f for f in forms if a + f <= room] or [32]
            cover = [f for f in fits if f >= n]
            F = cover[0] if cover else fits[-1]
            n = min(n, F)
            out.append((a, n, F))
            a += n
        return out

    for max_ctx, seg in [(4096, 8192), (5000, 8192), (33792, 8192), (131072, 2048), (262144, 8192)]:
        room = (max_ctx + 31) // 32 * 32
        forms = M.prefill_forms(seg)
        assert forms[0] == 32
        for P in lengths(max_ctx, seg, 100):
            assert M.plan_prefill(P, seg, room) == n32(P, seg, room, forms), P


@pytest.mark.parametrize("start,P,evicts", [(100000, 100300, False), (100000, 108000, False), (100000, 115000, True), (0, 300, False), (0, 9000, True)])
def test_continuation_eviction_uses_its_largest_pass(monkeypatch, start, P, evicts):
    """(N34 on N33's fixed segment) prefill() sizes the eviction by the largest form of its plan from st["pos"]: a
    300-token follow-up on a 100k conversation runs one small pass and keeps the table (min(P, seg) = 8192 would
    evict and re-upload it, and drop the decode traces, every turn); a continuation that reaches a full pass evicts as
    a cold prefill does. qD 262k budget (887.5 MB largest free block with the table resident)."""
    monkeypatch.setattr(M, "EMB_EVICT", True)
    monkeypatch.setattr(M, "EMB_EVICT_FORCE", False)
    monkeypatch.setattr(M, "PREFILL_SEG_AUTO", False)
    m = M.NC95Device.__new__(M.NC95Device)
    m.emb_dev = SimpleNamespace(resident=True)
    m._budget_mb = (M.PREFILL_SEG_FRAC * 887.5, M.PREFILL_SEG_FRAC * 887.5)
    rows = max(F for _, _, _, F in M.plan_continue(P, start, 8192, 262144))
    assert m._prefill_evicts(P, 8192, rows) is evicts
    assert m._prefill_evicts(P, 8192) is True or P <= 8192  # the cold rule (min(P, seg)) for comparison
