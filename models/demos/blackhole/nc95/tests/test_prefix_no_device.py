# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of the N34 prefix-cache plans (tt/prefix.py), the nc95 counterparts of q38fn's
test_qwen38_vllm_prefix_no_device.py (window pieces are the plan; split decisions) and
test_streamed_prefill_padding_no_device.py (continuations tile the prompt; padded passes stay inside the context):

  - plan_continue(P, 0) is N32's model.plan_prefill(P) (same passes);
  - a restore at a grid point h runs exactly the cold plan's passes after h: q38fn's window plan is unnecessary;
  - every multiple of seg that a cold prompt passes below its last full pass is a pass boundary (no poison);
  - continuations from any start (unaligned included) cover [start, P) with tile-aligned passes, front pad rows only in
    the first pass, within the cache rows, never across a grid point, and their grid points stay boundaries;
  - the DSA program keys a continuation adds to N32's warm set (counted per config);
  - the reuse decision (own / rollback / restore / cold) on small token lists.
Imports ttnn (via tt/model.py); opens no device.
"""

import random

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt import model as M  # noqa: E402
from models.demos.blackhole.nc95.tt import prefix as X  # noqa: E402

CONFIGS = [(ctx, seg) for ctx in (4096, 5000, 9216, 33792, 131072, 262144) for seg in (8192, 2048)]


def lengths(max_ctx: int, seg: int, sample: int = 120) -> list[int]:
    lo = set(range(1, min(max_ctx, 2 * seg + 64) + 1, 7))
    hi = set(range(max(1, max_ctx - 2 * seg), max_ctx + 1, 5))
    r = random.Random(max_ctx * 17 + seg)
    return sorted(lo | hi | {r.randint(1, max_ctx) for _ in range(sample)} | {max_ctx})


def room_of(max_ctx: int) -> int:
    return (max_ctx + 31) // 32 * 32


@pytest.mark.parametrize("max_ctx,seg", CONFIGS)
def test_continue_from_zero_is_the_cold_plan(max_ctx, seg):
    """(since stage A model.plan_prefill is plan_continue from 0; tests/test_prefill_plan_no_device checks it against
    N32's own planner)"""
    room = room_of(max_ctx)
    for P in lengths(max_ctx, seg):
        assert [(a, 0, n, F) for a, n, F in M.plan_prefill(P, seg, room)] == X.plan_continue(P, 0, seg, room), P


@pytest.mark.parametrize("max_ctx,seg", CONFIGS)
def test_grid_restores_run_the_cold_passes(max_ctx, seg):
    """the q38fn window property: pieces split at a grid point are the unsplit prompt's passes; every multiple of seg
    up to the last full pass is a boundary"""
    room = room_of(max_ctx)
    checked = 0
    for P in lengths(max_ctx, seg):
        cold = X.plan_continue(P, 0, seg, room)
        grid = X.grid_points(P, seg, room)
        full_end = sum(n for _, _, n, F in cold if n == seg)
        assert [h for h in range(seg, full_end + 1, seg)] == [h for h in grid if h <= full_end], (P, grid)
        for h in grid:
            if h >= P:
                continue
            assert X.plan_continue(P, h, seg, room) == [p for p in cold if p[0] >= h], (P, h)
            checked += 1
    assert checked > 0 or max_ctx <= seg


@pytest.mark.parametrize("max_ctx,seg", CONFIGS)
def test_continuations_tile_and_keep_grid_boundaries(max_ctx, seg):
    room = room_of(max_ctx)
    forms = set(M.prefill_forms(seg)) | {32}
    r = random.Random(max_ctx + seg)
    for _ in range(400):
        P = r.randint(2, max_ctx)
        start = r.choice([r.randint(1, P - 1), max(1, P - r.randint(1, 64)), P // 32 * 32 - 32 + r.randint(1, 31)])
        start = min(max(start, 1), P - 1)
        plan = X.plan_continue(P, start, seg, room)
        pos = start
        for i, (a, front, n, F) in enumerate(plan):
            assert a % 32 == 0 and a + front == pos, (P, start, plan)
            assert (front == start % 32) if i == 0 else front == 0, (P, start, plan)
            assert 0 < n and front + n <= F and F in forms and a + F <= room, (P, start, plan)
            assert (a + front) // seg == (a + front + n - 1) // seg, ("a pass crosses a grid point", P, start, plan)
            pos += n
        assert pos == P
        for g in X.grid_points(P, seg, room, start=start):
            if g < P:
                assert X.plan_continue(P, g, seg, room) == [p for p in plan if p[0] >= g], (P, start, g)


@pytest.mark.parametrize("max_ctx,seg", [(32768, 8192), (131072, 8192), (262144, 8192), (131072, 2048),
                                         (262144, 2048)])
def test_continuation_warm_growth(max_ctx, seg, record_property):
    """continuations add only (a) dense-path keys at the fixed width topk and (b) select keys of short forms at the
    first granule (a pass at 0 < a < topk ... that crosses topk keys); counted, and bounded by 2 per form"""
    room = room_of(max_ctx)
    gran = M.dsa_gran(seg)
    cold = X.warm_keys(room, seg, max_ctx, gran, continuation=False)
    cont = X.warm_keys(room, seg, max_ctx, gran, continuation=True)
    extra = cont - cold
    record_property("cold_keys", len(cold))
    record_property("extra_keys", len(extra))
    print(f"\nmax_ctx {max_ctx} seg {seg}: cold DSA keys {len(cold)}, continuation adds {len(extra)}: "
          f"{sorted(extra, key=str)[:12]}")
    assert len(extra) <= 2 * len(M.prefill_forms(seg)) + 2


def test_cold_keys_match_n32_dsa_combos():
    """warm_keys(continuation=False) select keys == serving.dsa_combos's (form, width) set (N32's warm)"""
    from types import SimpleNamespace

    from models.demos.blackhole.nc95.tt import serving as S

    for max_ctx, seg in [(33792, 8192), (131072, 2048), (262144, 8192)]:
        from models.demos.blackhole.nc95.tt import dsa as DSA

        m = SimpleNamespace(max_ctx=max_ctx, cache_rows=lambda c=max_ctx: room_of(c),
                            layers={3: {"kind": "dsa", "mixer": SimpleNamespace(topk=2048, smax=DSA.DSALayer.smax)}})
        st = {"layers": {3: {"k": SimpleNamespace(shape=(1, 1, max_ctx, 256)),
                             "ik": SimpleNamespace(shape=(1, 1, max_ctx, 128))}}}
        combos = set(S.dsa_combos(m, st, seg, continuation=False))
        cont = set(S.dsa_combos(m, st, seg, continuation=True))
        keys_c = X.warm_keys(room_of(max_ctx), seg, max_ctx, M.dsa_gran(seg), continuation=True)
        assert {(F, W) for k, F, W in keys_c if k == "select"} == cont, (max_ctx, seg)
        keys = X.warm_keys(room_of(max_ctx), seg, max_ctx, M.dsa_gran(seg), continuation=False)
        assert {(F, W) for k, F, W in keys if k == "select"} == combos, (max_ctx, seg)


# ------------------------------------------------------------------------------------------------------ decisions


def _tok(n, salt=0):
    return [1000 + (i * 7919 + salt * 31) % 50000 for i in range(n)]


def test_reuse_decisions():
    seg = 8192
    idx = X.PointIndex(seg)
    t1 = _tok(20000)
    # grid points of a cold prefill of t1: 8192 and 16384 (drafter rows written with t1[h])
    for h in X.grid_points(len(t1), seg, 262144):
        idx.add(X.Point(X.prefix_key(t1, h, seg), h, "grid", "host", drafter_token=t1[h]))
    # cold new prompt sharing 17000 tokens: restore at 16384, drafter row valid
    t2 = t1[:17000] + _tok(3000, 1)
    d = X.choose(t2, None, idx)
    assert (d.mode, d.start, d.rewrite_drafter_row) == ("restore", 16384, False)
    # sharing exactly 16384 tokens: the drafter row 16383 was written with t1[16384] != t3[16384]: rewrite it
    t3 = t1[:16384] + _tok(500, 2)
    d = X.choose(t3, None, idx)
    assert (d.mode, d.start, d.rewrite_drafter_row) == ("restore", 16384, True)
    # a lane that holds t1 + 300 generated tokens (pending token at pos): next turn extends it -> own reuse
    gen = _tok(301, 3)
    lane = X.Lane(tokens=t1 + gen, pos=len(t1) + 300, prompt_end=len(t1))
    t4 = t1 + gen + _tok(50, 4)
    d = X.choose(t4, lane, idx)
    assert (d.mode, d.start, d.rewrite_drafter_row) == ("own", lane.pos, False)
    # the frontend dropped the reasoning: the history diverges right after the prompt end -> lane rollback
    t5 = t1 + _tok(40, 5)
    d = X.choose(t5, lane, idx)
    assert (d.mode, d.start) == ("rollback", len(t1))
    # strict cold: own reuse still serves, host points of other kinds are skipped
    idx.add(X.Point(X.prefix_key(t1, len(t1), seg), len(t1), "prompt", "host", drafter_token=t1[0]))
    d = X.choose(t5, None, idx, strict_cold=True)
    assert (d.mode, d.start) == ("restore", 16384)
    d = X.choose(t5, None, idx)
    assert (d.mode, d.start) == ("restore", len(t1))
    # nothing shared: cold
    assert X.choose(_tok(900, 9), lane, idx).mode == "cold"
