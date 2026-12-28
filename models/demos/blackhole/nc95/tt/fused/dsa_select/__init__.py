# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The DSA indexer's selection for the rows of a step (N5b): scores, then the top-k.

    scores, end = score(qi, weights, keys, positions, Sp, rt=.., pv=..)     # one lane; score_lanes: up to four, the same program
    idx = topk_large_indices(scores, k=2048, valid_length_tensor=end)       # or for all lanes at once rust.pool_rows

A row's score of key s is sum_h relu(q_h . k_s) * w_h, in fp32 and rounded to bf16, and minus infinity for the keys behind the row's position.
Selection rule: the 2048 largest bf16 scores of the keys that the row can see. Of keys whose equal scores are the 2048th, which ones are kept
follows from the order in which the top-k merges, not from their positions.

The top-k looks at the first `end` keys: whole chunks of 2048, up to the step's bucket of keys. So a row has the same `end`, and the same order of
tied keys, in a step of one row and in one of several (N6b); the order changes the attention's summation order. Columns behind `end` are not
written: nobody reads them."""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.nc95.tt import fused as F
from models.demos.blackhole.nc95.tt.fused import small_rust
from models.demos.blackhole.nc95.tt.fused.rust_toolchain import refuse

TOPK = 2048
SCORE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "score.rs")
LANES_MAX, ROWS_MAX = 4, 16  # score.rs
# N24: top-k splits for every R <= SPLIT_ROWS (topk_splits). 24: the most that R = 4 still gets on the grid (4 x 32
# is capped by cores / rows); rows of <= 24 chunks (W <= 49152) keep the old R = 1 tree, <= 21 the old R = 3 tree.
SPLITS = int(os.environ.get("NC95_DSA_TOPK_SPLITS", "24"))
SPLIT_ROWS = 4


def score(qi, wts, ik, pos_f, Sp: int, cores: int | None = None, rt=None, pv=None, row0: int = 0, rows: int | None = None):
    """The scores of one lane: (bf16 row-major [1, 1, rows, W], the search's end, uint32 [1, 1, 1, 1]).

    qi: bf16 in tiles [1, 1, R, 512]; wts: fp32 in tiles [1, 1, R, 4], the heads' weights; the lane has `rows` rows from row0 on (all). ik: the
    keys, bf16 in tiles [1, 1, keys, 128]. pos_f: fp32 in tiles [1, 1, rows, 1], the rows' positions.
    rt (N52): (fp32 tile whose row 0 is `base`, add, smax): the bucket is that of base + add keys, at most smax, worked out on the card, and W is
    smax in whole chunks. Without it the bucket is Sp, which has to be at least 2048. pv (N54): the lane's view of `ik` as a pool."""
    return _scores(qi, wts, ik, [(pos_f, rt, pv, row0, int(tuple(qi.shape)[-2]) if rows is None else rows)], Sp, cores)[0]


def score_lanes(qi, wts, ik, lanes, cores: int | None = None):
    """DS3: the same for up to four lanes in one program: [(scores, end)]. lanes: [(pos_f, rt, pv, row0, rows)], with the same rows, page table, add
    and smax; each lane gets what its own `score` gives."""
    return _scores(qi, wts, ik, lanes, None, cores)


def unsupported(qi, wts, ik, lanes, Sp) -> str | None:
    """What there is no kernel for, or None"""
    if not 1 <= len(lanes) <= LANES_MAX:
        return f"{len(lanes)} lanes"
    _, rt, pv, _, rows = lanes[0]
    for _, r, v, row0, n in lanes:
        if n != rows or (r is None) != (rt is None) or (v is None) != (pv is None) or r is not None and tuple(r[1:]) != tuple(rt[1:]):
            return "lanes of different forms"
        if v is not None and (v.table is not pv.table or v.lbs != pv.lbs):
            return "two page tables"
        if not (1 <= n <= ROWS_MAX and 0 <= row0 <= row0 + n <= min(ROWS_MAX, *(int(tuple(x.shape)[-2]) for x in (qi, wts)))):
            return f"rows {row0} to {row0 + n - 1}"
    if len(lanes) > 1 and pv is None:
        return "several lanes without a pool"
    most = Sp if rt is None else rt[2]
    if most % 32 or most < TOPK or any((int(tuple(ik.shape)[-2]) if v is None else v.rows) < most for _, _, v, _, _ in lanes):
        return f"{most} keys"
    forms = [(x.dtype, x.layout, int(tuple(x.shape)[-1])) for x in (qi, wts, ik)]
    if forms != [(ttnn.bfloat16, ttnn.TILE_LAYOUT, 512), (ttnn.float32, ttnn.TILE_LAYOUT, 4), (ttnn.bfloat16, ttnn.TILE_LAYOUT, 128)]:
        return f"{forms}"
    return None


def _scores(qi, wts, ik, lanes, Sp, cores):
    refuse("score", unsupported(qi, wts, ik, lanes, Sp))
    from models.demos.blackhole.nc95.tt.decode import MIN_BUCKET

    mesh, L = qi.device(), len(lanes)
    _, rt, pv, _, rows = lanes[0]
    add, most = (0, Sp) if rt is None else (int(rt[1]), int(rt[2]))
    W = -(-most // TOPK) * TOPK
    outs = [F.allocate((1, 1, rows, W), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh) for _ in lanes]
    ends = [F.allocate((1, 1, 1, 1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh) for _ in lanes]
    each = lambda values, none: [*values, *[none] * (LANES_MAX - L)]  # noqa: E731
    positions, bases = [x[0] for x in lanes], [] if rt is None else [x[1][0] for x in lanes]
    table = None if pv is None else pv.table
    tensors = dict(q=qi, keys=ik, weights=wts, at=each(positions, None) + (each(bases, None) if bases else [None] * LANES_MAX), table=table,
                   out=each(outs, None), length=each(ends, None))
    grid = mesh.compute_with_storage_grid_size()
    n, gy = min(cores or 1 << 16, int(grid.x) * int(grid.y)), int(grid.y)
    numbers = dict(cores=n, lanes=L, rows=rows, first=each([int(x[3]) for x in lanes], 0), entry=each([0 if pv is None else int(x[2].lane) for x in lanes], 0),
                   shift=0 if pv is None else int(pv.lbs), paged=pv is not None, fixed=0 if rt is not None else Sp, add=add, least=MIN_BUCKET, most=most)
    constants = dict(WIDTH=W, TABLE=16 if pv is None else int(pv.width))
    compute = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True)
    program = small_rust.program(SCORE, constants, tensors, numbers, (n, gy), lambda: [((i // gy, i % gy), dict(core=i)) for i in range(n)], mesh, compute)
    F.run([qi, ik, wts, *positions, *bases, *([] if table is None else [table]), *outs, *ends], program)
    return list(zip(outs, ends))


def topk_splits(R: int) -> int:
    """num_row_splits of an R-row call. The op splits each row over min(request, 64, cores / R, W / 2048 chunks)
    cores and returns tied scores in the order of that split tree, so a row's selection order (the attention's
    summation order) depends on the effective split count (n24_topk_splits: the order groups are exactly the
    effective counts). N24: one request for every R <= SPLIT_ROWS (verify rows at depth <= 3; B=2 lanes call per
    lane), so a committed position's top-k order does not depend on the verify row count (was 32 at R = 1, 21 at
    R = 3, 16 at R = 4: depth 3 left decode above 16 chunks, W > 32768, depth 2 above 21). Needs SPLIT_ROWS x SPLITS
    cores. 0 = the old per-R rule."""
    if SPLITS and R <= SPLIT_ROWS:
        return SPLITS
    return 32 if R == 1 else max(2, 64 // R)


def topk(scores, bound):
    R = int(tuple(scores.shape)[-2])
    return ttnn.experimental.topk_large_indices(scores, k=TOPK, valid_length_tensor=bound, num_row_splits=topk_splits(R))
