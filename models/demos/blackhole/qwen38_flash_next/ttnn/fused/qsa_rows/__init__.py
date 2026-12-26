# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``qsa_rows``: the QSA verify-form glue on the 32-row tile at R real rows, as fused programs.

Each program is bitwise against the op chain it replaces on the rows the tile carries. Rows past R are not zero on the
verify tile; every program masks or ignores them exactly as its chain does.
"""

from __future__ import annotations

import ttnn

from .. import program as fp
from .. import qsa_block
from ..registry import BITWISE, FusedKernel, register

NAME = "qsa_rows"
PAGE = qsa_block.SCORE_CHUNK  # the all-gather page: 1024 bf16 block scores
DEVICES = qsa_block.DEVICES


# the rows one merge takes: the 32-row tile; TP2's row-split merge also a 128-row chunk
MAX_SCORE_ROWS = 4 * ttnn.TILE_SIZE if qsa_block.SCORE_MERGE_ROW_SPLIT else ttnn.TILE_SIZE


def _score_rows_shape(score_rows, mask):
    shape, mshape = tuple(score_rows.shape), tuple(mask.shape)
    if (
        len(shape) != 4
        or shape[:2] != (1, 1)
        or not 1 <= shape[2] <= MAX_SCORE_ROWS
        or shape[3] % PAGE
        or score_rows.dtype != ttnn.bfloat16
        or score_rows.layout != ttnn.ROW_MAJOR_LAYOUT
    ):
        raise ValueError(
            f"score rows must be ROW_MAJOR bf16 [1, 1, 1..{MAX_SCORE_ROWS}, k * {PAGE}], got {score_rows.layout} {shape}"
        )
    if mshape != shape or mask.dtype != ttnn.bfloat16 or mask.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError(
            f"the block mask must be ROW_MAJOR bf16 of the rows' shape {shape}, got {mask.layout} {mshape}"
        )
    return shape[2], shape[3]


def score_blocks_rows(score_rows, mask, *, cluster_axis: int):
    """Program 1: the local block scores ``[1, 1, rows, blocks]`` bf16 ROW_MAJOR summed over the devices, then masked.

    The rows are all-gathered as 1024-column pages and merged by ``qsa_block.score_merge`` (TP4: the all_reduce
    composite's moreh_sum order; TP2: the gathered halves' add of ``_sum_pair_by_gather``); ``mask`` has the same shape
    and masks the rows past R as the chain does. TP1 has no form (one device: nothing to gather or merge)."""

    qsa_block.require_geometry(NAME, DEVICES in (2, 4), "one device has no score pages to merge")
    rows, blocks = _score_rows_shape(score_rows, mask)
    pages = blocks // PAGE
    # row r's chunk c at page r * pages + c; the gather stacks the devices' page runs, device-major
    paged = ttnn.reshape(score_rows, (1, 1, rows * pages, PAGE))
    gathered = ttnn.all_gather(paged, dim=2, cluster_axis=cluster_axis, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(paged)
    if tuple(gathered.shape) != (1, 1, DEVICES * rows * pages, PAGE):
        raise RuntimeError(
            f"gathered score pages have shape {tuple(gathered.shape)}, expected [1, 1, {DEVICES * rows * pages}, {PAGE}]"
        )
    masked = qsa_block.score_merge(gathered, mask)
    ttnn.deallocate(gathered)
    return masked


# QW1: the live score width. Program 1's chain (the indexer output's R-row slice, the page reshape, the all-gather and
# the merge) is sized by the allocated block row (65,536 columns at a 262k launch) while the bounded top-k reads only
# the columns below its device search bound. The live form writes the bound's ceil(bound / 1024) pages of each row
# page-major (score_pages_rows), gathers only that prefix (all_gather's device-side valid_pages_tensor, a core
# change) and merges only those pages (qsa_block.score_merge_live). Every column below the bound is bitwise the full
# chain's; the columns past the live pages are left unwritten and only the bounded top-k reads the result.
# ``QWEN38_QSA_LIVE_SCORE_WIDTH=0`` keeps the allocated-width chain (the off switch).
LIVE_SCORE_WIDTH_ENV = "QWEN38_QSA_LIVE_SCORE_WIDTH"
SCORE_PAGES = fp.kernel_source(NAME, "score_pages.cpp")
SCORE_PAGES_MAX_CORES = 64


def live_score_width_enabled() -> bool:
    """The switch (default on) and a build whose ``all_gather`` takes ``valid_pages_tensor`` (else the full chain)."""

    import os

    return os.environ.get(LIVE_SCORE_WIDTH_ENV, "1") != "0" and live_gather_supported()


_LIVE_GATHER_SUPPORTED = None


def live_gather_supported() -> bool:
    """Whether this ttnn's ``all_gather`` binding has the device-side length (its signature line names it)."""

    global _LIVE_GATHER_SUPPORTED
    if _LIVE_GATHER_SUPPORTED is None:
        _LIVE_GATHER_SUPPORTED = "valid_pages_tensor" in (getattr(ttnn.all_gather, "__doc__", "") or "")
    return _LIVE_GATHER_SUPPORTED


def score_pages_rows(local_scores, rows: int, bound, width: int | None = None):
    """Program 1a: the first ``rows`` local score rows' live 1024-column pages, page-major, and their count.

    ``local_scores`` is the indexer's ``[1, 1, >= rows, >= W]`` bf16 ROW_MAJOR (the chain's rows are ``blocks + 32``
    wide: the window tile), of which the first ``width`` = W columns (default: all) are paged; ``bound`` the block
    top-k's device search bound (uint32 ``[1, 1, 1, 1]``). Returns ``(paged, count)``: ``paged`` ``[1, 1, rows * P, 1024]`` with row r's chunk
    c at page ``c * rows + r`` for the live chunks ``c < ceil(bound / 1024)`` (all P for a bound of 0 or past W; the
    pages past them unwritten), and ``count`` the uint32 ``[1, 1, 1, 1]`` live page count (the all-gather's
    ``valid_pages_tensor``). Replaces the slice of the R rows and the page reshape."""

    shape = tuple(local_scores.shape)
    width = shape[3] if width is None else int(width)
    if (
        len(shape) != 4
        or shape[:2] != (1, 1)
        or not 1 <= rows <= min(shape[2], ttnn.TILE_SIZE)
        or width % PAGE
        or not PAGE <= width <= shape[3]
        or local_scores.dtype != ttnn.bfloat16
        or local_scores.layout != ttnn.ROW_MAJOR_LAYOUT
    ):
        raise ValueError(
            f"score_pages_rows takes ROW_MAJOR bf16 [1, 1, >= {rows}, >= W] local scores and a width W = k * {PAGE}, "
            f"got {local_scores.layout} {shape}, W = {width}"
        )
    if tuple(bound.shape) != (1, 1, 1, 1) or bound.dtype != ttnn.uint32:
        raise ValueError(f"the bound must be a uint32 [1, 1, 1, 1], got {bound.dtype} {tuple(bound.shape)}")
    pages = width // PAGE
    mesh = local_scores.device()
    paged = fp.allocate((1, 1, rows * pages, PAGE), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh)
    count = fp.allocate((1, 1, 1, 1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh)
    grid = mesh.compute_with_storage_grid_size()
    cores_n = min(rows * pages, SCORE_PAGES_MAX_CORES, grid.x * grid.y)
    work = fp.split_work(cores_n, mesh)
    cores = fp.core_rectangle(work, mesh)
    kernel = fp.reader_kernel(
        SCORE_PAGES,
        cores,
        [*fp.accessor_args(local_scores), *fp.accessor_args(paged), *fp.accessor_args(bound), *fp.accessor_args(count)],
        [
            (
                w.core,
                [
                    local_scores.buffer_address(),
                    paged.buffer_address(),
                    bound.buffer_address(),
                    count.buffer_address(),
                    rows,
                    pages,
                    i,
                    cores_n,
                ],
            )
            for i, w in enumerate(work)
        ],
    )
    cbs = [fp.cb_descriptor(0, ttnn.bfloat16, 192 + 2 * qsa_block.TILE_BF16, 1, cores)]
    fp.run_program([local_scores, bound, paged, count], fp.program_descriptor([kernel], cbs=cbs))
    return paged, count


def gather_score_pages_live(local_scores, rows: int, width: int, bound, *, cluster_axis: int):
    """Program 1, live form, up to the merge: the live 1024-column pages of the first ``rows`` local score rows
    (score_pages_rows), all-gathered over their device-side length: ``[1, 1, DEVICES * rows * P, 1024]``, device d's row
    r chunk c at page ``d * rows * P + c * rows + r``, the pages past the live ones unwritten."""

    paged, count = score_pages_rows(local_scores, rows, bound, width)
    gathered = ttnn.all_gather(
        paged,
        dim=2,
        cluster_axis=cluster_axis,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        valid_pages_tensor=count,
    )
    ttnn.deallocate(paged)
    ttnn.deallocate(count)
    pages = width // PAGE
    if tuple(gathered.shape) != (1, 1, DEVICES * rows * pages, PAGE):
        raise RuntimeError(
            f"gathered score pages have shape {tuple(gathered.shape)}, expected [1, 1, {DEVICES * rows * pages}, {PAGE}]"
        )
    return gathered


def score_blocks_rows_live(local_scores, mask, bound, *, cluster_axis: int):
    """Program 1, live form (QW1): the masked block scores ``[1, 1, R, W]`` of the first R = ``mask.shape[2]`` local
    score rows, bitwise :func:`score_blocks_rows` on the R-row slice for every column below the live pages'
    ``ceil(bound / 1024) * 1024`` (the columns past them unwritten; only the bounded top-k reads the result).

    score_pages_rows, the all-gather of the live page prefix (device-side length), qsa_block.score_merge_live."""

    qsa_block.require_geometry(NAME, DEVICES in (2, 4), "one device has no score pages to merge")
    rows = int(mask.shape[2])
    width = int(mask.shape[3])
    if tuple(mask.shape)[:2] != (1, 1) or width > int(local_scores.shape[3]):
        raise ValueError(
            f"the mask must be [1, 1, R, W], W at most the scores' width {int(local_scores.shape[3])}, "
            f"got {tuple(mask.shape)}"
        )
    gathered = gather_score_pages_live(local_scores, rows, width, bound, cluster_axis=cluster_axis)
    masked = qsa_block.score_merge_live(gathered, mask, bound, rows)
    ttnn.deallocate(gathered)
    return masked


def score_blocks_rows_composed(score_rows, mask, *, cluster_axis: int, topology=None):
    """The unfused op chain: the TP sum over the devices (ttnn/qsa.py ``_sum_over_tp``: TP4 ``ttnn.all_reduce``, TP2
    the all-gather and add of ``_sum_pair_by_gather``), then the mask add."""

    _score_rows_shape(score_rows, mask)
    dram = ttnn.DRAM_MEMORY_CONFIG
    if DEVICES == 2:
        from ...qsa import _sum_pair_by_gather

        scores = _sum_pair_by_gather(score_rows)  # consumes its operand: the caller's rows stay through a copy
    else:
        kwargs = {} if topology is None else {"topology": topology}
        scores = ttnn.all_reduce(score_rows, cluster_axis=cluster_axis, memory_config=dram, **kwargs)
    masked = ttnn.add(scores, mask, memory_config=dram, fast_and_approximate_mode=False)
    ttnn.deallocate(scores)
    return masked


def selection_rows(
    block_ids, sentinel_pad, block_offsets_rows, row_keep_bits, row_fill, page_table=None, page_size=0, table_step=0
):
    """Program 3: the verify tile's sparse-attention token-id rows [1, 1, 32, 2080] uint32 from the top-k block ids.

    The decode ``qsa_selection_row`` program on the 32 rows, with a one-row ``sentinel_pad`` and per-row
    ``block_offsets_rows`` [1, 1, 32, 2048]; ``page_table`` / ``page_size`` / ``table_step`` its PAGED form (M4 W16b)."""

    shape = tuple(block_ids.shape)
    if shape != (1, 1, fp.TILE, qsa_block.BLOCK_IDS):
        raise ValueError(
            f"the verify selection takes the 32-row block ids [1, 1, 32, {qsa_block.BLOCK_IDS}], got {shape}"
        )
    return qsa_block.selection_row(
        block_ids,
        sentinel_pad,
        block_offsets_rows,
        row_keep_bits,
        row_fill,
        page_table=page_table,
        page_size=page_size,
        table_step=table_step,
    )


def selection_rows_composed(block_ids, sentinel_pad_rows, block_offsets_rows, row_keep_bits, row_fill):
    """The unfused op chain (ttnn/qsa.py ``_materialize_rows_chunk``); ``sentinel_pad_rows`` is [1, 1, 32, 32]."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    starts = ttnn.bitwise_left_shift(block_ids, 2, memory_config=dram)
    repeated = ttnn.repeat_interleave(starts, repeats=qsa_block.COMPRESS_RATIO, dim=3, memory_config=dram)
    expanded = ttnn.add(repeated, block_offsets_rows, memory_config=dram)
    template = ttnn.concat([expanded, sentinel_pad_rows], dim=3, memory_config=dram)
    kept = ttnn.bitwise_and(template, row_keep_bits, memory_config=dram)
    out = ttnn.bitwise_or(kept, row_fill, memory_config=dram)
    for t in (starts, repeated, expanded, template, kept):
        ttnn.deallocate(t)
    return out


register(
    FusedKernel(
        name=NAME,
        replaces=(
            "the QSA verify-form glue on the 32-row tile: program 1 the indexer scores' all-reduce composite + mask add "
            "(6 programs/layer) as one all-gather + the fused score merge over the rows; program 2 the main tail with the "
            "rows' KV stage; program 3 the selection's integer chain (6 programs/layer) as the decode selection program"
        ),
        tolerance=BITWISE,
        fused=score_blocks_rows,
        composed=score_blocks_rows_composed,
        gate=None,  # the family's device tests are the component gate
    )
)

# program 2: the main tail with the verify rows' KV stage (the attribute is the function; the module stays importable
# through sys.modules)
from .main_tail_rows import kv_stage, main_tail_rows, main_tail_rows_composed  # noqa: E402

# program 5: the post-attention glue as one 48-core program; kernels, input contract and composed chain live in
# post_attention_rows.py, the launch here
from .post_attention_rows import (  # noqa: E402
    ITEMS as PA_ITEMS,
    PA_COMPUTE,
    PA_NAME,
    PA_READER,
    PA_WRITER,
    _check_inputs as _pa_inputs,
    post_attention_rows_composed,
)


def post_attention_rows_admits(attention, qg_ws, qg_first: int = 0) -> bool:
    """Program 5's input contract: admitted at the process's TP (``TP_ADMITTED``) with one local K/V head, the qg
    projection as one row tile ``[1, 1, 1..32, QG_WIDTH]`` (its own shard, ``qg_first`` 0) or the merged projection
    shard holding the ``QG_WIDTH``-column window from tile ``qg_first``, and sparse_sdpa's ROW_MAJOR
    ``[1, 32, rows, 256]``; any other form keeps the op chain.

    ``QG_WIDTH`` is the process's local heads' (3072 at TP4): a bare shard must be exactly that window, so a shard of
    another width never has only some of its heads gated."""

    if not qsa_block.tp_admitted(PA_NAME) or qsa_block.LOCAL_KV_HEADS != 1:
        return False
    if not (fp.is_row_tile(qg_ws) and fp.is_tile_width(qg_ws) and qg_ws.layout == ttnn.TILE_LAYOUT):
        return False  # the linear's tile shard, one row tile wide enough for the qg window
    rows = int(qg_ws.shape[-2])
    window_tiles = qsa_block.QG_WIDTH // fp.TILE
    width_tiles = fp.tile_width_of(qg_ws) // fp.TILE
    shape = tuple(attention.shape)
    return (
        len(shape) == 4
        and shape[:2] == (1, qsa_block.SPARSE_HEADS)
        and 1 <= shape[2] <= rows  # D40 D: the live rows' attention (the rows past it read as zero)
        and shape[3] == qsa_block.HEAD_DIM
        and attention.dtype == ttnn.bfloat16
        and attention.layout == ttnn.ROW_MAJOR_LAYOUT
        and qg_first + window_tiles <= width_tiles
        and (qg_first > 0 or width_tiles == window_tiles)  # a bare qg shard is exactly the local heads' columns
    )


def post_attention_rows(attention, qg_ws, *, memory_config=None, qg_first: int = 0):
    """sigmoid(gate) x attention for the local heads -> the head-major ``[1, 1, rows, OUT_WIDTH]`` bf16 TILE row.

    ``attention`` is sparse_sdpa's ROW_MAJOR ``[1, 32, rows, 256]``; the gates are the second 256 columns of each head's
    512 in ``qg_ws`` from tile ``qg_first``. One core per (head, tile column): one local K/V head only."""

    qsa_block.require_geometry(PA_NAME, qsa_block.LOCAL_KV_HEADS == 1, "the rows read one K/V head's 256 columns")
    rows = _pa_inputs(attention, qg_ws, qg_first)
    attention_rows = int(attention.shape[2])  # the reader zero-fills the tile rows past it (D40 D: the live rows)
    mesh = qg_ws.device()
    out = fp.allocate(
        (1, 1, rows, qsa_block.OUT_WIDTH),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        mesh,
        memory_config or ttnn.DRAM_MEMORY_CONFIG,
    )
    work = fp.split_work(len(PA_ITEMS), mesh)
    if any(w.count != 1 for w in work):
        raise RuntimeError(
            f"{PA_NAME} wants one core per output tile ({len(PA_ITEMS)}); the grid gives {len(work)} cores"
        )
    cores = fp.core_rectangle(work, mesh)
    cbs = [fp.cb_descriptor(cb, ttnn.bfloat16, fp.TILE_BYTES[ttnn.bfloat16], 1, cores) for cb in (0, 1, 2, 3, 16)]
    reader = fp.reader_kernel(
        PA_READER,
        cores,
        [*fp.accessor_args(attention), *fp.accessor_args(qg_ws)],
        [
            (
                w.core,
                [attention.buffer_address(), qg_ws.buffer_address(), attention_rows, *PA_ITEMS[w.start], qg_first],
            )
            for w in work
        ],
    )
    compute = fp.compute_kernel(PA_COMPUTE, cores, [], [(w.core, []) for w in work], fp32_dest=True)
    writer = fp.writer_kernel(
        PA_WRITER,
        cores,
        fp.accessor_args(out),
        [
            (w.core, [out.buffer_address(), PA_ITEMS[w.start][0] * qsa_block.HEAD_TILES + PA_ITEMS[w.start][1]])
            for w in work
        ],
    )
    # the output is head-sharded on dim 3
    meta = fp.program_meta(
        NAME,
        "post_attention_rows",
        outputs=((out, 3),),
    )
    return fp.run_program([attention, qg_ws, out], fp.program_descriptor([reader, compute, writer], cbs=cbs), meta=meta)


register(
    FusedKernel(
        name=PA_NAME,
        replaces=(
            "the QSA verify tile's post-attention glue (12 programs per attention layer: the gate's copy, slices and "
            "concat; the local heads' slice, tilize, sigmoid, multiply, slices, concat and the move into the "
            "out-projection shard) as one 48-core program, one core per (head, tile column)"
        ),
        tolerance=BITWISE,
        fused=post_attention_rows,
        composed=post_attention_rows_composed,
        admits=post_attention_rows_admits,
        gate=None,
    )
)


# program 6 (D40 C): the verify tile's index tail (query tail + pooled compressed-index write) as one program
from .index_tail_rows import IT_NAME, index_tail_rows, index_tail_rows_composed  # noqa: E402

register(
    FusedKernel(
        name=IT_NAME,
        replaces=(
            "the QSA verify tile's index tail (~20 programs per attention layer: the index query's head slices, concat, "
            "rms_norm and partial RoPE; the raw rows' copy, the raw window concat, the 0.25-select pooling matmul, "
            "rms_norm, block-start RoPE and per completed block a one-hot row pick, shard move and paged_update_cache)"
        ),
        tolerance=BITWISE,
        fused=index_tail_rows,
        composed=index_tail_rows_composed,
        gate=None,  # stateful: writes raw_rows and the compressed cache in place
    )
)


__all__ = [
    "NAME",
    "IT_NAME",
    "index_tail_rows",
    "index_tail_rows_composed",
    "post_attention_rows_admits",
    "PA_NAME",
    "post_attention_rows",
    "post_attention_rows_composed",
    "kv_stage",
    "main_tail_rows",
    "main_tail_rows_composed",
    "score_blocks_rows",
    "score_blocks_rows_composed",
    "gather_score_pages_live",
    "score_blocks_rows_live",
    "score_pages_rows",
    "live_score_width_enabled",
    "selection_rows",
    "selection_rows_composed",
]
