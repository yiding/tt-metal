# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""qsa_rows program 6, ``index_tail_rows`` (D40 C): the verify tile's index tail as one program.

Replaces the verify chain's index query tail (head split, rms_norm, partial RoPE) and its compressed-index write (the
raw rows' copy, the window concat, the 0.25-select pooling matmul, rms_norm, block-start RoPE, and per completed block a
one-hot row pick, a shard move and paged_update_cache): about 20 programs per layer. The layout is the decode
``qsa_block.index_tail``'s: a norm core and a rope core per local index head, pair 0 also taking the key. The query
kernels are the decode program's on the 32 tile rows; the key path pools as the chain does (the pool select times the
raw window on the matmul LLK, both K tiles accumulated in the fp32 dest: the op's single K block), then the decode norm
and RoPE on the pooled tile, and writes rows b < blocks (compressed blocks P // 4 + b) to the cache, -0 canonicalized
as the chain's one-hot pick does. Bitwise against :func:`index_tail_rows_composed` (the chain), flat or paged.
"""

from __future__ import annotations

import ttnn

from .. import program as fp
from .. import qsa_block
from ..qsa_block import (
    BF16,
    FP32,
    INDEX_HEAD_DIM,
    INDEX_TAIL,
    INDEX_TILES,
    LANE_COLUMNS,
    LOCAL_INDEX_HEADS,
    POS_PAGE,
    POSC_BYTES,
    ROPE_DIM,
    TILE_BF16,
    CB_POS_R,
    CB_POS_W,
    CB_POSCR,
    CB_POSCW,
)

NAME = "qsa_rows"
IT_NAME = "qsa_rows_index_tail"
IT_READER_NORM = fp.kernel_source(NAME, "index_rows_reader_norm.cpp")
IT_COMPUTE_NORM = fp.kernel_source(NAME, "index_rows_compute_norm.cpp")
IT_WRITER_NORM = fp.kernel_source(NAME, "index_rows_writer_norm.cpp")
IT_WRITER_ROPE = fp.kernel_source(NAME, "index_rows_writer_rope.cpp")
CB_WINDOW, CB_PSEL = 10, 11  # index_rows_cbs.h
RAW_WINDOW_ROWS = 64
# the decode index_tail's CBs (qsa_block._INDEX_TAIL_CBS) less the ring's (10..14) and the raw-key scratch (31)
_CBS = tuple(
    entry for entry in qsa_block._INDEX_TAIL_CBS if entry[0] not in (10, 11, 12, 13, 14, 31)
) + ((CB_WINDOW, BF16, 2 * INDEX_TILES), (CB_PSEL, BF16, 2))


def _expect(tensor, shape, dtype, layout, label: str) -> None:
    qsa_block._expect(tensor, shape, dtype, layout, label)


def _check_inputs(
    index_q_ws,
    raw_key_ws,
    position,
    pool_select,
    history,
    raw_rows,
    cos,
    sin,
    block_cos,
    block_sin,
    cache,
    blocks,
    index_q_first: int = 0,
    index_k_first: int = 0,
):
    heads = LOCAL_INDEX_HEADS
    for tensor, first, width, label in (
        (index_q_ws, index_q_first, heads * INDEX_HEAD_DIM, "index query"),
        (raw_key_ws, index_k_first, INDEX_HEAD_DIM, "raw key"),
    ):
        if fp.rows_of(tensor) != fp.TILE:
            raise ValueError(f"{label} must be the 32-row tile, got {tuple(tensor.shape)}")
        qsa_block._window(tensor, first, width, label)
    _expect(position, (1, 1, 1, 1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, "position")
    _expect(pool_select, (1, 1, fp.TILE, RAW_WINDOW_ROWS), BF16, ttnn.TILE_LAYOUT, "pool select")
    for tensor, label in ((history, "raw history"), (raw_rows, "raw rows")):
        _expect(tensor, (1, 1, fp.TILE, INDEX_HEAD_DIM), BF16, ttnn.TILE_LAYOUT, label)
    for tensor, label in ((cos, "cos"), (sin, "sin"), (block_cos, "block cos"), (block_sin, "block sin")):
        _expect(tensor, (1, 1, fp.TILE, ROPE_DIM), BF16, ttnn.TILE_LAYOUT, label)
    shape = tuple(cache.shape)
    if len(shape) != 4 or shape[1] != 1 or shape[2] % fp.TILE or shape[3] != INDEX_HEAD_DIM or cache.dtype != BF16:
        raise ValueError(f"compressed cache must be TILE bf16 [n, 1, 32k, 128], got {shape}")
    if cache.layout != ttnn.TILE_LAYOUT:
        raise ValueError("compressed cache must be TILE")
    if blocks not in (1, 2):
        raise ValueError(f"a verify pass completes one or two compressed blocks, got {blocks}")


def index_tail_rows(
    index_q_ws,
    raw_key_ws,
    position,
    pool_select,
    history,
    raw_rows,
    index_q_norm,
    index_k_norm,
    cos,
    sin,
    block_cos,
    block_sin,
    compressed_cache,
    *,
    blocks: int = 2,
    eps: float = qsa_block.EPS,
    page_table=None,
    page_size: int = 0,
    index_q_first: int = 0,
    index_k_first: int = 0,
):
    """The verify tile's index tail; returns the rotated index queries ``[1, LOCAL_INDEX_HEADS, 32, 128]`` bf16 TILE.

    ``index_q_ws`` / ``raw_key_ws``: the index projections' 32-row TILE shards. ``position`` the pass's P (uint32
    ROW_MAJOR [1, 1, 1, 1]), ``pool_select`` [1, 1, 32, 64] the pass's 0.25-select of blocks P // 4 (row 0) and
    P // 4 + 1 (row 1) over the raw window [``history`` | this pass's raw keys]; ``raw_rows`` takes the raw keys. The
    tables are [1, 1, 32, 64] (row j at P + j; block-start row b at block P // 4 + b). ``compressed_cache`` takes rows
    b < ``blocks`` of the pooled, normed and rotated keys at P // 4 + b: flat [1, 1, H, 128] or (``page_table`` /
    ``page_size``) the index pool [blocks, 1, page_size / 4, 128] through table row 0. ``index_q_first`` /
    ``index_k_first`` (DQ2): the windows' first tiles when the inputs are a stacked projection tile (0: their own)."""

    _check_inputs(
        index_q_ws,
        raw_key_ws,
        position,
        pool_select,
        history,
        raw_rows,
        cos,
        sin,
        block_cos,
        block_sin,
        compressed_cache,
        blocks,
        index_q_first,
        index_k_first,
    )
    for label, weight in (("index_q_norm", index_q_norm), ("index_k_norm", index_k_norm)):
        _expect(weight, (1, 1, 1, INDEX_HEAD_DIM), BF16, ttnn.TILE_LAYOUT, label)
    if page_table is not None and tuple(compressed_cache.shape)[2] != page_size // 4:
        raise ValueError(f"the paged index pool must be [blocks, 1, {page_size // 4}, 128]")
    heads = LOCAL_INDEX_HEADS
    mesh = index_q_ws.device()
    out = fp.allocate((1, heads, fp.TILE, INDEX_HEAD_DIM), BF16, ttnn.TILE_LAYOUT, mesh)
    # pair u: norm core (u % 8, 2 (u // 8)), rope core below; pair u takes query head u, pair 0 also the key
    pairs = heads
    pair_rows = -(-pairs // LANE_COLUMNS)
    qsa_block._require_grid(mesh, min(pairs, LANE_COLUMNS), 2 * pair_rows, "index_tail_rows pairs")
    norm_cores, rope_cores = qsa_block._lane_cores(pairs, 0, 2), qsa_block._lane_cores(pairs, 1, 2)
    coords = qsa_block.noc_coords(mesh, [*norm_cores, *rope_cores])
    norm_set, rope_set = qsa_block._core_rows(norm_cores), qsa_block._core_rows(rope_cores)
    both = qsa_block._rect(0, 0, min(pairs, LANE_COLUMNS) - 1, 2 * pair_rows - 1)
    cbs = [fp.cb_descriptor(index, dtype, fp.TILE_BYTES[dtype], pages, both) for index, dtype, pages in _CBS]
    cbs += [fp.cb_descriptor(cb, ttnn.uint32, POS_PAGE, 1, both) for cb in (CB_POS_R, CB_POS_W)]
    cbs += [fp.cb_descriptor(cb, ttnn.uint32, POSC_BYTES, 1, both) for cb in (CB_POSCR, CB_POSCW)]
    acc = fp.accessor_args
    xy = lambda c: coords[(c.x, c.y)]
    lanes = range(pairs)
    do_key = [int(u == 0) for u in lanes]
    do_query = [u + 1 for u in lanes]
    defines = [("INDEX_TAIL_QUERY_HEADS", str(heads))] if heads > 1 else []
    paged_compile, paged_args, paged_defines, paged_io = qsa_block._paged_kernel_args(page_table, page_size)
    kernels = [
        fp.reader_kernel(
            IT_READER_NORM,
            norm_set,
            [
                qsa_block._bits(eps),
                *acc(index_q_ws),
                *acc(raw_key_ws),
                *acc(history),
                *acc(pool_select),
                *acc(index_q_norm),
                *acc(index_k_norm),
                *acc(raw_rows),
            ],
            [
                (
                    norm_cores[u],
                    [
                        index_q_ws.buffer_address(),
                        raw_key_ws.buffer_address(),
                        history.buffer_address(),
                        pool_select.buffer_address(),
                        index_q_norm.buffer_address(),
                        index_k_norm.buffer_address(),
                        raw_rows.buffer_address(),
                        index_q_first + INDEX_TILES * u,
                        index_k_first,
                        do_key[u],
                        do_query[u],
                    ],
                )
                for u in lanes
            ],
        ),
        fp.compute_kernel(
            IT_COMPUTE_NORM,
            norm_set,
            [],
            [(norm_cores[u], [do_key[u], do_query[u]]) for u in lanes],
            fp32_dest=True,
        ),
        fp.writer_kernel(
            IT_WRITER_NORM,
            norm_set,
            [*acc(out), *acc(compressed_cache), *acc(position), *paged_compile],
            [
                (
                    norm_cores[u],
                    [
                        out.buffer_address(),
                        compressed_cache.buffer_address(),
                        position.buffer_address(),
                        *xy(rope_cores[u]),
                        do_key[u],
                        blocks,
                        do_query[u],
                        *paged_args,
                    ],
                )
                for u in lanes
            ],
            [*defines, *paged_defines],
        ),
        # the decode index_tail's rope core: lane 0's block-start rows are the tables' own rows (no row copy)
        fp.reader_kernel(
            INDEX_TAIL["reader_rope"],
            rope_set,
            [*acc(cos), *acc(sin), *acc(block_cos), *acc(block_sin)],
            [
                (
                    rope_cores[u],
                    [
                        cos.buffer_address(),
                        sin.buffer_address(),
                        block_cos.buffer_address(),
                        block_sin.buffer_address(),
                        fp.TILE,
                        *xy(norm_cores[u]),
                        0,
                        do_key[u],
                        do_query[u],
                    ],
                )
                for u in lanes
            ],
        ),
        fp.compute_kernel(
            INDEX_TAIL["compute_rope"],
            rope_set,
            [],
            [(rope_cores[u], [do_key[u], do_query[u]]) for u in lanes],
            fp32_dest=False,
        ),
        fp.writer_kernel(
            IT_WRITER_ROPE,
            rope_set,
            [*acc(out), *acc(compressed_cache), *acc(position), *paged_compile],
            [
                (
                    rope_cores[u],
                    [
                        out.buffer_address(),
                        compressed_cache.buffer_address(),
                        position.buffer_address(),
                        do_key[u],
                        blocks,
                        do_query[u],
                        *paged_args,
                    ],
                )
                for u in lanes
            ],
            [*defines, *paged_defines],
        ),
    ]
    semaphores = [fp.semaphore_descriptor(i, both) for i in range(3)]
    io = qsa_block._io(
        index_q_ws,
        raw_key_ws,
        position,
        pool_select,
        history,
        raw_rows,
        index_q_norm,
        index_k_norm,
        cos,
        sin,
        block_cos,
        block_sin,
        compressed_cache,
        *paged_io,
        out,
    )
    return fp.run_program(io, fp.program_descriptor(kernels, cbs=cbs, semaphores=semaphores))


def index_tail_rows_composed(
    index_q_ws,
    raw_key_ws,
    block_index_i32,
    pool_select,
    history,
    raw_rows,
    index_q_norm,
    index_k_norm,
    cos,
    sin,
    block_cos,
    block_sin,
    compressed_cache,
    row_selects,
    *,
    eps: float = qsa_block.EPS,
    page_table=None,
):
    """The verify chain, op for op as ttnn/qsa.py runs it (``_index_projection_rows``' query tail after the linears'
    interleaved copies, then ``_write_compressed_index_verify``). ``block_index_i32`` / ``row_selects``: the pass's
    int32 block indices and the chunk constants' one-hot row picks, one per completed block."""

    from models.demos.blackhole.qwen36.tt.attention.rope_tp import apply_partial_rope_prefill

    mesh = index_q_ws.device()
    config = ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    dram = ttnn.DRAM_MEMORY_CONFIG
    heads, rows = LOCAL_INDEX_HEADS, fp.TILE
    index_q = ttnn.to_memory_config(index_q_ws, dram)
    raw_key = ttnn.to_memory_config(raw_key_ws, dram)
    temporaries = []
    if heads > 1:
        parts = [
            ttnn.slice(index_q, (0, 0, 0, h * INDEX_HEAD_DIM), (1, 1, rows, (h + 1) * INDEX_HEAD_DIM), memory_config=dram)
            for h in range(heads)
        ]
        stacked = ttnn.concat(parts, dim=1, memory_config=dram)
        temporaries += [index_q, *parts]
        index_q = stacked
    normalized = ttnn.rms_norm(index_q, epsilon=eps, weight=index_q_norm, memory_config=dram, compute_kernel_config=config)
    rotated = apply_partial_rope_prefill(normalized, cos, sin, heads, ROPE_DIM)
    temporaries += [index_q, normalized]
    ttnn.copy(raw_key, raw_rows)
    window = ttnn.concat([history, raw_key], dim=2, memory_config=dram)
    pooled = ttnn.matmul(pool_select, window, memory_config=dram, compute_kernel_config=config)
    normalized_k = ttnn.rms_norm(pooled, epsilon=eps, weight=index_k_norm, memory_config=dram, compute_kernel_config=config)
    rotated_k = apply_partial_rope_prefill(normalized_k, block_cos, block_sin, 1, ROPE_DIM)
    temporaries += [raw_key, window, pooled, normalized_k]
    row_config = ttnn.create_sharded_memory_config(
        (fp.TILE, INDEX_HEAD_DIM),
        ttnn.CoreGrid(y=1, x=1),
        ttnn.ShardStrategy.HEIGHT,
        ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    one_row = ttnn.Shape((1, 1, 1, INDEX_HEAD_DIM))
    tile = ttnn.Shape((1, 1, rows, INDEX_HEAD_DIM))
    table = {} if page_table is None else {"page_table": page_table}
    for select, block_index in zip(row_selects, block_index_i32, strict=True):
        picked = ttnn.matmul(select, rotated_k, memory_config=dram, compute_kernel_config=config)
        row = ttnn.reshape(picked, one_row, tile)
        row_sharded = ttnn.to_memory_config(row, row_config)
        ttnn.experimental.paged_update_cache(compressed_cache, row_sharded, update_idxs_tensor=block_index, **table)
        temporaries += [picked, row_sharded]
    temporaries.append(rotated_k)
    for t in temporaries:
        if t.is_allocated():
            ttnn.deallocate(t)
    return rotated


__all__ = ["IT_NAME", "index_tail_rows", "index_tail_rows_composed"]
