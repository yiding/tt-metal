# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``qsa_score_topk``: the TP2 prefill slab's QSA index score block in one program (T5, design item P10a).

Per QSA layer and 512-row score block the W39 form ran 32 ``indexer_score_dsa`` calls (one per query tile and head
pair, each reading the whole compressed index cache), 32 query slices and ``qsa_slab.score_merge_slab`` (pair add +
causal block mask): at 237k positions 10.97 ms per 2048 rows per layer, 129 programs per pass
([[2026-11-25 - q38fn prefill profile 5]]). ``score_block`` computes the same masked scores ``[1, 1, 512, width]`` bf16
ROW_MAJOR in one program: each core holds a group of query tiles (all four index heads) resident and streams a band of
the index cache once, so the cache is read once per query group instead of once per query tile and pair.

Bitwise by construction: every score tile is the indexer's default-config tile sequence (``matmul_relu_pass`` +
``mul_accum_chunk``: q k^T over the four dim tiles, packer ReLU, the gate's bcast-col MAC, 16-bit dest, HiFi4) for pair
A (heads 0-1) and pair B (heads 2-3), then score_merge's ``add_binary_tile<NearestEven>`` pair add and mask add. The
top-k (``topk_large_indices``, core op) is unchanged and reads the same bits, so the selected blocks are identical.
Columns past the block's bound (``ceil(bound / 32)`` tiles, the indexer's kv_len) are not written, as before.

Registry ``qsa_score_block`` (BITWISE, TP2): ``QWEN38_FUSED_OFF=qsa_score_block`` keeps the W39 form.
"""

from __future__ import annotations

import ttnn

from .. import program as fp
from ..qsa_slab import _mask_bits
from ..registry import BITWISE, FusedKernel, register

NAME = "qsa_score_topk"
SCORE_NAME = "qsa_score_block"
READER = fp.kernel_source(NAME, "score_reader.cpp")
COMPUTE = fp.kernel_source(NAME, "score_compute.cpp")
WRITER = fp.kernel_source(NAME, "score_writer.cpp")
BLOCK_ROWS = 512
BLOCK_TILES = BLOCK_ROWS // fp.TILE
HEADS = 4
DIMS = 4
TILE_BYTES = 2048
KB = 8  # k tiles per batch
GROUPS = (2, 4, 8, 16)  # query tiles per core = BLOCK_TILES / groups (q resident: 256 KB at 2 groups)
# the CB indices of kernels/qsa_score_cbs.h
CB_Q, CB_K, CB_W, CB_QK, CB_AB, CB_SUM, CB_MERGED, CB_MCONST, CB_MPART, CB_META_C, CB_META_W, CB_SCRATCH = range(12)
CB_OUT = 16
_DEBUG_DEFINES = []  # tests only: [("SCORE_DEBUG_PAIR", "0" | "1")] writes pair A / B alone (no merge)


def choose_groups(width_tiles: int, cores: int) -> int:
    """The query-group count with the fewest DRAM bytes read: every core reads its group's query tiles (32 KB each,
    all four heads), every group reads the whole band of the index cache (8 KB per k tile)."""

    best = None
    for groups in GROUPS:
        per_group = cores // groups
        if per_group < 1:
            continue
        reads = groups * per_group * (BLOCK_TILES // groups) * 32 + groups * width_tiles * 8
        if best is None or reads < best[0]:
            best = (reads, groups)
    return best[1]


def score_admits(width: int) -> bool:
    return width >= fp.TILE and width % fp.TILE == 0


def _expect(query, cache, gate, position, width: int, page_table, page_size: int) -> None:
    q_shape = tuple(query.shape)
    if len(q_shape) != 4 or q_shape[:2] != (1, HEADS) or q_shape[3] != DIMS * fp.TILE or q_shape[2] % BLOCK_ROWS:
        raise ValueError(f"qsa_score_block query must be [1, {HEADS}, 512 n, 128], got {q_shape}")
    for name, tensor in (("query", query), ("cache", cache), ("gate", gate)):
        if tensor.dtype != ttnn.bfloat16 or tensor.layout != ttnn.TILE_LAYOUT:
            raise ValueError(f"qsa_score_block {name} must be bf16 TILE, got {tensor.dtype} {tensor.layout}")
    c_shape = tuple(cache.shape)
    if len(c_shape) != 4 or c_shape[3] != DIMS * fp.TILE:
        raise ValueError(f"qsa_score_block cache must be [.., .., rows, 128], got {c_shape}")
    if page_table is None and (c_shape[:2] != (1, 1) or c_shape[2] < width):
        raise ValueError(f"qsa_score_block flat cache must be [1, 1, >= {width}, 128], got {c_shape}")
    if tuple(gate.shape) != (1, 1, fp.TILE, 2):
        raise ValueError(f"qsa_score_block gate must be [1, 1, 32, 2], got {tuple(gate.shape)}")
    if tuple(position.shape) != (1, 1, 1, 1) or position.dtype != ttnn.uint32:
        raise ValueError("qsa_score_block position must be uint32 [1, 1, 1, 1]")
    if not score_admits(width):
        raise ValueError(f"qsa_score_block width must be whole tiles, got {width}")


def score_block(query, cache, gate, position, start: int, width: int, value: float, bound=None, *, page_table=None,
                page_size: int = 0):
    """The masked scores ``[1, 1, 512, width]`` bf16 ROW_MAJOR of the slab score block at slab row ``start``:
    ``query`` the all-gathered rotated index query ``[1, 4, rows, 128]`` (bf16 TILE, device 0's heads first), ``cache``
    the compressed index cache (flat ``[1, 1, >= width, 128]``, or the index pool with ``page_table`` / ``page_size``),
    ``gate`` the indexer's ``[1, 1, 32, 2]`` head weights, ``position`` the slab position P (uint32 ``[1, 1, 1, 1]``),
    ``bound`` the block's top-k search bound (uint32 ``[1, 1, 1, 1]``; columns past ``ceil(bound / 32)`` tiles are not
    written) or None (every column). Block b of row j hidden (``value``) when ``b >= (P + start + j + 1) >> 2``."""

    mesh = position.device()
    out = fp.allocate((1, 1, BLOCK_ROWS, width), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh)
    zero, hidden = _mask_bits(value)
    tensors = [query, cache, gate, position, bound if bound is not None else position, out]
    if page_table is not None:
        tensors.append(page_table)
    key = (
        "qsa_score_topk.score_block",
        width,
        hidden,
        bound is not None,
        page_size if page_table is not None else None,
        *(fp.tensor_key(t) for t in tensors),
    )

    def build(*args):
        q, c, g, p, b, o = args[:6]
        pt = args[6] if page_table is not None else None
        return _score_program(q, c, g, p, b, o, pt, *args[len(tensors):], width=width, zero=zero, hidden=hidden,
                              has_bound=bound is not None, page_size=page_size)

    io = [query, cache, gate, position] + ([bound] if bound is not None else []) + (
        [page_table] if page_table is not None else []
    ) + [out]
    fp.launch(key, build, tensors, (int(start) // fp.TILE,), io=io)
    return out


def _score_program(query, cache, gate, position, bound, out, page_table, block_q0, *, width, zero, hidden, has_bound,
                   page_size):
    _expect(query, cache, gate, position, width, page_table, page_size)
    width_tiles = width // fp.TILE
    grid = position.device().compute_with_storage_grid_size()
    gx, gy = grid.x, grid.y
    cores_total = gx * gy
    groups = choose_groups(width_tiles, cores_total)
    group_tiles = BLOCK_TILES // groups
    per_group = cores_total // groups
    work = [fp.CoreWork(ttnn.CoreCoord(i // gy, i % gy), i // per_group, i % per_group) for i in range(groups * per_group)]
    cores = fp.core_rectangle(work, position.device())
    query_row_tiles = int(query.shape[2]) // fp.TILE
    named = {
        "group_tiles": group_tiles,
        "kb": KB,
        "query_row_tiles": query_row_tiles,
        "width_tiles": width_tiles,
        "has_bound": int(has_bound),
    }
    defines = []
    compile_args = [a for t in (query, cache, gate, position, bound) for a in fp.accessor_args(t)]
    scratch_bytes = 256
    paged_args = []
    if page_table is not None:
        from ..qsa_pages import page_shift, page_table_entries

        entries = page_table_entries(page_table)
        block_rows = page_size // 4  # the index pool's rows per page (one compressed row per 4 tokens)
        if block_rows % fp.TILE or tuple(cache.shape)[2] != block_rows:
            raise ValueError(f"qsa_score_block index pool pages must be {block_rows} rows, got {tuple(cache.shape)}")
        named["tpb_log2"] = page_shift(page_size) - 2 - 5
        named["pt_entries"] = entries
        compile_args += fp.accessor_args(page_table)
        defines.append(("PAGED", "1"))
        scratch_bytes += entries * 4 + 64
        paged_args = [page_table.buffer_address()]
    reader = fp.reader_kernel(
        READER,
        cores,
        compile_args,
        [
            (
                w.core,
                [
                    query.buffer_address(),
                    cache.buffer_address(),
                    gate.buffer_address(),
                    position.buffer_address(),
                    bound.buffer_address(),
                    block_q0,
                    w.start,
                    w.count,
                    per_group,
                    zero,
                    hidden,
                    *paged_args,
                ],
            )
            for w in work
        ],
        defines=defines,
        named=named,
    )
    compute = fp.compute_kernel(
        COMPUTE,
        cores,
        [],
        [],
        defines=_DEBUG_DEFINES,
        named={"group_tiles": group_tiles, "kb": KB},
        fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest=False,
    )
    writer = fp.writer_kernel(
        WRITER,
        cores,
        fp.accessor_args(out),
        [(w.core, [out.buffer_address()]) for w in work],
        named={"group_tiles": group_tiles, "kb": KB},
    )
    bf16 = ttnn.bfloat16
    cbs = [
        fp.cb_descriptor(CB_Q, bf16, TILE_BYTES, group_tiles * HEADS * DIMS, cores),
        fp.cb_descriptor(CB_K, bf16, TILE_BYTES, 2 * KB * DIMS, cores),
        fp.cb_descriptor(CB_W, bf16, TILE_BYTES, 2, cores),
        fp.cb_descriptor(CB_QK, bf16, TILE_BYTES, 4 * KB, cores),
        fp.cb_descriptor(CB_AB, bf16, TILE_BYTES, 2 * KB, cores),
        fp.cb_descriptor(CB_SUM, bf16, TILE_BYTES, 2, cores),
        fp.cb_descriptor(CB_MERGED, bf16, TILE_BYTES, KB, cores),
        fp.cb_descriptor(CB_MCONST, bf16, TILE_BYTES, 2, cores),
        fp.cb_descriptor(CB_MPART, bf16, TILE_BYTES, 4, cores),
        fp.cb_descriptor(CB_META_C, ttnn.uint32, 64, 1, cores),
        fp.cb_descriptor(CB_META_W, ttnn.uint32, 64, 1, cores),
        fp.cb_descriptor(CB_SCRATCH, ttnn.uint32, scratch_bytes, 1, cores),
        fp.cb_descriptor(CB_OUT, bf16, TILE_BYTES, 2 * KB, cores),
    ]
    return fp.program_descriptor([reader, compute, writer], cbs=cbs)


def score_block_composed(query, cache, gate, position, start: int, width: int, value: float, bound=None, *,
                         page_table=None, page_size: int = 0):
    """The W39 form ``score_block`` stands for: per query tile both head pairs scored by ``indexer_score_dsa`` (HiFi4,
    16-bit dest), then ``qsa_slab.score_merge_slab``."""

    from .. import qsa_slab

    config = ttnn.init_device_compute_kernel_config(
        position.device().arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        packer_l1_acc=False,
    )
    kwargs = {"kv_len_tensor": bound} if bound is not None else {}
    if page_table is not None:
        kwargs.update(
            page_table=page_table,
            paged_block_rows=page_size // 4,
            paged_user_rows=width + fp.TILE,
            paged_wide=False,
            cache_batch_idx=0,
        )
    dram = ttnn.DRAM_MEMORY_CONFIG
    partials = ([], [])
    for tile_start in range(start, start + BLOCK_ROWS, fp.TILE):
        for pair in range(2):
            query_tile = ttnn.slice(
                query, (0, 2 * pair, tile_start, 0), (1, 2 * pair + 2, tile_start + fp.TILE, DIMS * fp.TILE),
                memory_config=dram,
            )
            partials[pair].append(
                ttnn.experimental.indexer_score_dsa(
                    query_tile, cache, gate, chunk_start_idx=width, compute_kernel_config=config,
                    seq_shard_axes=[0], **kwargs,
                )
            )
            ttnn.deallocate(query_tile)
    out = qsa_slab.score_merge_slab(partials[0], partials[1], position, start, width, value)
    for t in (*partials[0], *partials[1]):
        ttnn.deallocate(t)
    return out


register(
    FusedKernel(
        name=SCORE_NAME,
        replaces="the TP2 slab score block's per-tile indexer_score_dsa calls (both head pairs), their query slices and "
        "qsa_slab.score_merge_slab (pair add + causal block mask): one program per 512-row score block",
        tolerance=BITWISE,
        fused=score_block,
        composed=score_block_composed,
        gate=None,
    )
)
