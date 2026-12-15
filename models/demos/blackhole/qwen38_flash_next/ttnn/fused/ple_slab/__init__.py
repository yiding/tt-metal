# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``ple_slab``: the PLE layer's prefill-slab injection (W33) on the branch-major slab rows, as two programs around
ttnn's norms, linears and collectives.

The chain (``Qwen38TTNNDecoderLayer._inject_ple_slab``) ran the 128-row chunk pass per 128-row block of a slab (16 per
2048 rows): permute to token-major ``[1, 128, 4, W]`` (each token's four branch rows padded to a 32-row tile, 8x the
data), the PLE body (norms, gate, dilated conv), permute back, add, full commit, then a concat of the blocks: ~925
programs and ~50 ms per 2048-row slab. Every one of those ops is row-wise (the norms and the gate reduce a row's own
columns; the elementwise ops apply per element; the conv taps per (branch, column)), so the slab runs here once,
branch-major ``[1, 4, rows, W]``, with the same per-element arithmetic:

- ttnn (one program each, whole slab): the embedding tilize and all_gather, the key / value linears (their fp32
  accumulation does not depend on the row count), the key's four branch column blocks stacked branch-major, the group
  norms (``rms_norm_pre_all_gather`` -> all_gather -> ``rms_norm_post_all_gather`` fp32 -> multiply by the branch's
  gamma row), the norms' all_gathers.
- ``gate`` (this package): fused/ple's gate_compute.cpp sequence (typecast, product, accurate fp32 row sum, scale,
  |.|, clamp, sqrt, sign, product, sigmoid, then value x column-broadcast coefficient) per branch-major tile row.
- ``conv``: fused/ple's conv_compute.cpp sequence (SFPU multiply, three SFPU macs, silu, + gated) and the layer's
  residual add per output tile, the dilated conv's shifted rows built in L1 from the normalized tile, the one above it
  or the branch-major history tile. A padded slab injects only its blocks holding real rows (the chain's pass-through
  of the blocks past them) and commits the history at its last real row.

Registry ``ple_slab`` (BITWISE, default on, TP1 / TP2): ``QWEN38_FUSED_OFF=ple_slab`` keeps the per-block chain.
"""

from __future__ import annotations

import torch

import ttnn

from models.demos.blackhole.qwen38_flash_next.config import DIMS, tp_size_from_env

from .. import program as fp
from ..registry import BITWISE, FusedKernel, register

NAME = "ple_slab"
TP_SIZE = tp_size_from_env()
BRANCHES = DIMS.residual_branches
HIDDEN = DIMS.hidden_size
LOCAL_HIDDEN = HIDDEN // TP_SIZE
GLOBAL_TILES = HIDDEN // fp.TILE
LOCAL_TILES = LOCAL_HIDDEN // fp.TILE
BLOCK_ROWS = 128  # the chain's per-block pass (LONG_CHUNK_ROWS)
CONV_STATE_LENGTH = 9
GATE_SCALE = HIDDEN**-0.5
BF16, FP32 = ttnn.bfloat16, ttnn.float32
TILE_BF16, TILE_FP32 = fp.TILE_BYTES[BF16], fp.TILE_BYTES[FP32]
KERNELS = {
    name: fp.kernel_source(NAME, f"{name}.cpp")
    for name in ("gate_reader", "gate_compute", "gate_writer", "conv_reader", "conv_compute", "conv_writer")
}
_SCALE = fp.MeshCache()


def _expect(tensor, shape, dtype, label):
    got = tuple(int(v) for v in tensor.shape)
    if got != tuple(shape) or tensor.dtype != dtype or tensor.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"ple_slab {label} must be TILE {dtype} {list(shape)}, got {tensor.dtype} {tensor.layout} {got}")


def slab_rows(tensor) -> int:
    rows = int(tensor.shape[2])
    if rows % BLOCK_ROWS or rows < BLOCK_ROWS:
        raise ValueError(f"ple_slab takes whole {BLOCK_ROWS}-row blocks, got {rows} rows")
    return rows


def _scale_tile(mesh):
    """The fp32 tile filled with 2560^-0.5 (binary_ng's scalar operand), replicated, once per mesh."""

    cached = _SCALE.get(mesh)
    if cached is None:
        value = ttnn.from_torch(
            torch.full((1, 1, fp.TILE, fp.TILE), GATE_SCALE, dtype=torch.float32),
            dtype=FP32,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        cached = _SCALE.put(mesh, value)
    return cached


def gate(key_global, query_global, value):
    """``_gate_rows`` after its all_gathers, branch-major: ``key_global`` / ``query_global`` bf16 ``[1, 4, rows, 2560]``
    (replicated), ``value`` bf16 ``[1, 1, rows, 2560 / TP]`` -> gated bf16 ``[1, 4, rows, 2560 / TP]``."""

    rows = slab_rows(key_global)
    row_tiles = rows // fp.TILE
    _expect(key_global, (1, BRANCHES, rows, HIDDEN), BF16, "key global norm")
    _expect(query_global, (1, BRANCHES, rows, HIDDEN), BF16, "query global norm")
    _expect(value, (1, 1, rows, LOCAL_HIDDEN), BF16, "value projection")
    mesh = key_global.device()
    scale = _scale_tile(mesh)
    out = fp.allocate((1, BRANCHES, rows, LOCAL_HIDDEN), BF16, ttnn.TILE_LAYOUT, mesh)
    work = fp.split_work(BRANCHES * row_tiles, mesh)
    cores = fp.core_rectangle(work, mesh)
    cbs = [
        fp.cb_descriptor(0, BF16, TILE_BF16, GLOBAL_TILES, cores),
        fp.cb_descriptor(1, BF16, TILE_BF16, GLOBAL_TILES, cores),
        fp.cb_descriptor(2, FP32, TILE_FP32, GLOBAL_TILES, cores),
        *(fp.cb_descriptor(i, FP32, TILE_FP32, 1, cores) for i in (3, 4, 5, 6, 7, 8)),
        fp.cb_descriptor(9, BF16, TILE_BF16, LOCAL_TILES, cores),
        fp.cb_descriptor(16, BF16, TILE_BF16, 4, cores),
    ]
    named = {"global_tiles": GLOBAL_TILES, "local_tiles": LOCAL_TILES, "row_tiles": row_tiles}
    reader = fp.reader_kernel(
        KERNELS["gate_reader"],
        cores,
        sum((fp.accessor_args(t) for t in (key_global, query_global, value, scale)), []),
        [(w.core, [t.buffer_address() for t in (key_global, query_global, value, scale)] + [w.start, w.count]) for w in work],
        named=named,
    )
    compute = fp.compute_kernel(
        KERNELS["gate_compute"],
        cores,
        [],
        [(w.core, [w.count]) for w in work],
        named=named,
        fp32_dest=True,
        unpack_to_dest_fp32=(2, 4, 5, 6, 7, 8),
    )
    writer = fp.writer_kernel(
        KERNELS["gate_writer"],
        cores,
        fp.accessor_args(out),
        [(w.core, [out.buffer_address(), w.start, w.count]) for w in work],
        named=named,
    )
    fp.run_program([key_global, query_global, value, scale, out], fp.program_descriptor([reader, compute, writer], cbs=cbs))
    out.update_tensor_topology(value.tensor_topology())
    return out


def inject_row_tiles(rows: int, real: int | None) -> int:
    """The tile rows the chain injects: every 128-row block holding a real row (all of them without padding)."""

    if real is None:
        return rows // fp.TILE
    blocks = -(-int(real) // BLOCK_ROWS)
    return blocks * BLOCK_ROWS // fp.TILE


def conv(normalized, history_bm, taps_rows, gated, residual, *, real: int | None = None):
    """The dilated conv, silu, ``+ gated`` and the layer's ``residual +`` on the branch-major slab: ``normalized``,
    ``gated``, ``residual`` bf16 ``[1, 4, rows, W]``, ``history_bm`` the nine history rows branch-major bf16
    ``[1, 4, 9, W]``, ``taps_rows`` the four taps as ``[1, 4, 32, W]`` (branch b's tap row on all 32 rows) -> the
    injected rows ``[1, 4, rows, W]``. ``real`` (a padded slab): the 128-row blocks past it pass the residual through."""

    rows = slab_rows(normalized)
    row_tiles = rows // fp.TILE
    shape = (1, BRANCHES, rows, LOCAL_HIDDEN)
    for label, t in (("normalized", normalized), ("gated", gated), ("residual", residual)):
        _expect(t, shape, BF16, label)
    _expect(history_bm, (1, BRANCHES, CONV_STATE_LENGTH, LOCAL_HIDDEN), BF16, "branch-major history")
    if len(taps_rows) != 4:
        raise ValueError("ple_slab conv takes four taps")
    for i, t in enumerate(taps_rows):
        _expect(t, (1, BRANCHES, fp.TILE, LOCAL_HIDDEN), BF16, f"tap {i} rows")
    inject_tiles = inject_row_tiles(rows, real)
    mesh = normalized.device()
    out = fp.allocate(shape, BF16, ttnn.TILE_LAYOUT, mesh)
    units = BRANCHES * LOCAL_TILES * row_tiles
    work = fp.split_work(units, mesh)
    cores = fp.core_rectangle(work, mesh)
    cbs = [fp.cb_descriptor(i, BF16, TILE_BF16, 2, cores) for i in (0, 1, 2, 3, 4, 5, 6, 7, 8, 19, 20, 21)]
    cbs += [fp.cb_descriptor(i, BF16, TILE_BF16, 1, cores) for i in (9, 10, 11, 16, 17)]
    named = {"local_tiles": LOCAL_TILES, "row_tiles": row_tiles}
    reads = [normalized, history_bm, *taps_rows, gated, residual]
    reader = fp.reader_kernel(
        KERNELS["conv_reader"],
        cores,
        sum((fp.accessor_args(t) for t in reads), []),
        [(w.core, [t.buffer_address() for t in reads] + [w.start, w.count, inject_tiles]) for w in work],
        named=named,
    )

    def injected_units(w):
        return sum(1 for u in range(w.start, w.start + w.count) if u % row_tiles < inject_tiles)

    compute = fp.compute_kernel(
        KERNELS["conv_compute"], cores, [], [(w.core, [injected_units(w)]) for w in work], fp32_dest=False
    )
    writer = fp.writer_kernel(
        KERNELS["conv_writer"],
        cores,
        fp.accessor_args(out) + fp.accessor_args(residual),
        [(w.core, [out.buffer_address(), residual.buffer_address(), w.start, w.count, inject_tiles]) for w in work],
        named=named,
    )
    fp.run_program(reads + [out], fp.program_descriptor([reader, compute, writer], cbs=cbs))
    out.update_tensor_topology(residual.tensor_topology())
    return out


# ---------------------------------------------------------------- the slab body


def _branch_major_constants(module):
    """Per PLE module, built once on the device from its weights (exact copies): the three norm gammas as
    ``[1, 4, 1, W]`` fp32 (branch b's gamma row, broadcast over the slab's rows) and the four conv taps as
    ``[1, 4, 32, W]`` bf16 (branch b's tap row on every row of its tile)."""

    cached = getattr(module, "_ple_slab_constants", None)
    if cached is not None:
        return cached
    dram = ttnn.DRAM_MEMORY_CONFIG
    weights = module.weights
    gammas = tuple(
        ttnn.permute(w, (0, 2, 1, 3), memory_config=dram) for w in (weights.norm_key, weights.norm_query, weights.norm_conv)
    )
    taps = []
    for tap in weights.conv_taps:
        column = ttnn.permute(tap, (0, 2, 1, 3), memory_config=dram)
        taps.append(ttnn.repeat(column, (1, 1, fp.TILE, 1), memory_config=dram))
        ttnn.deallocate(column)
    for t in (*gammas, *taps):
        t.update_tensor_topology(weights.norm_key.tensor_topology())
    module._ple_slab_constants = (gammas, tuple(taps))
    return module._ple_slab_constants


def _group_norm(module, x, gamma_bm):
    """``_distributed_group_norm_rows`` on branch-major rows: the same ops, the stats ``[1, 4, rows, 32]`` gathered on
    their last dim, the per-branch gamma as ``[1, 4, 1, W]``."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import ple as pm

    dram = ttnn.DRAM_MEMORY_CONFIG
    stats = ttnn.rms_norm_pre_all_gather(
        x, dtype=BF16, memory_config=dram, compute_kernel_config=module.compute_config
    )
    gathered = pm._tp.all_gather(stats, dim=3, memory_config=dram, consume=True)
    unit = ttnn.rms_norm_post_all_gather(
        x,
        gathered,
        epsilon=pm.RMS_NORM_EPS,
        memory_config=dram,
        compute_kernel_config=module.compute_config,
        dtype=FP32,
    )
    ttnn.deallocate(gathered)
    normalized = ttnn.multiply(unit, gamma_bm, dtype=BF16, memory_config=dram)
    ttnn.deallocate(unit)
    return normalized


def _commit_history(module, normalized, rows_state, end: int) -> None:
    """``history <- normalized rows [end - 9, end)`` token-major (the chain's last full / padded commit): 36 single-row
    copies (``state_rows.copy_rows``: branch b's row g of the branch-major slab is row ``b * rows + g`` of its padded
    row grid, history token t's branch b row ``t * 32 + b``) in one launch, the rows runtime arguments.  Exact moves,
    one program whatever ``end`` (a padded slab's ``real`` varies per prompt; the chain forbids program cache misses
    after its warm-up, so no slice may take ``end`` as a shape)."""

    from ..state_rows import RowJob, copy_rows

    rows = slab_rows(normalized)
    if not CONV_STATE_LENGTH <= end <= rows:
        raise ValueError(f"ple_slab history commit at row {end} of a {rows}-row slab")
    history = rows_state.history
    expected = (1, CONV_STATE_LENGTH, BRANCHES, LOCAL_HIDDEN)
    if tuple(history.shape) != expected or history.layout != ttnn.TILE_LAYOUT or history.dtype != BF16:
        raise ValueError(f"ple_slab history must be TILE bf16 {expected}, got {tuple(history.shape)} {history.dtype}")
    branch_rows = int(tuple(history.padded_shape)[2])
    copy_rows(
        [
            RowJob(normalized, history, b * rows + end - CONV_STATE_LENGTH + t, t * branch_rows + b)
            for t in range(CONV_STATE_LENGTH)
            for b in range(BRANCHES)
        ]
    )


def inject_slab(module, residual_rows, embedding_rows, rows_state, padding=None):
    """The PLE layer's slab injection on the fused slab body: ``residual_rows`` branch-major bf16 ``[1, 4, rows, W]``
    (consumed), ``embedding_rows`` the prepared ROW_MAJOR ``[1, 1, rows, W]`` n-gram rows, ``rows_state`` the 128-row
    PLE rows state whose history carries over (its normalized buffer is not used); ``padding`` a padded slab's
    (``padding.real`` real rows). Returns the injected rows; the history ends at the last real row."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import ple as pm

    dram = ttnn.DRAM_MEMORY_CONFIG
    rows = slab_rows(residual_rows)
    real = None if padding is None else int(padding.real)
    (gamma_key, gamma_query, gamma_conv), taps = _branch_major_constants(module)
    embedding_tile = ttnn.to_layout(embedding_rows, ttnn.TILE_LAYOUT, memory_config=dram)
    embedding_tile.update_tensor_topology(embedding_rows.tensor_topology())
    full_embedding = pm._tp.all_gather(embedding_tile, dim=3, memory_config=dram, consume=True)
    key_flat = ttnn.linear(
        full_embedding, module.weights.key, memory_config=dram, compute_kernel_config=module.compute_config
    )
    value = ttnn.linear(
        full_embedding, module.weights.value, memory_config=dram, compute_kernel_config=module.compute_config
    )
    ttnn.deallocate(full_embedding)
    blocks = [
        ttnn.slice(key_flat, (0, 0, 0, b * LOCAL_HIDDEN), (1, 1, rows, (b + 1) * LOCAL_HIDDEN), memory_config=dram)
        for b in range(BRANCHES)
    ]
    ttnn.deallocate(key_flat)
    key = ttnn.concat(blocks, dim=1, memory_config=dram)
    for t in blocks:
        ttnn.deallocate(t)
    key_norm = _group_norm(module, key, gamma_key)
    ttnn.deallocate(key)
    query_norm = _group_norm(module, residual_rows, gamma_query)
    key_global = pm._tp.all_gather(key_norm, dim=3, memory_config=dram)
    query_global = pm._tp.all_gather(query_norm, dim=3, memory_config=dram)
    ttnn.deallocate(key_norm)
    ttnn.deallocate(query_norm)
    gated = gate(key_global, query_global, value)
    ttnn.deallocate(key_global)
    ttnn.deallocate(query_global)
    ttnn.deallocate(value)
    gated.update_tensor_topology(residual_rows.tensor_topology())
    normalized = _group_norm(module, gated, gamma_conv)
    history_bm = ttnn.permute(rows_state.history, (0, 2, 1, 3), memory_config=dram)
    injected = conv(normalized, history_bm, taps, gated, residual_rows, real=real)
    ttnn.deallocate(history_bm)
    ttnn.deallocate(gated)
    _commit_history(module, normalized, rows_state, rows if real is None else real)
    ttnn.deallocate(normalized)
    ttnn.deallocate(residual_rows)
    return injected


def inject_slab_composed(module, residual_rows, embedding_rows, rows_state, padding=None):
    """The chain: the 128-row chunk pass (inject + full / padded commit) per 128-row block, the blocks concatenated
    (``Qwen38TTNNDecoderLayer._inject_ple_slab`` before W33)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import ple as pm

    dram = ttnn.DRAM_MEMORY_CONFIG
    rows = int(residual_rows.shape[2])
    blocks = []
    for start in range(0, rows, BLOCK_ROWS):
        residual_block = ttnn.slice(
            residual_rows, (0, 0, start, 0), (1, BRANCHES, start + BLOCK_ROWS, LOCAL_HIDDEN), memory_config=dram
        )
        if padding is not None and start >= padding.real:
            blocks.append(residual_block)
            continue
        rows_block = ttnn.slice(
            embedding_rows, (0, 0, start, 0), (1, 1, start + BLOCK_ROWS, LOCAL_HIDDEN), memory_config=dram
        )
        rows_block.update_tensor_topology(embedding_rows.tensor_topology())
        block_prepared = pm.Qwen38TTNNPLERowsPreparedInput(rows_block, (), ())
        blocks.append(module.inject_rows(residual_block, block_prepared, rows_state))
        if padding is not None and start + BLOCK_ROWS > padding.real:
            module.commit_rows_padded(rows_state, padding)
        else:
            module.commit_rows_full(rows_state)
        block_prepared.release()
    ttnn.deallocate(residual_rows)
    residual = ttnn.concat(blocks, dim=2, memory_config=dram)
    for t in blocks:
        if t.buffer_address() != residual.buffer_address():
            ttnn.deallocate(t)
    return residual


register(
    FusedKernel(
        name=NAME,
        replaces="the PLE layer's per-128-row-block slab injection (_inject_ple_slab: 16 x the 128-row chunk pass, "
        "its permutes, adds, commits and the blocks' concat) by one branch-major slab pass (ple_slab.gate, ple_slab.conv)",
        tolerance=BITWISE,
        fused=inject_slab,
        composed=inject_slab_composed,
        gate=None,
    )
)
