# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gr_slab``: the gated-residual read's two elementwise stretches on a prefill slab (W26), as two programs.

``Qwen38TTNNGatedResidual.read_rows`` on a slab (2048 / 512 rows) ran, around its collectives and linears:

- ``norm``: ``rms_norm_post_all_gather`` -> four branch slices + concat (branch-major -> flat rows) -> multiply by
  ``norm_scale`` (gamma / 4, fp32);
- ``gate``: ``sigmoid(up)`` -> multiply by the normalized rows -> four branch slices + concat (flat -> branch-major)
  -> ``fast_reduce_nc`` over the branches.

Each program repeats gr_read's LLK sequence (``gr_read/kernels/norm_compute.cpp``, ``gate_compute.cpp`` phases 2-4:
the decode read's proof of bitwise equality with the same ops) on every tile of the slab, with the same compute
configuration, so the outputs are bitwise the chain's; the layout moves (slices, concats) become page addressing.

- ``norm`` unit: one row tile of one branch, a block of ``col_tiles`` columns (``col_blocks`` blocks per branch: more
  units than cores at 512 rows). The gamma tiles of a (branch, column block) stay resident for a core's run of units.
- ``gate`` unit: one output tile (row tile, column): the four branches' up and normalized tiles in, the block tile out.

Registry ``gr_slab`` (BITWISE, default on, TP1 / TP2): ``QWEN38_FUSED_OFF=gr_slab`` keeps the chain. TP4 keeps the
chain (not validated there).
"""

from __future__ import annotations

import struct

import ttnn

from models.demos.blackhole.qwen38_flash_next.config import DIMS, tp_size_from_env

from .. import program as fp
from ..registry import BITWISE, FusedKernel, register

NAME = "gr_slab"
TP_SIZE = tp_size_from_env()
BRANCHES = DIMS.residual_branches
HIDDEN = DIMS.hidden_size
LOCAL_HIDDEN = HIDDEN // TP_SIZE
FLAT_WIDTH = BRANCHES * LOCAL_HIDDEN
TILE = fp.TILE
HIDDEN_TILES = LOCAL_HIDDEN // TILE  # 40 at TP2, 80 at TP1
FLAT_TILES = BRANCHES * HIDDEN_TILES
STATS_TILES = TP_SIZE
EPS = 1e-6
BLOCK = 4  # residual tiles per push / per normalize block (gr_read's norm block)
BF16, FP32 = ttnn.bfloat16, ttnn.float32
TILE_BF16, TILE_FP32 = fp.TILE_BYTES[BF16], fp.TILE_BYTES[FP32]
KERNELS = {
    name: fp.kernel_source(NAME, f"{name}.cpp")
    for name in ("norm_reader", "norm_compute", "norm_writer", "gate_reader", "gate_compute", "gate_writer")
}


def _bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


AVG_SCALER_BITS = _bits(1.0 / HIDDEN)  # the RMS mean over the global hidden (gr_read's)


def _expect(tensor, shape, dtype, label):
    got = tuple(int(v) for v in tensor.shape)
    if got != tuple(shape) or tensor.dtype != dtype or tensor.layout != ttnn.TILE_LAYOUT:
        raise ValueError(
            f"gr_slab {label} must be TILE {dtype} {list(shape)}, got {tensor.dtype} {tensor.layout} {got}"
        )


def slab_rows(residual) -> int:
    rows = int(residual.shape[2])
    if rows % TILE or rows <= TILE:
        raise ValueError(f"gr_slab takes whole tile rows above one tile, got {rows}")
    return rows


def _col_blocks(units: int, cores: int) -> int:
    """Column blocks per branch: the fewest (of the divisors keeping whole BLOCK pushes) giving every core a unit."""

    options = [d for d in range(1, HIDDEN_TILES + 1) if HIDDEN_TILES % d == 0 and (HIDDEN_TILES // d) % BLOCK == 0]
    for d in options:
        if units * d >= cores:
            return d
    return options[-1]


def norm(residual, gathered_stats, gamma_rows, *, epsilon: float = EPS):
    """``rms_norm_post_all_gather(residual, stats) -> flat rows -> * gamma/4``: the flat normalized rows
    ``[1, 1, rows, 4 * H/TP]`` bf16 DRAM. ``gamma_rows`` is the module's ``norm_scale_rows`` ([1, 4, 32, H/TP] fp32)."""

    rows = slab_rows(residual)
    mesh = residual.device()
    out = fp.allocate((1, 1, rows, FLAT_WIDTH), BF16, ttnn.TILE_LAYOUT, mesh)
    tensors = (residual, gathered_stats, gamma_rows, out)
    key = ("gr_slab.norm", rows, _bits(epsilon), *(fp.tensor_key(t) for t in tensors))
    fp.launch(key, lambda *args: _norm_program(*args, rows=rows, epsilon=epsilon), tensors)
    out.update_tensor_topology(residual.tensor_topology())  # generic_op leaves the allocation's placement
    return out


def _norm_program(residual, gathered_stats, gamma_rows, out, *, rows, epsilon):
    row_tiles = rows // TILE
    _expect(residual, (1, BRANCHES, rows, LOCAL_HIDDEN), BF16, "residual")
    _expect(gathered_stats, (1, BRANCHES, rows, TILE * STATS_TILES), BF16, "gathered stats")
    _expect(gamma_rows, (1, BRANCHES, TILE, LOCAL_HIDDEN), FP32, "norm_scale rows")
    mesh = residual.device()
    grid = mesh.compute_with_storage_grid_size()
    col_blocks = _col_blocks(BRANCHES * row_tiles, grid.x * grid.y)
    col_tiles = HIDDEN_TILES // col_blocks
    work = fp.split_work(BRANCHES * col_blocks * row_tiles, mesh)
    cores = fp.core_rectangle(work, mesh)
    cbs = [
        fp.cb_descriptor(0, BF16, TILE_BF16, 2 * BLOCK, cores),
        fp.cb_descriptor(1, BF16, TILE_BF16, 2 * STATS_TILES, cores),
        fp.cb_descriptor(2, BF16, TILE_BF16, 1, cores),
        fp.cb_descriptor(3, BF16, TILE_BF16, 1, cores),
        fp.cb_descriptor(4, FP32, TILE_FP32, col_tiles, cores),
        fp.cb_descriptor(5, FP32, TILE_FP32, 1, cores),
        fp.cb_descriptor(6, FP32, TILE_FP32, 1, cores),
        fp.cb_descriptor(7, BF16, TILE_BF16, BLOCK, cores),
        fp.cb_descriptor(16, BF16, TILE_BF16, 2 * BLOCK, cores),
    ]
    named = {
        "hidden_tiles": HIDDEN_TILES,
        "stats_tiles": STATS_TILES,
        "row_tiles": row_tiles,
        "col_tiles": col_tiles,
        "col_blocks": col_blocks,
        "block": BLOCK,
    }
    reader = fp.reader_kernel(
        KERNELS["norm_reader"],
        cores,
        fp.accessor_args(gathered_stats) + fp.accessor_args(residual) + fp.accessor_args(gamma_rows),
        [
            (
                w.core,
                [
                    gathered_stats.buffer_address(),
                    residual.buffer_address(),
                    gamma_rows.buffer_address(),
                    w.start,
                    w.count,
                    AVG_SCALER_BITS,
                    _bits(epsilon),
                ],
            )
            for w in work
        ],
        named=dict(named, cb_res=0, cb_stats=1, cb_scaler=2, cb_eps=3, cb_gamma=4),
    )
    compute = fp.compute_kernel(
        KERNELS["norm_compute"],
        cores,
        [],
        [(w.core, [w.start, w.count]) for w in work],
        named=named,
        fp32_dest=True,
        unpack_to_dest_fp32=(4, 7),
    )
    writer = fp.writer_kernel(
        KERNELS["norm_writer"],
        cores,
        fp.accessor_args(out),
        [(w.core, [out.buffer_address(), w.start, w.count]) for w in work],
        named=dict(named, cb_out=16, flat_tiles=FLAT_TILES),
    )
    return fp.program_descriptor([reader, compute, writer], cbs=cbs)


def gate(up_flat, normalized):
    """``sigmoid(up) * normalized -> branch-major -> sum over the branches``: the block rows ``[1, 1, rows, H/TP]``
    bf16 DRAM from the flat up projection and normalized rows ``[1, 1, rows, 4 * H/TP]``."""

    rows = slab_rows(up_flat)
    mesh = up_flat.device()
    out = fp.allocate((1, 1, rows, LOCAL_HIDDEN), BF16, ttnn.TILE_LAYOUT, mesh)
    tensors = (up_flat, normalized, out)
    key = ("gr_slab.gate", rows, *(fp.tensor_key(t) for t in tensors))
    fp.launch(key, lambda *args: _gate_program(*args, rows=rows), tensors)
    out.update_tensor_topology(up_flat.tensor_topology())
    return out


def _gate_program(up_flat, normalized, out, *, rows):
    _expect(up_flat, (1, 1, rows, FLAT_WIDTH), BF16, "up projection")
    _expect(normalized, (1, 1, rows, FLAT_WIDTH), BF16, "normalized rows")
    mesh = up_flat.device()
    units = (rows // TILE) * HIDDEN_TILES
    work = fp.split_work(units, mesh)
    cores = fp.core_rectangle(work, mesh)
    cbs = [
        fp.cb_descriptor(10, BF16, TILE_BF16, 2 * BRANCHES, cores),
        fp.cb_descriptor(11, BF16, TILE_BF16, 1, cores),
        fp.cb_descriptor(12, BF16, TILE_BF16, 2 * BRANCHES, cores),
        fp.cb_descriptor(13, BF16, TILE_BF16, BRANCHES, cores),
        fp.cb_descriptor(14, BF16, TILE_BF16, BRANCHES, cores),
        fp.cb_descriptor(18, BF16, TILE_BF16, 2, cores),
    ]
    reader = fp.reader_kernel(
        KERNELS["gate_reader"],
        cores,
        fp.accessor_args(up_flat) + fp.accessor_args(normalized),
        [(w.core, [up_flat.buffer_address(), normalized.buffer_address(), w.start, w.count]) for w in work],
        named={
            "cb_up": 12,
            "cb_nws": 10,
            "cb_zero": 11,
            "hidden_tiles": HIDDEN_TILES,
            "flat_tiles": FLAT_TILES,
            "branches": BRANCHES,
        },
    )
    compute = fp.compute_kernel(
        KERNELS["gate_compute"],
        cores,
        [],
        [(w.core, [w.count]) for w in work],
        named={"branches": BRANCHES},
        fp32_dest=True,
        unpack_to_dest_fp32=(10, 12, 13),
    )
    writer = fp.writer_kernel(
        KERNELS["gate_writer"],
        cores,
        fp.accessor_args(out),
        [(w.core, [out.buffer_address(), w.start, w.count]) for w in work],
        named={"cb_out": 18},
    )
    return fp.program_descriptor([reader, compute, writer], cbs=cbs)


# The composed chains, as Qwen38TTNNGatedResidual.read_rows runs them on a slab (the tests' reference).


def norm_composed(residual, gathered_stats, norm_scale_flat, *, epsilon: float, compute_kernel_config):
    rows = slab_rows(residual)
    dram = ttnn.DRAM_MEMORY_CONFIG
    unit = ttnn.rms_norm_post_all_gather(
        residual,
        gathered_stats,
        epsilon=epsilon,
        memory_config=dram,
        compute_kernel_config=compute_kernel_config,
        dtype=ttnn.bfloat16,
    )
    branches = [
        ttnn.slice(unit, (0, b, 0, 0), (1, b + 1, rows, LOCAL_HIDDEN), memory_config=dram) for b in range(BRANCHES)
    ]
    ttnn.deallocate(unit)
    unit_flat = ttnn.concat(branches, dim=3, memory_config=dram)
    for tensor in branches:
        ttnn.deallocate(tensor)
    normalized = ttnn.multiply(unit_flat, norm_scale_flat, dtype=ttnn.bfloat16, memory_config=dram)
    ttnn.deallocate(unit_flat)
    return normalized


def gate_composed(up_flat, normalized, *, compute_kernel_config):
    rows = slab_rows(up_flat)
    dram = ttnn.DRAM_MEMORY_CONFIG
    gate_flat = ttnn.sigmoid(up_flat, memory_config=dram)
    gated_flat = ttnn.multiply(normalized, gate_flat, memory_config=dram)
    ttnn.deallocate(gate_flat)
    branches = [
        ttnn.slice(gated_flat, (0, 0, 0, b * LOCAL_HIDDEN), (1, 1, rows, (b + 1) * LOCAL_HIDDEN), memory_config=dram)
        for b in range(BRANCHES)
    ]
    ttnn.deallocate(gated_flat)
    gated = ttnn.concat(branches, dim=1, memory_config=dram)
    for tensor in branches:
        ttnn.deallocate(tensor)
    block = ttnn.experimental.fast_reduce_nc(
        gated, dims=[1], output=None, compute_kernel_config=compute_kernel_config, memory_config=dram
    )
    ttnn.deallocate(gated)
    return block


register(
    FusedKernel(
        name=NAME,
        replaces="the GR slab read's rms_norm_post_all_gather, branch slices + concats, gamma multiply, sigmoid, "
        "gate multiply and branch fast_reduce_nc (gr_slab.norm, gr_slab.gate)",
        tolerance=BITWISE,
        # the entry's callables are the norm pair; read_rows calls gr_slab.norm and gr_slab.gate when it is enabled
        fused=norm,
        composed=norm_composed,
        gate=None,
    )
)
