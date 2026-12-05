# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gr_rows``: the gated residual over a prefill row group as three programs around the chain's collectives (T3).

``Qwen38TTNNGatedResidual.read_rows`` / ``write_rows`` on a row group (T1's schedule) ran ~13 programs per GR:
gr_write, rms_norm_pre_all_gather, gr_slab.norm, the down linear on a per-call weight copy, fast_reduce_nc, typecast,
slice, silu, the up linear on its weight copy, gr_slab.gate and the injection multiply. Here:

- ``write_stats`` (P1): the write-back (gr_write's arithmetic) and the RMS statistics of the new residual (the
  rms_norm_pre_all_gather statistics) in one pass over the residual;
- ``norm_down`` (P2): the norm (gr_slab.norm's arithmetic) as the prologue of the down + injection matmul (fp32 out);
- ``lowrank_gate`` (P3): the device sum of the gathered partials, the bf16 cast and SiLU (gr_read's low-rank stage),
  the up matmul and the gate / branch sum (gr_slab.gate's arithmetic), and the injection coefficients.

Bitwise the row-group chain by construction: every tile goes through the chain's LLK sequence; the matmuls accumulate
each output tile over the same K tiles in ascending order in the 32-bit dest at HiFi4 (the 2D-multicast matmul's fp32
partials are reloaded exactly between K blocks, so its K blocking does not change a value).

Registry ``gr_rows`` (BITWISE, default on, TP2 only): ``QWEN38_FUSED_OFF=gr_rows`` keeps the chain.
"""

from __future__ import annotations

import ttnn

from models.demos.blackhole.qwen38_flash_next.config import DIMS, tp_size_from_env

from .. import program as fp
from ..registry import BITWISE, FusedKernel, register

NAME = "gr_rows"
TP_SIZE = tp_size_from_env()
BRANCHES = DIMS.residual_branches
HIDDEN = DIMS.hidden_size
LOCAL_HIDDEN = HIDDEN // TP_SIZE
FLAT_WIDTH = BRANCHES * LOCAL_HIDDEN
TILE = fp.TILE
HIDDEN_TILES = LOCAL_HIDDEN // TILE  # 40 at TP2
FLAT_TILES = BRANCHES * HIDDEN_TILES
BF16, FP32 = ttnn.bfloat16, ttnn.float32
TILE_BF16, TILE_FP32 = fp.TILE_BYTES[BF16], fp.TILE_BYTES[FP32]
KERNELS = {
    name: fp.kernel_source(NAME, f"{name}.cpp")
    for name in ("ws_reader", "ws_compute", "ws_writer", "nd_reader", "nd_compute", "nd_writer", "lg_reader", "lg_compute", "lg_writer")
}
WS_BATCH = 8  # residual tiles per reader push
STATS_TILES = TP_SIZE  # gathered statistics tiles per (row tile, branch)
RANK = DIMS.residual_rank
PARTIAL_WIDTH = RANK + 2 * TILE  # down + injection columns: rank, the injection tile, a zero tile (384 at the first
# model, gr.PARTIAL_WIDTH)
PARTIAL_TILES = PARTIAL_WIDTH // TILE
EPS = 1e-6
MB_MAX = 6  # most row tiles per sub-block (the weight block's reuse; L1)
ND_K_BLOCK = 8  # K tiles per norm_down block (inside one branch)
ND_NBLOCK = 4  # tiles per normalize block (gr_slab.norm's)
# matmul N subblock (four fp32 dest tiles; two where four do not divide the partial row: every output tile sums its
# own K sequence, so the subblock width does not change any value)
ND_SUB_W = 4 if PARTIAL_TILES % 4 == 0 else 2
LG_GROUP = 4  # output columns per lowrank_gate column group (the up matmul's N subblock)
INJECT_TILE = RANK // TILE
SEM_FREE, SEM_LANDED = 0, 1  # the column's weight-sharing counters (kernels/column.h)


def _column_plan(mesh, row_tiles: int, reserve: int = 0):
    """norm_down / lowrank_gate's split: every core of the grid but ``reserve`` at the foot of the last column (the
    transport cores of a gather riding in the program, T7), the row tiles in contiguous runs (column-major core order,
    counts differing by at most one), each core in ``sub_blocks`` sub-blocks of at most ``mb`` row tiles (empty ones
    too: a grid column streams one weight sequence, kernels/column.h). Returns (cores, mb, sub_blocks, column cores,
    [(core, first row tile, row tiles, column runtime args)]); with ``reserve`` the cores and column cores are
    {height: CoreRangeSet} of the columns of each height, and the reserved cores follow as a sixth element."""
    import math

    grid = mesh.compute_with_storage_grid_size()
    columns, height = int(grid.x), int(grid.y)
    heights = [height] * columns
    heights[-1] -= reserve
    if not 0 <= reserve < height:
        raise ValueError(f"gr_rows: cannot reserve {reserve} cores of a {height}-core column")
    cores = sum(heights)
    most = math.ceil(row_tiles / cores)
    sub_blocks = math.ceil(most / MB_MAX)
    mb = math.ceil(most / sub_blocks)
    base, extra = divmod(row_tiles, cores)
    plan, start, i = [], 0, 0
    for x in range(columns):
        h = heights[x]
        coords = [mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y)) for y in range(h)]
        ys = [int(c.y) for c in coords]
        if len({int(c.x) for c in coords}) != 1 or ys != list(range(ys[0], ys[0] + h)):
            raise ValueError(f"gr_rows: grid column {x} is not one NoC column of consecutive rows: {coords}")
        for y in range(h):
            count = base + (1 if i < extra else 0)
            plan.append((ttnn.CoreCoord(x, y), start, count, [y, int(coords[0].x), *ys]))
            start += count
            i += 1
    if not reserve:
        rect = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(columns - 1, height - 1))])
        return rect, mb, sub_blocks, height, plan
    by_height = {height: [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(columns - 2, height - 1))]}
    by_height.setdefault(heights[-1], []).append(
        ttnn.CoreRange(ttnn.CoreCoord(columns - 1, 0), ttnn.CoreCoord(columns - 1, heights[-1] - 1))
    )
    groups = {h: ttnn.CoreRangeSet(r) for h, r in by_height.items()}
    workers = ttnn.CoreRangeSet([r for rs in by_height.values() for r in rs])
    reserved = [ttnn.CoreCoord(columns - 1, heights[-1] + k) for k in range(reserve)]
    return workers, mb, sub_blocks, groups, plan, reserved


def _bits(value: float) -> int:
    import struct

    return struct.unpack("<I", struct.pack("<f", value))[0]


AVG_SCALER_BITS = _bits(1.0 / HIDDEN)


def _expect(tensor, shape, dtype, label):
    got = tuple(int(v) for v in tensor.shape)
    if got != tuple(shape) or tensor.dtype != dtype or tensor.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"gr_rows {label} must be TILE {dtype} {list(shape)}, got {tensor.dtype} {tensor.layout} {got}")


def row_tiles_of(residual) -> int:
    rows = int(residual.shape[2])
    if rows % TILE or rows < TILE:
        raise ValueError(f"gr_rows takes whole tile rows, got {rows}")
    return rows // TILE


def write_stats(block_rows, residual, injection):
    """``gr_write(block_rows, residual, injection)`` and ``rms_norm_pre_all_gather`` of the result: the new residual
    ``[1, 4, rows, H/TP]`` bf16 and its statistics ``[1, 4, rows, 32]`` bf16 (DRAM interleaved, TILE)."""

    row_tiles = row_tiles_of(residual)
    rows = row_tiles * TILE
    mesh = residual.device()
    out = fp.allocate((1, BRANCHES, rows, LOCAL_HIDDEN), BF16, ttnn.TILE_LAYOUT, mesh)
    stats = fp.allocate((1, BRANCHES, rows, TILE), BF16, ttnn.TILE_LAYOUT, mesh)
    tensors = (block_rows, residual, injection, out, stats)
    key = ("gr_rows.write_stats", row_tiles, *(fp.tensor_key(t) for t in tensors))
    fp.launch(key, lambda *args: _write_stats_program(*args, row_tiles=row_tiles), tensors)
    out.update_tensor_topology(residual.tensor_topology())
    stats.update_tensor_topology(residual.tensor_topology())
    return out, stats


def _write_stats_program(block_rows, residual, injection, out, stats, *, row_tiles):
    rows = row_tiles * TILE
    _expect(residual, (1, BRANCHES, rows, LOCAL_HIDDEN), BF16, "residual")
    _expect(block_rows, (1, 1, rows, LOCAL_HIDDEN), BF16, "block rows")
    _expect(injection, (1, 1, rows, BRANCHES), BF16, "injection")
    mesh = residual.device()
    work = fp.split_work(row_tiles, mesh)
    cores = fp.core_rectangle(work, mesh)
    cb = dict(cb_block=0, cb_res=1, cb_coef=2, cb_inj=3, cb_scaler=4, cb_upd=5, cb_new=6, cb_x2=7, cb_out=16, cb_stats=17)
    cbs = [
        fp.cb_descriptor(cb["cb_block"], BF16, TILE_BF16, HIDDEN_TILES, cores),
        fp.cb_descriptor(cb["cb_res"], BF16, TILE_BF16, 2 * WS_BATCH, cores),
        fp.cb_descriptor(cb["cb_coef"], BF16, TILE_BF16, 2, cores),
        fp.cb_descriptor(cb["cb_inj"], BF16, TILE_BF16, 1, cores),
        fp.cb_descriptor(cb["cb_scaler"], FP32, TILE_FP32, 1, cores),
        fp.cb_descriptor(cb["cb_upd"], BF16, TILE_BF16, 2, cores),
        fp.cb_descriptor(cb["cb_new"], BF16, TILE_BF16, 2, cores),
        fp.cb_descriptor(cb["cb_x2"], FP32, TILE_FP32, HIDDEN_TILES, cores),
        fp.cb_descriptor(cb["cb_out"], BF16, TILE_BF16, 2 * WS_BATCH, cores),
        fp.cb_descriptor(cb["cb_stats"], BF16, TILE_BF16, 2, cores),
    ]
    named = dict(cb, hidden_tiles=HIDDEN_TILES, branches=BRANCHES, row_tiles=row_tiles, batch=WS_BATCH)
    reader = fp.reader_kernel(
        KERNELS["ws_reader"],
        cores,
        fp.accessor_args(block_rows) + fp.accessor_args(residual) + fp.accessor_args(injection),
        [
            (w.core, [block_rows.buffer_address(), residual.buffer_address(), injection.buffer_address(), w.start, w.count])
            for w in work
        ],
        named=named,
    )
    compute = fp.compute_kernel(
        KERNELS["ws_compute"], cores, [], [(w.core, [w.count]) for w in work], named=named, fp32_dest=True
    )
    writer = fp.writer_kernel(
        KERNELS["ws_writer"],
        cores,
        fp.accessor_args(out) + fp.accessor_args(stats),
        [(w.core, [out.buffer_address(), stats.buffer_address(), w.start, w.count]) for w in work],
        named=named,
    )
    return fp.program_descriptor([reader, compute, writer], cbs=cbs)


def write_stats_composed(block_rows, residual, injection, *, compute_kernel_config):
    """The chain: ``gr_write`` (bitwise ``write_rows``) then ``rms_norm_pre_all_gather`` as ``read_rows`` calls it."""

    from ..gr_write import gr_write

    out = gr_write(block_rows, residual, injection)
    stats = ttnn.rms_norm_pre_all_gather(
        out, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=compute_kernel_config
    )
    return out, stats


def norm_down(residual, gathered_stats, gamma_rows, down_weight, *, epsilon: float = EPS):
    """``gr_slab.norm`` then the down + injection linear (fp32 out) of the row group: the flat normalized rows
    ``[1, 1, rows, 4 * H/TP]`` bf16 (for the gate) and this device's partial ``[1, 1, rows, 384]`` fp32 (DRAM).

    ``gamma_rows`` is the module's ``norm_scale_rows`` ([1, 4, 32, H/TP] fp32), ``down_weight`` its ``down_inject``
    ([4 * H/TP, 384] bf16, any DRAM layout a TensorAccessor reads)."""

    row_tiles = row_tiles_of(residual)
    rows = row_tiles * TILE
    mesh = residual.device()
    normalized = fp.allocate((1, 1, rows, FLAT_WIDTH), BF16, ttnn.TILE_LAYOUT, mesh)
    partial = fp.allocate((1, 1, rows, PARTIAL_WIDTH), FP32, ttnn.TILE_LAYOUT, mesh)
    tensors = (residual, gathered_stats, gamma_rows, down_weight, normalized, partial)
    key = ("gr_rows.norm_down", row_tiles, _bits(epsilon), *(fp.tensor_key(t) for t in tensors))
    fp.launch(key, lambda *args: _norm_down_program(*args, row_tiles=row_tiles, epsilon=epsilon), tensors)
    normalized.update_tensor_topology(residual.tensor_topology())
    partial.update_tensor_topology(residual.tensor_topology())
    return normalized, partial


def _norm_down_program(residual, gathered_stats, gamma_rows, down_weight, normalized, partial, *, row_tiles, epsilon):
    rows = row_tiles * TILE
    _expect(residual, (1, BRANCHES, rows, LOCAL_HIDDEN), BF16, "residual")
    _expect(gathered_stats, (1, BRANCHES, rows, TILE * STATS_TILES), BF16, "gathered stats")
    _expect(gamma_rows, (1, BRANCHES, TILE, LOCAL_HIDDEN), FP32, "norm_scale rows")
    _expect(down_weight, (1, 1, FLAT_WIDTH, PARTIAL_WIDTH), BF16, "down_inject")
    mesh = residual.device()
    cores, mb, sub_blocks, column_cores, plan = _column_plan(mesh, row_tiles)
    kb, nt = ND_K_BLOCK, PARTIAL_TILES
    cb = dict(
        cb_res=0, cb_stats=1, cb_scaler=2, cb_eps=3, cb_gamma=4, cb_var=5, cb_recip=6, cb_unit=7, cb_in0=8, cb_w=9,
        cb_acc=10, cb_nrm=16, cb_out=17,
    )
    cbs = [
        fp.cb_descriptor(cb["cb_res"], BF16, TILE_BF16, 2 * mb * kb, cores),
        fp.cb_descriptor(cb["cb_stats"], BF16, TILE_BF16, 2 * STATS_TILES, cores),
        fp.cb_descriptor(cb["cb_scaler"], BF16, TILE_BF16, 1, cores),
        fp.cb_descriptor(cb["cb_eps"], BF16, TILE_BF16, 1, cores),
        fp.cb_descriptor(cb["cb_gamma"], FP32, TILE_FP32, 2 * kb, cores),
        fp.cb_descriptor(cb["cb_var"], FP32, TILE_FP32, 1, cores),
        fp.cb_descriptor(cb["cb_recip"], FP32, TILE_FP32, mb * BRANCHES, cores),
        fp.cb_descriptor(cb["cb_unit"], BF16, TILE_BF16, ND_NBLOCK, cores),
        fp.cb_descriptor(cb["cb_in0"], BF16, TILE_BF16, mb * kb, cores),
        fp.cb_descriptor(cb["cb_w"], BF16, TILE_BF16, (3 if mb <= 3 else 2) * kb * nt, cores),  # rounds ahead
        fp.cb_descriptor(cb["cb_acc"], FP32, TILE_FP32, mb * nt, cores),
        fp.cb_descriptor(cb["cb_nrm"], BF16, TILE_BF16, 2 * kb, cores),
        fp.cb_descriptor(cb["cb_out"], FP32, TILE_FP32, 2 * nt, cores),
    ]
    named = dict(
        cb,
        hidden_tiles=HIDDEN_TILES,
        stats_tiles=STATS_TILES,
        row_tiles=row_tiles,
        k_block=kb,
        n_tiles=nt,
        branches=BRANCHES,
        mb=mb,
        nblock=ND_NBLOCK,
        sub_w=ND_SUB_W,
        sub_blocks=sub_blocks,
        column_cores=column_cores,
        sem_free=SEM_FREE,
        sem_landed=SEM_LANDED,
    )
    reader = fp.reader_kernel(
        KERNELS["nd_reader"],
        cores,
        fp.accessor_args(gathered_stats)
        + fp.accessor_args(residual)
        + fp.accessor_args(gamma_rows)
        + fp.accessor_args(down_weight),
        [
            (
                core,
                [
                    gathered_stats.buffer_address(),
                    residual.buffer_address(),
                    gamma_rows.buffer_address(),
                    down_weight.buffer_address(),
                    start,
                    count,
                    AVG_SCALER_BITS,
                    _bits(epsilon),
                    *column,
                ],
            )
            for core, start, count, column in plan
        ],
        named=named,
    )
    compute = fp.compute_kernel(
        KERNELS["nd_compute"],
        cores,
        [],
        [(core, [count]) for core, _start, count, _column in plan],
        named=named,
        fp32_dest=True,
        unpack_to_dest_fp32=(cb["cb_gamma"], cb["cb_unit"], cb["cb_acc"]),
    )
    writer = fp.writer_kernel(
        KERNELS["nd_writer"],
        cores,
        fp.accessor_args(normalized) + fp.accessor_args(partial),
        [
            (core, [normalized.buffer_address(), partial.buffer_address(), start, count])
            for core, start, count, _column in plan
        ],
        named=named,
    )
    sems = [fp.semaphore_descriptor(i, cores, 0) for i in (SEM_FREE, SEM_LANDED)]
    return fp.program_descriptor([reader, compute, writer], cbs=cbs, semaphores=sems)


def norm_down_composed(
    residual, gathered_stats, gamma_rows, down_weight, prefill_dense, *, epsilon: float = EPS, compute_kernel_config
):
    """The chain (``read_rows`` on a row group): ``gr_slab.norm`` then ``prefill_dense.linear`` (fp32 out)."""

    from .. import gr_slab

    rows = int(residual.shape[2])
    normalized = gr_slab.norm(residual, gathered_stats, gamma_rows, epsilon=epsilon)
    partial = prefill_dense.linear(
        normalized, down_weight, rows, FLAT_WIDTH, PARTIAL_WIDTH, compute_kernel_config=compute_kernel_config,
        dtype=ttnn.float32,
    )
    return normalized, partial


def lowrank_gate(gathered_partials, normalized, up_weight, *, gather=None):
    """The rest of ``read_rows`` on a row group from the gathered partials ``[TP, 1, rows, 384]`` fp32: the device sum,
    bf16, SiLU, the up linear and ``gr_slab.gate`` with the normalized rows; the block rows ``[1, 1, rows, H/TP]`` and
    the injection ``[1, 1, rows, 4]`` (sigmoid x 2 of the injection columns), bf16 DRAM.

    ``gather`` (T7): a ``[1, 1, rows, H]`` tensor the program also fills with the block rows' all-gather (the
    consumer's ``ttnn.all_gather``, bitwise: tiles copied unchanged), sent over the fabric column group by column
    group while the program computes (``fused/line_gather``; two cores of the grid become its transport)."""

    row_tiles = row_tiles_of(normalized)
    rows = row_tiles * TILE
    mesh = normalized.device()
    block = fp.allocate((1, 1, rows, LOCAL_HIDDEN), BF16, ttnn.TILE_LAYOUT, mesh)
    injection = fp.allocate((1, 1, rows, BRANCHES), BF16, ttnn.TILE_LAYOUT, mesh)
    if gather is None:
        tensors = (gathered_partials, normalized, up_weight, block, injection)
        key = ("gr_rows.lowrank_gate", row_tiles, *(fp.tensor_key(t) for t in tensors))
        fp.launch(key, lambda *args: _lowrank_gate_program(*args, row_tiles=row_tiles), tensors)
    else:
        from .. import line_gather

        _expect(gather, (1, 1, rows, HIDDEN), BF16, "gathered block rows")
        tensors = (gathered_partials, normalized, up_weight, block, injection, gather)
        key = ("gr_rows.lowrank_gate_gather", row_tiles, *(fp.tensor_key(t) for t in tensors))
        line_gather.launch_mesh(
            key,
            lambda rank, links, *args: _lowrank_gate_program(*args[:5], row_tiles=row_tiles, gather=(rank, args[5], links)),
            tensors,
        )
        gather.update_tensor_topology(gathered_partials.tensor_topology())  # replicated, as the all_gather's
    block.update_tensor_topology(normalized.tensor_topology())
    injection.update_tensor_topology(gathered_partials.tensor_topology())  # replicated, as the gathered partials
    return block, injection


def _lowrank_gate_program(gathered_partials, normalized, up_weight, block, injection, *, row_tiles, gather=None):
    rows = row_tiles * TILE
    devices = int(gathered_partials.shape[0])
    _expect(gathered_partials, (devices, 1, rows, PARTIAL_WIDTH), FP32, "gathered partials")
    _expect(normalized, (1, 1, rows, FLAT_WIDTH), BF16, "normalized rows")
    _expect(up_weight, (1, 1, PARTIAL_WIDTH, FLAT_WIDTH), BF16, "up")
    mesh = normalized.device()
    if gather is None:
        cores, mb, sub_blocks, column_cores, plan = _column_plan(mesh, row_tiles)
        reader_groups = {column_cores: cores}
        transports = []
    else:
        from .. import line_gather

        cores, mb, sub_blocks, reader_groups, plan, transports = _column_plan(mesh, row_tiles, line_gather.LINKS)
        if sub_blocks != 1:
            raise ValueError(f"gr_rows: the gathering lowrank_gate takes one sub-block per core, got {sub_blocks}")
        column_cores = max(reader_groups)
    grp, nt = LG_GROUP, PARTIAL_TILES
    cb = dict(
        cb_pg=0, cb_q=1, cb_lr=2, cb_w=3, cb_nws=4, cb_up=5, cb_zero=6, cb_gate=7, cb_gated=8, cb_inj=16, cb_out=17
    )
    cbs = [
        fp.cb_descriptor(cb["cb_pg"], FP32, TILE_FP32, devices * nt, cores),
        fp.cb_descriptor(cb["cb_q"], BF16, TILE_BF16, nt, cores),
        fp.cb_descriptor(cb["cb_lr"], BF16, TILE_BF16, mb * nt, cores),
        fp.cb_descriptor(cb["cb_w"], BF16, TILE_BF16, (6 if mb <= 3 else 4) * nt * grp, cores),  # a group ahead
        fp.cb_descriptor(cb["cb_nws"], BF16, TILE_BF16, 2 * mb * BRANCHES * grp, cores),
        fp.cb_descriptor(cb["cb_up"], BF16, TILE_BF16, mb * BRANCHES * grp, cores),
        fp.cb_descriptor(cb["cb_zero"], BF16, TILE_BF16, 1, cores),
        fp.cb_descriptor(cb["cb_gate"], BF16, TILE_BF16, BRANCHES * grp, cores),
        fp.cb_descriptor(cb["cb_gated"], BF16, TILE_BF16, BRANCHES * grp, cores),
        fp.cb_descriptor(cb["cb_inj"], BF16, TILE_BF16, 2, cores),
        fp.cb_descriptor(cb["cb_out"], BF16, TILE_BF16, 2 * grp, cores),
    ]
    named = dict(
        cb,
        hidden_tiles=HIDDEN_TILES,
        n_tiles=nt,
        k_tiles=nt,
        branches=BRANCHES,
        row_tiles=row_tiles,
        group=grp,
        mb=mb,
        devices=devices,
        inject=INJECT_TILE,
        sub_blocks=sub_blocks,
        column_cores=column_cores,
        sem_free=SEM_FREE,
        sem_landed=SEM_LANDED,
    )
    readers = [
        fp.reader_kernel(
            KERNELS["lg_reader"],
            group_cores,
            fp.accessor_args(gathered_partials) + fp.accessor_args(up_weight) + fp.accessor_args(normalized),
            [
                (
                    core,
                    [
                        gathered_partials.buffer_address(),
                        up_weight.buffer_address(),
                        normalized.buffer_address(),
                        start,
                        count,
                        *column,
                    ],
                )
                for core, start, count, column in plan
                if len(column) - 2 == height
            ],
            named=dict(named, column_cores=height),
        )
        for height, group_cores in sorted(reader_groups.items(), reverse=True)
    ]
    compute = fp.compute_kernel(
        KERNELS["lg_compute"],
        cores,
        [],
        [(core, [count]) for core, _start, count, _column in plan],
        named=named,
        fp32_dest=True,
        unpack_to_dest_fp32=(cb["cb_pg"], cb["cb_nws"], cb["cb_up"], cb["cb_gate"]),
    )
    signal = [len(transports)]
    for t in transports:
        noc = mesh.worker_core_from_logical_core(t)
        signal += [int(noc.x), int(noc.y)]
    writer = fp.writer_kernel(
        KERNELS["lg_writer"],
        cores,
        fp.accessor_args(injection) + fp.accessor_args(block),
        [
            (core, [injection.buffer_address(), block.buffer_address(), start, count] + (signal if transports else []))
            for core, start, count, _c in plan
        ],
        named=dict(named, signal=int(bool(transports)), ready_sem=_ready_sem()),
    )
    sems = [fp.semaphore_descriptor(i, cores, 0) for i in (SEM_FREE, SEM_LANDED)]
    kernels = [*readers, compute, writer]
    if transports:
        from .. import line_gather

        rank, out, links = gather
        reader_t, senders, scratch = line_gather.transport_kernels(
            mesh, rank, transports, block, out, dim=3, ppt=line_gather.PPT_BF16, sync_every=line_gather.SYNC_EVERY,
            local_copy=True, group=grp, producers=len(plan), connections=links,
        )
        kernels += [reader_t, *senders]
        cbs.append(scratch)
        sems += line_gather.ready_semaphores(transports, HIDDEN_TILES // grp)
    return fp.program_descriptor(kernels, cbs=cbs, semaphores=sems)


def _ready_sem() -> int:
    from .. import line_gather

    return line_gather.READY_SEM


def lowrank_gate_composed(gathered_partials, normalized, up_weight, prefill_dense, *, compute_kernel_config):
    """The chain (``read_rows`` on a row group after the partial gather)."""

    from .. import gr_slab

    dram = ttnn.DRAM_MEMORY_CONFIG
    rows = int(normalized.shape[2])
    reduced = ttnn.experimental.fast_reduce_nc(
        gathered_partials, dims=[0], output=None, compute_kernel_config=compute_kernel_config, memory_config=dram
    )
    reduced_bf16 = ttnn.typecast(reduced, ttnn.bfloat16, memory_config=dram)
    inject_rows = ttnn.slice(reduced_bf16, (0, 0, 0, RANK), (1, 1, rows, RANK + BRANCHES), memory_config=dram)
    low_rank = ttnn.silu(reduced_bf16, memory_config=dram)
    up_flat = prefill_dense.linear(
        low_rank, up_weight, rows, PARTIAL_WIDTH, FLAT_WIDTH, compute_kernel_config=compute_kernel_config
    )
    block = gr_slab.gate(up_flat, normalized)
    injection = ttnn.multiply(
        inject_rows,
        2.0,
        input_tensor_a_activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID, 4.0, 0.0)],
        memory_config=dram,
    )
    for t in (reduced, reduced_bf16, inject_rows, low_rank, up_flat):
        ttnn.deallocate(t)
    return block, injection


# The statistics write_stats computed with the residual it wrote, for the next read_rows of that residual (the next GR
# read: the attention write's output is the MLP read's input; the MLP write's the next layer's attention read). Keyed
# by the residual: the streamed prefill runs a layer over every row group before the next layer, so several row groups'
# entries are pending at once. A write whose output no GR read follows (``_read_follows``) keeps nothing, so nothing
# outlives the prefill's scope; entries whose residual or statistics were freed are dropped on the next write.
_pending: dict = {}
# take hits / misses (a read without the write's statistics runs rms_norm_pre_all_gather), for the perf notes
stats_counts = {"hit": 0, "miss": 0, "stored": 0, "skipped": 0}


def _purge() -> None:
    """Drop the entries whose residual or statistics were freed (a consumer that never read them, e.g. a warm)."""

    for key, (r, s) in list(_pending.items()):
        if not (r.is_allocated() and s.is_allocated()):
            del _pending[key]
            if s.is_allocated():
                ttnn.deallocate(s)


def _put_stats(residual, stats) -> None:
    _purge()
    _drop(id(residual))
    _pending[id(residual)] = (residual, stats)


def _drop(key) -> None:
    entry = _pending.pop(key, None)
    if entry is not None and entry[1].is_allocated():
        ttnn.deallocate(entry[1])


def drop_stats() -> None:
    """Free every pending statistics tensor."""

    for key in list(_pending):
        _drop(key)


def _take_stats(residual):
    entry = _pending.get(id(residual))
    if entry is not None and entry[0] is residual and residual.is_allocated() and entry[1].is_allocated():
        del _pending[id(residual)]
        stats_counts["hit"] += 1
        return entry[1]
    _drop(id(residual))
    _purge()
    stats_counts["miss"] += 1
    return None


def _read_follows(module) -> bool:
    """Whether a GR read of the written residual follows this module's write: after every attention write (the MLP
    read) and every MLP write but the last backbone layer's and the MTP layer's (the final norm reads those)."""

    from ...layer import BACKBONE_LAYERS

    weights = module.weights
    if weights.block == "attn":
        return True
    return weights.namespace == "backbone" and weights.layer_index < BACKBONE_LAYERS - 1


# The smallest row group served: at 4096 rows a core has one or two row tiles and the three programs are no faster
# than the chain on the device (the weight stream and its rounds are per grid column whatever the rows); 4096 keeps it.
MIN_ROWS = 8192


def admits_rows(rows: int) -> bool:
    """The row groups (``prefill_dense.is_row_group_rows``: T1's schedule) of at least MIN_ROWS rows at TP2."""

    from ...prefill_dense import is_row_group_rows

    return TP_SIZE == 2 and is_row_group_rows(rows) and rows >= MIN_ROWS


def read_rows_fused(module, residual_rows, *, gather_hidden: bool = False):
    """``Qwen38TTNNGatedResidual.read_rows`` on a row group: the statistics (``write_stats``'s when this residual is the
    one it wrote, else ``rms_norm_pre_all_gather``), their all_gather, ``norm_down``, the partials' all_gather and
    ``lowrank_gate``: three programs and two collectives, bitwise the chain.

    ``gather_hidden`` (T7, ``fused/line_gather`` on): ``lowrank_gate`` also all-gathers the block rows into a
    ``[1, 1, R, H]`` tensor over the fabric while it computes; the consumer takes it with :func:`take_gathered` in place
    of its own ``ttnn.all_gather`` of the block rows."""

    from ...contracts import TensorPlacement
    from ...gr import Qwen38TTNNGatedResidualState, _tp

    rows = row_tiles_of(residual_rows) * TILE
    dram = ttnn.DRAM_MEMORY_CONFIG
    stats = _take_stats(residual_rows)
    if stats is None:
        stats = ttnn.rms_norm_pre_all_gather(
            residual_rows, dtype=ttnn.bfloat16, memory_config=dram, compute_kernel_config=module.compute_config
        )
    module.mesh_contract.validate_tensor(stats, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
    gathered_stats = _tp.all_gather(stats, dim=3, memory_config=dram, consume=True)
    normalized, partial = norm_down(
        residual_rows,
        gathered_stats,
        module.weights.norm_scale_rows,
        module.weights.down_inject,
        epsilon=module.weights.epsilon,
    )
    ttnn.deallocate(gathered_stats)
    gathered = _tp.all_gather(partial, dim=0, memory_config=dram, consume=True)
    if tuple(int(v) for v in gathered.shape) != (TP_SIZE, 1, rows, PARTIAL_WIDTH):
        raise RuntimeError(f"gr_rows partial gather returned {list(gathered.shape)}")
    full = None
    if gather_hidden and gathers(rows, residual_rows.device()):
        full = fp.allocate((1, 1, rows, HIDDEN), BF16, ttnn.TILE_LAYOUT, residual_rows.device())
    block, injection = lowrank_gate(gathered, normalized, module.weights.up, gather=full)
    if full is not None:
        _put_gathered(block, full)
    ttnn.deallocate(gathered)
    ttnn.deallocate(normalized)
    module.mesh_contract.validate_tensor(injection, placement=TensorPlacement.REPLICATED)
    return block, Qwen38TTNNGatedResidualState(residual=residual_rows, injection=injection)


# T7: the block rows' all-gathers lowrank_gate filled (gather_hidden), keyed by the block rows, until the consumer
# (the GDN row-group body, the row-group MoE) takes its own. A block no consumer took is dropped (its gathered tensor
# freed) on the next put once the block is freed.
_gathered: dict = {}
gather_counts = {"put": 0, "taken": 0, "dropped": 0}


# Below this the transport's fixed cost beats the hidden all-gather (hw-p3b/c: 1024 rows +0.03 ms, 2048 -0.08 ms).
GATHER_MIN_ROWS = 2048


def gathers(rows: int, mesh) -> bool:
    """Whether a read of ``rows`` row-group rows can gather its block rows in lowrank_gate: ``line_gather`` on (TP2)
    and one sub-block per core (``_column_plan`` with the transport cores reserved)."""

    import math

    from .. import line_gather
    from ..registry import enabled

    if TP_SIZE != 2 or rows < GATHER_MIN_ROWS or not admits_rows(rows) or not enabled(line_gather.NAME):
        return False
    grid = mesh.compute_with_storage_grid_size()
    return math.ceil(rows // TILE / (int(grid.x) * int(grid.y) - line_gather.LINKS)) <= MB_MAX


def _put_gathered(block, full) -> None:
    for key, (b, f) in list(_gathered.items()):
        if not b.is_allocated():
            del _gathered[key]
            if f.is_allocated():
                ttnn.deallocate(f)
            gather_counts["dropped"] += 1
    _gathered[id(block)] = (block, full)
    gather_counts["put"] += 1


def take_gathered(block):
    """The ``[1, 1, R, H]`` all-gather of ``block`` (replicated, the caller's to free) when the GR read that produced
    ``block`` gathered it, else None (the caller runs its own all_gather)."""

    entry = _gathered.pop(id(block), None)
    if entry is None:
        return None
    if entry[0] is not block or not block.is_allocated():
        if entry[1].is_allocated():
            ttnn.deallocate(entry[1])
        gather_counts["dropped"] += 1
        return None
    gather_counts["taken"] += 1
    return entry[1]


def write_rows_fused(module, block_rows, state, *, fallback):
    """``write_rows`` on a row group: ``write_stats`` (the statistics kept for the next read of the new residual);
    other rows take ``fallback`` (the bound write_rows: gr_write or the chain)."""

    from ...contracts import TensorPlacement

    rows = int(state.residual.shape[2])
    if not admits_rows(rows):
        return fallback(block_rows, state)
    module.mesh_contract.validate_tensor(state.injection, placement=TensorPlacement.REPLICATED)
    if not _read_follows(module):
        stats_counts["skipped"] += 1
        return fallback(block_rows, state)
    output, stats = write_stats(block_rows, state.residual, state.injection)
    module.mesh_contract.validate_tensor(output, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
    _put_stats(output, stats)
    stats_counts["stored"] += 1
    return output


register(
    FusedKernel(
        name=NAME,
        replaces="the row-group GR read and write (T1): gr_write + rms_norm_pre_all_gather, gr_slab.norm + the down "
        "linear, fast_reduce_nc + typecast + slice + silu + the up linear + gr_slab.gate + the injection multiply "
        "(write_stats, norm_down, lowrank_gate)",
        tolerance=BITWISE,
        fused=read_rows_fused,
        composed=norm_down_composed,
        gate=None,
    )
)
