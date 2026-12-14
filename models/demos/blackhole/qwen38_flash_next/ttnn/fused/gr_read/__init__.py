# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gr_read``: the gated-residual read as three compute programs around the chain's two collectives.

``stats`` -> all_gather -> ``normalize_down`` -> all_gather_async -> ``low_rank_gate`` repeat the LLK sequence of
``Qwen38TTNNGatedResidual._read_composed`` on the same tiles, so the output is bitwise equal to the chain. Rows 1..32:
the residual ``[1, 4, rows, H/TP]`` is four branch row-blocks of one row tile each. The builders take device tensors
only, so one chip can run the four device slices in turn with host gathers between them.

TP geometry (``QWEN38_TP``): the local hidden is ``hidden / TP`` (first model: 640 at TP4, 1280 at TP2), one gate core
per local hidden tile (a ``GATE_COLUMNS`` x ``HIDDEN_TILES / GATE_COLUMNS`` rectangle: 5 x 4 at TP4, 5 x 8 at TP2; a
model whose local hidden tiles five does not divide takes four columns, 4 x 8 for the second model at TP2), the RMS mean
is over the global hidden (``1 / 2560`` at every width for the first model), and the K-block spills follow the chain's decode-matmul configs
(``in0_block_w`` at TP4; off TP4 the current chain's exact reloads: see ``chain_spills``). TP4's values are the ones this
kernel was validated with. TP1 (local hidden 2560) halves the per-core work where L1 would overflow: two norm cores per
branch (``NORM_SPLIT``), a streamed weight column on the down workers, and two hidden tiles per gate core on a 5 x 8
rectangle (``GATE_TILES_PER_CORE``; the kernels' ``GR_GATE_TILES`` / ``GR_STREAM_REPEAT`` defines, unset at TP4/TP2).
"""

from __future__ import annotations

import os
import struct

import ttnn

from models.demos.blackhole.qwen38_flash_next.config import DIMS, tp_size_from_env

from .. import program as fp
from ..registry import BITWISE, FusedKernel, register

NAME = "gr_read"
SITE = "ttnn/fused/gr_read GR front"
TP_SIZE = tp_size_from_env()  # the process's TP width (registry.TP_ADMITTED says where the kernel serves)
TP_AXIS = 1
BRANCHES = DIMS.residual_branches
HIDDEN = DIMS.hidden_size
LOCAL_HIDDEN = HIDDEN // TP_SIZE  # 640 at TP4
FLAT_WIDTH = BRANCHES * LOCAL_HIDDEN  # 2560 at TP4
RANK = DIMS.residual_rank
TILE = fp.TILE
# down + injection columns: the rank, the injection tile, a zero tile (384 at the first model, 320 at the second)
PARTIAL_WIDTH = RANK + 2 * TILE
HIDDEN_TILES = LOCAL_HIDDEN // TILE  # 20 at TP4
FLAT_TILES = FLAT_WIDTH // TILE  # 80 at TP4
PARTIAL_TILES = PARTIAL_WIDTH // TILE  # 12 at the first model, 10 at the second
INJECT_TILE = RANK // TILE  # 10 at the first model: the inject columns 320-323 sit in this partial tile
STATS_TILES = TP_SIZE  # gathered stats tiles per branch row-block
# normalize_down's matmul cores: one per partial tile on a PARTIAL_TILES / 2 x 2 rectangle (6 x 2 at the first model)
DOWN_COLUMNS = PARTIAL_TILES // 2
# low_rank_gate's row cores off the pipelined form (TP4 / TP1): four of three tiles at the first model; five of two
# where four do not divide the partial row
LOW_RANK_CORES = 4 if PARTIAL_TILES % 4 == 0 else 5
LOW_RANK_TILES_PER_CORE = PARTIAL_TILES // LOW_RANK_CORES  # 3 at the first model
# The low-rank-gate consumers: one core per local hidden tile on a GATE_COLUMNS-wide rectangle (5 x 4 at TP4, 5 x 8 at
# TP2); TP1's 80 tiles take two per core on 5 x 8 (a multicast rectangle's rows stay within the grid with the producer
# row above it).
GATE_COLUMNS = 5 if HIDDEN_TILES % 5 == 0 else 4
GATE_ROWS = min(HIDDEN_TILES // GATE_COLUMNS, 8)
GATE_TILES_PER_CORE = HIDDEN_TILES // (GATE_COLUMNS * GATE_ROWS)  # 1 at TP4 / TP2, 2 at TP1
# Norm cores per branch in normalize_down: 1 at TP4 / TP2; TP1's 80-tile branch is split over two (L1).
NORM_SPLIT = 2 if TP_SIZE == 1 else 1
NORM_TILES = HIDDEN_TILES // NORM_SPLIT
if (
    PARTIAL_TILES % 2
    or PARTIAL_TILES % LOW_RANK_CORES
    or HIDDEN_TILES % (GATE_COLUMNS * GATE_ROWS)
    or INJECT_TILE >= PARTIAL_TILES
):
    raise ValueError(
        f"gr_read layout: {PARTIAL_TILES} partial tiles over {DOWN_COLUMNS} x 2 down cores / {LOW_RANK_CORES} row cores, "
        f"{HIDDEN_TILES} local hidden tiles over a {GATE_COLUMNS} x {GATE_ROWS} gate rectangle, inject tile {INJECT_TILE}"
    )
EPS = 1e-6
BF16, FP32 = ttnn.bfloat16, ttnn.float32
TILE_BF16, TILE_FP32 = fp.TILE_BYTES[BF16], fp.TILE_BYTES[FP32]
READER = fp.kernel_source(NAME, "reader.cpp")
WRITER = fp.kernel_source(NAME, "writer.cpp")
STATS = fp.kernel_source(NAME, "stats_compute.cpp")
NORM = fp.kernel_source(NAME, "norm_compute.cpp")
DOWN = fp.kernel_source(NAME, "down_compute.cpp")
LOWRANK = fp.kernel_source(NAME, "lowrank_compute.cpp")
GATE = fp.kernel_source(NAME, "gate_compute.cpp")
MCAST_WRITER = fp.kernel_source(NAME, "mcast_writer.cpp")
MCAST_READER = fp.kernel_source(NAME, "mcast_reader.cpp")
NOC_PROBE = fp.kernel_source(NAME, "noc_probe.cpp")
GATE_PIPE_READER = fp.kernel_source(NAME, "gate_pipe_reader.cpp")
GATE_PIPE_WRITER = fp.kernel_source(NAME, "gate_pipe_writer.cpp")
GATE_PIPE_COMPUTE = fp.kernel_source(NAME, "gate_pipe_compute.cpp")
LOWRANK_HUB_WRITER = fp.kernel_source(NAME, "lowrank_hub_writer.cpp")
DOWN_RELAY = fp.kernel_source(NAME, "down_relay_compute.cpp")
DOWN_RELAY_WRITER = fp.kernel_source(NAME, "down_relay_writer.cpp")
_NOC_MAPS: dict[int, dict[tuple[int, int], tuple[int, int]]] = {}
NONE_CB = 0xFF
# The chain's DRAM-sharded linears spill the fp32 partial to a CB between K blocks (8 tiles for down+inject, 6 for up
# at TP4: the linears' in0_block_w) and reload it through SrcA, which rounds it; the kernels reproduce that to stay
# bitwise. These are the TP4 values the kernel was validated with. The tt-metal build of milestone 2 reloads the fp32
# partials of the DRAM-sharded factory into the dest unrounded (UnpackToDest: "reload_partials_to_dest"), so its
# chain accumulates a split K exactly as one block: off TP4 (a new admission, proven against that build) the kernels
# spill nowhere (``chain_spills``). TP4 keeps its validated values (see the lab note "q38fn fused dense").
DOWN_SPILL, UP_SPILL = 8, 6
# The low-rank stage's device sum: off TP4 fast_reduce_nc's current exact fp32 path (kernels/lowrank_compute.cpp,
# GR_EXACT_FP32_SUM); TP4 keeps the validated program (no define, no UnpackToDest).
EXACT_SUM = {"defines": [("GR_EXACT_FP32_SUM", "1")], "unpack_to_dest_fp32": (0,)}
LOWRANK_SUM = {} if TP_SIZE == 4 else EXACT_SUM
# Weight tiles per reader batch (one NoC barrier per batch): TP4's validated 8 (down) and 12 (up); off TP4 the twice /
# four times longer weight columns are read in wider batches (more reads in flight per core), the same bytes.
DOWN_WEIGHT_BATCH = 8 if TP_SIZE == 4 else 32
UP_WEIGHT_BATCH = PARTIAL_TILES if TP_SIZE == 4 else BRANCHES * PARTIAL_TILES
# The down workers' weight-column CB: the whole column (TP4 / TP2), two batches at TP1 (a 320-tile column next to the
# 320-tile normalized row overflows L1).
DOWN_WEIGHT_CB_TILES = FLAT_TILES if TP_SIZE != 1 else 2 * DOWN_WEIGHT_BATCH
# normalize_down's relayed down matmul (``relay``, the final mixer at TP2): the K rows split by branch over BRANCHES
# rectangles of the down layout (rows 2b, 2b + 1; the norm cores on row 2 * BRANCHES), norm core b multicasting its
# normalized tiles into rectangle b only. Column t's worker in rectangle b multiplies K quarter b by its quarter of the
# weight column and hands the fp32 partial to the column's worker in rectangle b + 1, which loads it into its dest
# exactly (UnpackToDest) and keeps accumulating (down_relay_compute.cpp, down_relay_writer.cpp); rectangle
# BRANCHES - 1 writes the partial. The dest accumulates the same K tiles in the same order as the one-rectangle
# program with no spill: bitwise. Each core reads a quarter of a column (the 12-reader column streams were the
# program's critical path, MT1) and each rectangle receives a quarter of the row.
RELAY_CB, RELAY_SEM, RELAY_WEIGHT_BATCH = 11, 1, 8
# The final mixer's normalize_down relays where supported; QWEN38_FINAL_MIXER_RELAY=0 keeps the one-rectangle program
# (the same outputs).
FINAL_MIXER_RELAY = os.environ.get("QWEN38_FINAL_MIXER_RELAY", "1") != "0"
GATE_DEFINES = () if GATE_TILES_PER_CORE == 1 else (("GR_GATE_TILES", str(GATE_TILES_PER_CORE)),)
GATE_READER_DEFINES = () if GATE_TILES_PER_CORE == 1 else (("GR_STREAM_REPEAT", "1"),)
CONST_SCALER, CONST_COL_SCALAR, CONST_ZERO = 1, 2, 3
# low_rank_gate's gate cores pipelined per branch (TP2: one hidden tile a core, the whole K in one block): the weight
# streams one branch column at a time (``gate_pipe_reader.cpp``), the low-rank row is received on the writer RISC
# (``gate_pipe_writer.cpp``) and the compute runs each branch's matmul, sigmoid and product as its column lands
# (``gate_pipe_compute.cpp``); bitwise gate_compute.cpp. TP4 / TP1 keep the validated kernels (False: the tests'
# reference program).
GATE_PIPE = TP_SIZE == 2
# The pipelined gate core j takes the branches in the order (i + j % GATE_ROTATIONS) % 4, so the cores' concurrent
# reads spread over the up weight's DRAM banks (branch b's columns: banks 2b, 2b + 1 at TP2).
GATE_ROTATIONS = 4
# The pipelined gate cores' up K: the up weight's rows >= RANK are zero (ttnn/gr.py's ``up_pad``: the injection tile and
# the zero tile of the partial row multiply nothing), so the gate cores read and multiply only K tiles [0, RANK / TILE)
# (10 at the first model, 8 at the second); a skipped tile's products are +-0, which leave the fp32 dest sum's value
# unchanged (bitwise the validated program's full-K sum, checked by the pipe test). The low-rank row CB keeps its
# PARTIAL_TILES pages (the hub multicasts the whole row).
if RANK % TILE:
    raise ValueError(f"GR residual rank {RANK} is not a whole number of tiles")
GATE_K_TILES = RANK // TILE
# The pipelined gate cores' weight columns split over both NoCs: the reader RISC reads K tiles [0, GATE_K_SPLIT) of
# each column, the writer RISC the rest (GATE_K_TILES: the reader reads everything).
GATE_K_SPLIT = GATE_K_TILES // 2
GATE_HALF_SEM = 3
# The pipelined program's one-tile producers gather their tiles on the hub producer (semaphore HUB_SEM), which
# multicasts the row and sets ROW_FLAG on the gate cores.
ROW_FLAG, HUB_SEM = 1, 2
LOW_RANK_HUB = 0
# Where the front (gr_recip_last) leaves low_rank_gate's inputs: bit 0 the gathered partials, bit 1 the normalized row
# in L1 (interleaved) with the pipelined gate (TP2), so the producers' and gate cores' reads of them do not queue behind
# the up weight stream in the DRAM banks. About 416 KB of L1 (interleaved over the grid) for the length of one front +
# low_rank_gate pair; ~3.5 us per call (~0.3 ms/token at TP2) vs DRAM. QWEN38_GR_L1_INPUTS=0 puts both in DRAM
# (bitwise the same outputs). Listed in the L1 usage register, /data/notes/2026-11-20 - q38fn l1 usage.md.
GATE_L1_INPUTS = int(os.environ.get("QWEN38_GR_L1_INPUTS") or "3")


def gate_input_memory(which: str):
    bit = {"partials": 1, "normalized": 2}[which]
    return ttnn.L1_MEMORY_CONFIG if GATE_PIPE and GATE_L1_INPUTS & bit else ttnn.DRAM_MEMORY_CONFIG


def _bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


# The RMS mean over the global hidden (the chain's reduce factor: local width x devices = 2560 at every TP width);
# 0x39CCCCCD, truncated to the bf16 scaler 0x39CC like the chain's.
AVG_SCALER_BITS = _bits(1.0 / HIDDEN)


def residual_rows(residual) -> int:
    shape, padded = tuple(residual.shape), tuple(residual.padded_shape)
    if len(shape) != 4 or shape[:2] != (1, BRANCHES) or shape[3] != LOCAL_HIDDEN or padded[2] != TILE:
        raise ValueError(
            f"GR residual must be [1, {BRANCHES}, 1..{TILE}, {LOCAL_HIDDEN}] padded to one row tile, got {shape}"
        )
    if residual.layout != ttnn.TILE_LAYOUT or residual.dtype != BF16:
        raise ValueError("GR residual must be TILE bfloat16")
    return shape[2]


def _expect(tensor, shape: tuple[int, ...], dtype, label: str) -> None:
    if tuple(tensor.shape) != shape or tensor.dtype != dtype or tensor.layout != ttnn.TILE_LAYOUT:
        raise ValueError(
            f"{label} must be TILE {dtype} {shape}, got {tensor.layout} {tensor.dtype} {tuple(tensor.shape)}"
        )


def _tiles_wide(tensor) -> int:
    return tensor.padded_shape[-1] // TILE


def _stream(tensor, outer: int, inner: int, first: int, inner_stride: int, outer_stride: int, batch: int) -> list[int]:
    if (outer * inner) % batch:
        raise ValueError(f"stream of {outer * inner} tiles is not a multiple of batch {batch}")
    return [tensor.buffer_address(), outer, inner, first, inner_stride, outer_stride, batch]


def _reader(cores, streams, consts, runtime, gate=None):
    """streams: [(tensor, cb)]; consts: [(kind, cb)]; runtime: per core -> (stream args lists, const bits list);
    ``gate`` = (stream index, program semaphore id, count): that stream is read once the semaphore reached the count
    (a producer of the same program signals that its pages are complete), then the semaphore is reset."""

    compile_args = [len(streams), *[cb for _, cb in streams], *[0] * (4 - len(streams)), len(consts)]
    for kind, cb in consts:
        compile_args += [kind, cb]
    compile_args += [0, 0] * (3 - len(consts))
    compile_args += list(gate) if gate is not None else [NONE_CB, 0, 0]
    for slot in range(4):  # the kernel defines four accessor sets; unused slots repeat the first tensor's
        compile_args += fp.accessor_args(streams[min(slot, len(streams) - 1)][0])
    return fp.reader_kernel(
        READER,
        cores,
        compile_args,
        [(core, [a for args in stream_args for a in args] + list(bits)) for core, (stream_args, bits) in runtime],
    )


def _writer(cores, streams, runtime):
    """streams: [(tensor, cb)]; runtime: per core -> list of (count, first, stride, batch) per stream."""

    compile_args = [len(streams), *[cb for _, cb in streams], *[0] * (3 - len(streams))]
    for slot in range(3):
        compile_args += fp.accessor_args(streams[min(slot, len(streams) - 1)][0])
    return fp.writer_kernel(
        WRITER,
        cores,
        compile_args,
        [
            (
                core,
                [
                    a
                    for (tensor, _), (count, first, stride, batch) in zip(streams, per_stream)
                    for a in (tensor.buffer_address(), count, first, stride, batch)
                ],
            )
            for core, per_stream in runtime
        ],
    )


def stats(residual):
    """Stage 1: the per-branch sum of squares over the local 640 -> ``[1, 4, rows, 32]`` bf16 (4 tiles)."""

    rows = residual_rows(residual)
    mesh = residual.device()
    out = fp.allocate((1, BRANCHES, rows, TILE), BF16, ttnn.TILE_LAYOUT, mesh)
    work = fp.split_work(BRANCHES, mesh)
    cores = fp.core_set(work)
    cbs = [
        fp.cb_descriptor(0, BF16, TILE_BF16, HIDDEN_TILES, cores),
        fp.cb_descriptor(1, FP32, TILE_FP32, 1, cores),
        fp.cb_descriptor(2, FP32, TILE_FP32, HIDDEN_TILES, cores),
        fp.cb_descriptor(16, BF16, TILE_BF16, 1, cores),
    ]
    reader = _reader(
        cores,
        [(residual, 0)],
        [(CONST_SCALER, 1)],
        [(w.core, ([_stream(residual, 1, HIDDEN_TILES, w.start * HIDDEN_TILES, 1, 0, 4)], [_bits(1.0)])) for w in work],
    )
    compute = fp.compute_kernel(STATS, cores, [HIDDEN_TILES], fp32_dest=True)
    writer = _writer(cores, [(out, 16)], [(w.core, [(1, w.start, 1, 1)]) for w in work])
    meta = fp.program_meta(
        NAME,
        "stats",
        outputs=((out, 3),),
    )
    return fp.run_program([residual, out], fp.program_descriptor([reader, compute, writer], cbs=cbs), meta=meta)


class NocMapMismatch(RuntimeError):
    """The devices map logical cores to different NoC coordinates; one replicated descriptor cannot multicast."""


def noc_map(mesh) -> dict[tuple[int, int], tuple[int, int]]:
    """Logical compute core -> NoC-0 coordinates, read once per mesh by a probe program (Python has no such binding).

    Every device runs the probe; the maps must agree."""

    key = id(mesh)
    if key not in _NOC_MAPS:
        grid = mesh.compute_with_storage_grid_size()
        cores = [ttnn.CoreCoord(x, y) for x in range(grid.x) for y in range(grid.y)]
        out = fp.allocate((1, 1, TILE, TILE * len(cores)), ttnn.uint32, ttnn.TILE_LAYOUT, mesh)
        core_set = _core_set(cores)
        probe = fp.writer_kernel(
            NOC_PROBE, core_set, fp.accessor_args(out), [(c, [out.buffer_address(), i]) for i, c in enumerate(cores)]
        )
        fp.run_program(
            [out, out],
            fp.program_descriptor(
                [probe], cbs=[fp.cb_descriptor(0, ttnn.uint32, fp.TILE_BYTES[ttnn.uint32], 1, core_set)]
            ),
        )
        maps = []
        for shard in ttnn.get_device_tensors(out):  # one probe tile per device of the mesh
            words = ttnn.to_torch(shard).reshape(TILE, len(cores), TILE)[0]  # row 0 of each tile: words 0..3
            maps.append({(c.x, c.y): (int(words[i, 0]), int(words[i, 1])) for i, c in enumerate(cores)})
        ttnn.deallocate(out)
        if any(m != maps[0] for m in maps[1:]):
            raise NocMapMismatch(f"logical-to-NoC maps differ across the {len(maps)} devices of the mesh")
        _NOC_MAPS[key] = maps[0]
    return _NOC_MAPS[key]


def _rectangle(mesh, width: int, height: int, *, rows_above: int):
    """Consumers on the logical rectangle [0, width) x [0, height) and producers on row ``height`` (x < rows_above)."""

    grid = mesh.compute_with_storage_grid_size()
    if grid.x < max(width, rows_above) or grid.y < height + 1:
        raise RuntimeError(
            f"compute grid {grid.x}x{grid.y} cannot hold {width}x{height} consumers and {rows_above} producers"
        )
    consumers = [ttnn.CoreCoord(x, y) for x in range(width) for y in range(height)]
    producers = [ttnn.CoreCoord(x, height) for x in range(rows_above)]
    noc = noc_map(mesh)
    xs = sorted({noc[(c.x, c.y)][0] for c in consumers})
    ys = sorted({noc[(c.x, c.y)][1] for c in consumers})
    if xs != list(range(xs[0], xs[0] + width)) or ys != list(range(ys[0], ys[0] + height)):
        raise RuntimeError(f"consumer cores are not a contiguous NoC rectangle: x {xs} y {ys}")
    return consumers, producers, (xs[0], ys[0], xs[-1], ys[-1])


CORE_MERGE_ENV = "QWEN38_GR_CORE_MERGE"


def core_merge_from_env() -> bool:
    """dg10: gr_read's and gr_recip_last's kernel, CB and semaphore core sets as few rectangles (default);
    ``QWEN38_GR_CORE_MERGE=0`` keeps one CoreRange per core. Same cores, args and programs either way (bitwise); only
    the launch's dispatch differs (~6 us per layer trace segment at B=1)."""

    value = os.environ.get(CORE_MERGE_ENV, "").strip().lower()
    if value in ("", "1", "on", "true", "yes"):
        return True
    if value in ("0", "off", "false", "no"):
        return False
    raise ValueError(f"{CORE_MERGE_ENV} must be 0 or 1, got {value!r}")


def _core_set(cores) -> ttnn.CoreRangeSet:
    cores = list(cores)
    if core_merge_from_env():
        return fp.cells_to_ranges(cores)
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def _mcast_writer(cores, runtime, *, src_cb, dst_cb, tiles, tiles_tensor=None, extra=None, sem=0):
    """runtime: per core -> (dst tile offset, rect, (first, stride) for the tiles tensor, (count, first, stride, batch) extra)."""

    extra_tensor, extra_cb = extra if extra is not None else (tiles_tensor, NONE_CB)
    accessor_tensor = tiles_tensor if tiles_tensor is not None else extra_tensor
    compile_args = [src_cb, dst_cb, tiles, 1 if tiles_tensor is not None else 0, extra_cb, sem]
    compile_args += fp.accessor_args(accessor_tensor) + fp.accessor_args(extra_tensor)
    args = []
    for core, (offset, rect, tiles_args, extra_args) in runtime:
        first, stride = tiles_args
        count, efirst, estride, batch = extra_args
        args.append(
            (
                core,
                [
                    offset,
                    *rect,
                    tiles_tensor.buffer_address() if tiles_tensor is not None else 0,
                    first,
                    stride,
                    extra_tensor.buffer_address() if extra is not None else 0,
                    count,
                    efirst,
                    estride,
                    batch,
                ],
            )
        )
    return fp.writer_kernel(MCAST_WRITER, cores, compile_args, args)


def _mcast_reader(cores, streams, runtime, *, recv_cb, recv_tiles, senders, zero_cb=NONE_CB, sem=0, defines=()):
    """streams: [(tensor, cb)] (<= 2, each CB holds its whole stream); runtime: per core -> stream arg lists."""

    compile_args = [
        recv_cb,
        recv_tiles,
        senders,
        sem,
        len(streams),
        *[cb for _, cb in streams],
        *[0] * (2 - len(streams)),
        zero_cb,
    ]
    for slot in range(2):
        compile_args += fp.accessor_args(streams[min(slot, len(streams) - 1)][0])
    return fp.reader_kernel(
        MCAST_READER,
        cores,
        compile_args,
        [(core, [a for args in stream_args for a in args]) for core, stream_args in runtime],
        defines=defines,
    )


def _weight_format(weight) -> tuple:
    """dm2: a weight's CB data format, tile bytes and its matmul's math fidelity, as the chain's linears run it
    (decode_matmul: HiFi4 for BF16, HiFi2 for BFP8, LoFi for BFP4). The GR weights are BF16 (HiFi4, as validated);
    the final mixer reuses these programs on its dense-dtype weights."""

    dtype = weight.dtype
    fidelity = {BF16: "HiFi4", ttnn.bfloat8_b: "HiFi2", ttnn.bfloat4_b: "LoFi"}.get(dtype)
    if fidelity is None:
        raise ValueError(f"GR read weight dtype {dtype} is not BF16 / BFP8 / BFP4")
    return dtype, fp.TILE_BYTES[dtype], getattr(ttnn.MathFidelity, fidelity)


def relay_supported(mesh) -> bool:
    """normalize_down's ``relay``: TP2, one norm core per branch (a branch's tiles are one K quarter), whole weight
    pushes per quarter and room for BRANCHES rectangles plus the norm row."""

    grid = mesh.compute_with_storage_grid_size()
    return (
        TP_SIZE == 2
        and NORM_SPLIT == 1
        and FLAT_TILES == BRANCHES * HIDDEN_TILES
        and HIDDEN_TILES % RELAY_WEIGHT_BATCH == 0
        and int(grid.y) >= 2 * BRANCHES + 1
        and int(grid.x) >= max(DOWN_COLUMNS, BRANCHES)
    )


def _relay_rectangles(mesh):
    """Rectangle b = logical [0, DOWN_COLUMNS) x [2b, 2b + 2) (column tile t = x-major index t), the norm cores on row
    2 * BRANCHES. Returns (workers per rectangle, norm cores, NoC rectangle per rectangle)."""

    noc = noc_map(mesh)
    workers, rects = [], []
    for b in range(BRANCHES):
        cores = [ttnn.CoreCoord(x, 2 * b + y) for x in range(DOWN_COLUMNS) for y in range(2)]
        xs = sorted({noc[(c.x, c.y)][0] for c in cores})
        ys = sorted({noc[(c.x, c.y)][1] for c in cores})
        if xs != list(range(xs[0], xs[0] + DOWN_COLUMNS)) or ys != list(range(ys[0], ys[0] + 2)):
            raise RuntimeError(f"relay rectangle {b} is not a contiguous NoC rectangle: x {xs} y {ys}")
        workers.append(cores)
        rects.append((xs[0], ys[0], xs[-1], ys[-1]))
    producers = [ttnn.CoreCoord(b, 2 * BRANCHES) for b in range(BRANCHES)]
    return workers, producers, rects


def normalize_down(
    residual, gathered_stats, norm_scale, down_inject, *, down_spill: int = DOWN_SPILL, relay: bool = False
):
    """Stages 2a+2b as one program: the four norm cores multicast the normalized row into the matmul cores' (one per
    partial tile: twelve at the first model) (and write it for stage 3) while those cores prefetch their weight column. ``down_spill``: the chain's down
    linear's in0_block_w. ``relay`` (where ``relay_supported``; no spill): the K quarters on BRANCHES rectangles, the
    partial relayed through them (RELAY_CB; bitwise the one-rectangle program at ``down_spill`` = FLAT_TILES)."""

    rows = residual_rows(residual)
    _expect(gathered_stats, (1, BRANCHES, rows, TILE * STATS_TILES), BF16, "GR gathered stats")
    _expect(norm_scale, (1, BRANCHES, TILE, LOCAL_HIDDEN), FP32, "GR norm_scale rows")
    w_dtype, w_bytes, w_fidelity = _weight_format(down_inject)
    _expect(down_inject, (1, 1, FLAT_WIDTH, PARTIAL_WIDTH), w_dtype, "GR down_inject")
    mesh = residual.device()
    normalized = fp.allocate((1, 1, rows, FLAT_WIDTH), BF16, ttnn.TILE_LAYOUT, mesh)
    partial = fp.allocate((1, 1, rows, PARTIAL_WIDTH), FP32, ttnn.TILE_LAYOUT, mesh)
    n_tiles = _tiles_wide(down_inject)
    if relay:
        if not relay_supported(mesh) or down_spill != FLAT_TILES:
            raise ValueError("normalize_down: the relay needs TP2's layout and no spill (down_spill = FLAT_TILES)")
        return _normalize_down_relay(residual, gathered_stats, norm_scale, down_inject, normalized, partial, n_tiles)
    workers, producers, rect = _rectangle(mesh, DOWN_COLUMNS, 2, rows_above=BRANCHES * NORM_SPLIT)
    # norm core p normalizes branch p // NORM_SPLIT, its tiles [h * NORM_TILES, (h + 1) * NORM_TILES), h = p % NORM_SPLIT
    first_tile = [(p // NORM_SPLIT) * HIDDEN_TILES + (p % NORM_SPLIT) * NORM_TILES for p in range(len(producers))]
    w_set, p_set, all_set = _core_set(workers), _core_set(producers), _core_set(workers + producers)
    cbs = [
        fp.cb_descriptor(0, BF16, TILE_BF16, NORM_TILES, p_set),
        fp.cb_descriptor(1, BF16, TILE_BF16, STATS_TILES, p_set),
        fp.cb_descriptor(2, BF16, TILE_BF16, 1, p_set),
        fp.cb_descriptor(3, BF16, TILE_BF16, 1, p_set),
        fp.cb_descriptor(4, FP32, TILE_FP32, NORM_TILES, p_set),
        fp.cb_descriptor(5, FP32, TILE_FP32, 1, p_set),
        fp.cb_descriptor(6, FP32, TILE_FP32, 1, p_set),
        fp.cb_descriptor(7, BF16, TILE_BF16, NORM_TILES, p_set),
        fp.cb_descriptor(16, BF16, TILE_BF16, NORM_TILES, p_set),
        fp.cb_descriptor(8, BF16, TILE_BF16, FLAT_TILES, all_set),
        fp.cb_descriptor(9, w_dtype, w_bytes, DOWN_WEIGHT_CB_TILES, w_set),
        fp.cb_descriptor(10, FP32, TILE_FP32, 1, w_set),
        fp.cb_descriptor(17, FP32, TILE_FP32, 1, w_set),
    ]
    reader = _reader(
        p_set,
        [(gathered_stats, 1), (residual, 0), (norm_scale, 4)],
        [(CONST_SCALER, 2), (CONST_COL_SCALAR, 3)],
        [
            (
                core,
                (
                    [
                        _stream(gathered_stats, 1, STATS_TILES, (p // NORM_SPLIT) * STATS_TILES, 1, 0, STATS_TILES),
                        _stream(residual, 1, NORM_TILES, first_tile[p], 1, 0, 4),
                        _stream(norm_scale, 1, NORM_TILES, first_tile[p], 1, 0, 4),
                    ],
                    [AVG_SCALER_BITS, _bits(EPS)],
                ),
            )
            for p, core in enumerate(producers)
        ],
    )
    norm = fp.compute_kernel(NORM, p_set, [NORM_TILES, STATS_TILES, 4, 16], fp32_dest=True, unpack_to_dest_fp32=(4, 7))
    sender = _mcast_writer(
        p_set,
        [(core, (first_tile[p], rect, (first_tile[p], 1), (0, 0, 1, 1))) for p, core in enumerate(producers)],
        src_cb=16,
        dst_cb=8,
        tiles=NORM_TILES,
        tiles_tensor=normalized,
    )
    receiver = _mcast_reader(
        w_set,
        [(down_inject, 9)],
        [
            (core, [_stream(down_inject, 1, FLAT_TILES, w, n_tiles, 0, DOWN_WEIGHT_BATCH)])
            for w, core in enumerate(workers)
        ],
        recv_cb=8,
        recv_tiles=FLAT_TILES,
        senders=len(producers),
        # a streamed column (TP1): the received row is pushed once the CB's first two batches are in
        defines=() if DOWN_WEIGHT_CB_TILES == FLAT_TILES else (("GR_RECEIVE_AFTER", str(DOWN_WEIGHT_CB_TILES)),),
    )
    if FLAT_TILES % down_spill or down_spill % 8:
        raise ValueError(
            f"GR down spill {down_spill} must be a multiple of the 8-tile weight push dividing {FLAT_TILES}"
        )
    down = fp.compute_kernel(
        DOWN, w_set, [FLAT_TILES, 8, 8, 9, 17, down_spill, 10], fidelity=w_fidelity, fp32_dest=True
    )
    writer = _writer(w_set, [(partial, 17)], [(core, [(1, w, 1, 1)]) for w, core in enumerate(workers)])
    meta = fp.program_meta(
        NAME,
        "normalize_down",
        outputs=((normalized, 3),),  # the partial is a partial sum the caller hands to its gather
    )
    fp.run_program(
        [residual, gathered_stats, norm_scale, down_inject, normalized, partial],
        fp.program_descriptor(
            [reader, norm, sender, receiver, down, writer], cbs=cbs, semaphores=[fp.semaphore_descriptor(0, all_set)]
        ),
        meta=meta,
    )
    return normalized, partial


def _normalize_down_relay(residual, gathered_stats, norm_scale, down_inject, normalized, partial, n_tiles):
    """normalize_down's relay layout (see RELAY_CB): the norm cores' kernels as the one-rectangle program, each
    multicasting into its own rectangle; the workers' reader is mcast_reader.cpp on a K quarter."""

    w_dtype, w_bytes, w_fidelity = _weight_format(down_inject)
    mesh = residual.device()
    workers, producers, rects = _relay_rectangles(mesh)
    HT = HIDDEN_TILES
    all_workers = [c for ws in workers for c in ws]
    w_set, p_set = _core_set(all_workers), _core_set(producers)
    first_set, later_set = _core_set(workers[0]), _core_set([c for ws in workers[1:] for c in ws])
    all_set = _core_set(all_workers + producers)
    noc = noc_map(mesh)
    cbs = [
        fp.cb_descriptor(0, BF16, TILE_BF16, NORM_TILES, p_set),
        fp.cb_descriptor(1, BF16, TILE_BF16, STATS_TILES, p_set),
        fp.cb_descriptor(2, BF16, TILE_BF16, 1, p_set),
        fp.cb_descriptor(3, BF16, TILE_BF16, 1, p_set),
        fp.cb_descriptor(4, FP32, TILE_FP32, NORM_TILES, p_set),
        fp.cb_descriptor(5, FP32, TILE_FP32, 1, p_set),
        fp.cb_descriptor(6, FP32, TILE_FP32, 1, p_set),
        fp.cb_descriptor(7, BF16, TILE_BF16, NORM_TILES, p_set),
        fp.cb_descriptor(16, BF16, TILE_BF16, NORM_TILES, p_set),
        fp.cb_descriptor(8, BF16, TILE_BF16, HT, all_set),  # a rectangle's K quarter of the row lands here
        fp.cb_descriptor(9, w_dtype, w_bytes, HT, w_set),
        fp.cb_descriptor(RELAY_CB, FP32, TILE_FP32, 1, w_set),
        fp.cb_descriptor(17, FP32, TILE_FP32, 1, w_set),
    ]
    # norm core b normalizes branch b = K quarter b (NORM_SPLIT = 1), all of it
    reader = _reader(
        p_set,
        [(gathered_stats, 1), (residual, 0), (norm_scale, 4)],
        [(CONST_SCALER, 2), (CONST_COL_SCALAR, 3)],
        [
            (
                core,
                (
                    [
                        _stream(gathered_stats, 1, STATS_TILES, b * STATS_TILES, 1, 0, STATS_TILES),
                        _stream(residual, 1, NORM_TILES, b * HT, 1, 0, 4),
                        _stream(norm_scale, 1, NORM_TILES, b * HT, 1, 0, 4),
                    ],
                    [AVG_SCALER_BITS, _bits(EPS)],
                ),
            )
            for b, core in enumerate(producers)
        ],
    )
    norm = fp.compute_kernel(NORM, p_set, [NORM_TILES, STATS_TILES, 4, 16], fp32_dest=True, unpack_to_dest_fp32=(4, 7))
    sender = _mcast_writer(
        p_set,
        [(core, (0, rects[b], (b * HT, 1), (0, 0, 1, 1))) for b, core in enumerate(producers)],
        src_cb=16,
        dst_cb=8,
        tiles=NORM_TILES,
        tiles_tensor=normalized,
    )
    receiver = _mcast_reader(
        w_set,
        [(down_inject, 9)],
        [
            (core, [_stream(down_inject, 1, HT, t + b * HT * n_tiles, n_tiles, 0, RELAY_WEIGHT_BATCH)])
            for b, ws in enumerate(workers)
            for t, core in enumerate(ws)
        ],
        recv_cb=8,
        recv_tiles=HT,
        senders=1,
    )
    compute = [
        fp.compute_kernel(
            DOWN_RELAY, first_set, [HT, RELAY_WEIGHT_BATCH, 8, 9, 17, NONE_CB], fidelity=w_fidelity, fp32_dest=True
        ),
        fp.compute_kernel(
            DOWN_RELAY,
            later_set,
            [HT, RELAY_WEIGHT_BATCH, 8, 9, 17, RELAY_CB],
            fidelity=w_fidelity,
            fp32_dest=True,
            unpack_to_dest_fp32=(RELAY_CB,),
        ),
    ]
    writers = []
    for cores, receives, last in (
        (workers[0], 0, 0),
        ([c for ws in workers[1:-1] for c in ws], 1, 0),
        (workers[-1], 1, 1),
    ):
        if not cores:
            continue
        runtime = []
        for core in cores:
            b, t = next((b, ws.index(core)) for b, ws in enumerate(workers) if core in ws)
            nxt = noc[(workers[b + 1][t].x, workers[b + 1][t].y)] if not last else (0, 0)
            runtime.append((core, [*nxt, partial.buffer_address(), t]))
        writers.append(
            fp.writer_kernel(
                DOWN_RELAY_WRITER,
                _core_set(cores),
                [17, RELAY_CB, receives, last, RELAY_SEM] + fp.accessor_args(partial),
                runtime,
            )
        )
    meta = fp.program_meta(NAME, "normalize_down", outputs=((normalized, 3),))
    fp.run_program(
        [residual, gathered_stats, norm_scale, down_inject, normalized, partial],
        fp.program_descriptor(
            [reader, norm, sender, receiver, *compute, *writers],
            cbs=cbs,
            semaphores=[fp.semaphore_descriptor(0, all_set), fp.semaphore_descriptor(RELAY_SEM, w_set)],
        ),
        meta=meta,
    )
    return normalized, partial


def low_rank_gate(gathered_partials, normalized, up, *, up_spill: int = UP_SPILL):
    """Stages 3a+3b as one program: the four row cores multicast the low-rank row into the gate cores' CB (one per
    local hidden tile: twenty at TP4) while those cores prefetch their weight columns and normalized tiles; the
    injection tile comes from row core 3. ``up_spill``: the chain's up linear's in0_block_w.

    ``GATE_PIPE`` (TP2): ``PARTIAL_TILES`` one-tile row cores (twelve at the first model) gather their tiles on a hub that multicasts the row once, and the
    gate cores stream their weight one branch column at a time over both NoCs, computing each branch as it lands (the
    same per-tile LLK sequences: bitwise the program above)."""

    shape = tuple(gathered_partials.shape)
    if (
        len(shape) != 4
        or shape[0] not in (TP_SIZE, 1)
        or shape[1] != 1
        or shape[3] != PARTIAL_WIDTH
        or gathered_partials.dtype != FP32
    ):
        raise ValueError(f"GR gathered partials must be fp32 [{TP_SIZE} or 1, 1, rows, {PARTIAL_WIDTH}], got {shape}")
    # parts: the partials summed here; 1 = an already reduced row (dm2's final mixer feeds the chain's all-reduce),
    # copied exactly (the fp32 add path) before the one BF16 rounding.
    parts = shape[0]
    lowrank_sum = LOWRANK_SUM if parts == TP_SIZE else EXACT_SUM
    rows = shape[2]
    _expect(normalized, (1, 1, rows, FLAT_WIDTH), BF16, "GR normalized row")
    w_dtype, w_bytes, w_fidelity = _weight_format(up)
    _expect(up, (1, 1, PARTIAL_WIDTH, FLAT_WIDTH), w_dtype, "GR up")
    mesh = gathered_partials.device()
    block = fp.allocate((1, 1, rows, LOCAL_HIDDEN), BF16, ttnn.TILE_LAYOUT, mesh)
    injection = fp.allocate((1, 1, rows, BRANCHES), BF16, ttnn.TILE_LAYOUT, mesh)
    n_tiles = _tiles_wide(up)
    if GATE_PIPE:
        if GATE_TILES_PER_CORE != 1 or up_spill != PARTIAL_TILES:
            raise ValueError("the pipelined gate cores take one hidden tile each and the whole K in one block")
        workers, producers, rects = _gate_pipe_cores(mesh)
        t = 1
    else:
        # 5 x 4, not 10 x 2: a multicast needs one NoC rectangle and the harvested p150's contiguous virtual column
        # span is 7 wide; the runtime args depend only on the consumers' order (x-major).
        workers, producers, rect = _rectangle(mesh, GATE_COLUMNS, GATE_ROWS, rows_above=LOW_RANK_CORES)
        rects = [rect]
        t = LOW_RANK_TILES_PER_CORE
    inject_core, inject_local = divmod(INJECT_TILE, t)
    plain = [c for i, c in enumerate(producers) if i != inject_core]
    inject = [producers[inject_core]]
    w_set, p_set, all_set = _core_set(workers), _core_set(producers), _core_set(workers + producers)
    plain_set, inject_set = _core_set(plain), _core_set(inject)
    cbs = [
        fp.cb_descriptor(0, FP32, TILE_FP32, t * parts, p_set),
        fp.cb_descriptor(1, FP32, TILE_FP32, 1, p_set),
        fp.cb_descriptor(2, BF16, TILE_BF16, t, p_set),
        fp.cb_descriptor(16, BF16, TILE_BF16, t, p_set),
        fp.cb_descriptor(17, BF16, TILE_BF16, 1, inject_set),
        fp.cb_descriptor(8, BF16, TILE_BF16, PARTIAL_TILES, all_set),
        fp.cb_descriptor(9, w_dtype, w_bytes, BRANCHES * PARTIAL_TILES * GATE_TILES_PER_CORE, w_set),
        fp.cb_descriptor(10, BF16, TILE_BF16, BRANCHES * GATE_TILES_PER_CORE, w_set),
        fp.cb_descriptor(11, BF16, TILE_BF16, 1, w_set),
        fp.cb_descriptor(12, BF16, TILE_BF16, BRANCHES, w_set),
        fp.cb_descriptor(13, BF16, TILE_BF16, BRANCHES, w_set),
        fp.cb_descriptor(14, BF16, TILE_BF16, BRANCHES, w_set),
        fp.cb_descriptor(15, FP32, TILE_FP32, BRANCHES, w_set),
        fp.cb_descriptor(18, BF16, TILE_BF16, 1, w_set),
    ]
    reader = _reader(
        p_set,
        [(gathered_partials, 0)],
        [(CONST_ZERO, 1)],
        [
            (core, ([_stream(gathered_partials, t, parts, c * t, PARTIAL_TILES, 1, parts)], [0]))
            for c, core in enumerate(producers)
        ],
    )
    # The SFPU ops over the valid rows only (one tile row of <= 16 rows: the verify head); the define changes only
    # tile rows nothing reads (the block / injection padding rows).
    live_rows = fp.live_rows_defines(gathered_partials)
    lowrank_args = dict(lowrank_sum, defines=[*lowrank_sum.get("defines", ()), *live_rows])
    computes = [
        fp.compute_kernel(LOWRANK, plain_set, [t, parts, t, 16, 17], fp32_dest=True, **lowrank_args),
        fp.compute_kernel(LOWRANK, inject_set, [t, parts, inject_local, 16, 17], fp32_dest=True, **lowrank_args),
    ]
    if GATE_PIPE:
        senders = _hub_writers(mesh, producers, inject_core, rects, injection)
        gate_kernels = _gate_pipe_kernels(w_set, workers, normalized, up, block, n_tiles, w_fidelity, live_rows)
        semaphores = [fp.semaphore_descriptor(i, all_set) for i in (ROW_FLAG, HUB_SEM, GATE_HALF_SEM)]
    else:
        senders = [
            _mcast_writer(
                plain_set,
                [(core, (c * t, rect, (0, 1), (0, 0, 1, 1))) for c, core in enumerate(producers) if c != inject_core],
                src_cb=16,
                dst_cb=8,
                tiles=t,
                extra=(injection, NONE_CB),
            ),
            _mcast_writer(
                inject_set,
                [(producers[inject_core], (inject_core * t, rect, (0, 1), (1, 0, 1, 1)))],
                src_cb=16,
                dst_cb=8,
                tiles=t,
                extra=(injection, 17),
            ),
        ]
        gate_kernels = _gate_kernels(w_set, workers, normalized, up, block, n_tiles, up_spill, w_fidelity)
        semaphores = [fp.semaphore_descriptor(0, all_set)]
    meta = fp.program_meta(
        NAME,
        "low_rank_gate",
        outputs=((block, 3), (injection, None)),
    )
    fp.run_program(
        [gathered_partials, normalized, up, block, injection],
        fp.program_descriptor(
            [reader, *computes, *senders, *gate_kernels],
            cbs=cbs,
            semaphores=semaphores,
        ),
        meta=meta,
    )
    return block, injection


def _gate_pipe_cores(mesh):
    """The pipelined program's cores: the gate cores on logical [0, GATE_COLUMNS) x [0, GATE_ROWS) (one NoC
    rectangle, x-major order) and the PARTIAL_TILES one-tile low-rank producers on the two logical columns beside it
    (x 5..6 at the first model, six to a column);
    returns (gate cores, producers, [rectangle])."""

    grid = mesh.compute_with_storage_grid_size()
    if grid.x < GATE_COLUMNS + 2 or grid.y < max(GATE_ROWS, PARTIAL_TILES // 2):
        raise RuntimeError(f"compute grid {grid.x}x{grid.y} cannot hold the pipelined low_rank_gate's cores")
    workers, _, rect = _rectangle(mesh, GATE_COLUMNS, GATE_ROWS, rows_above=0)
    producers = [ttnn.CoreCoord(GATE_COLUMNS + p // 6, p % 6) for p in range(PARTIAL_TILES)]
    return workers, producers, [rect]


def _hub_writers(mesh, producers, inject_core, rects, injection):
    """The one-tile producers' writers (``lowrank_hub_writer.cpp``): producer p writes its tile to offset p of the hub
    core's (producer LOW_RANK_HUB) low-rank CB; the hub multicasts the row once and sets ROW_FLAG on the gate cores."""

    noc = noc_map(mesh)
    hub = producers[LOW_RANK_HUB]
    hub_xy = noc[(hub.x, hub.y)]
    groups = {}
    for p, core in enumerate(producers):
        role = (p == LOW_RANK_HUB, p == inject_core)
        groups.setdefault(role, []).append((p, core))
    kernels = []
    for (is_hub, is_inject), members in groups.items():
        kernels.append(
            fp.writer_kernel(
                LOWRANK_HUB_WRITER,
                _core_set([c for _, c in members]),
                [16, 8, PARTIAL_TILES, 17 if is_inject else NONE_CB, int(is_hub), HUB_SEM, ROW_FLAG]
                + [len(rects) if is_hub else 0]
                + fp.accessor_args(injection),
                [
                    (core, [p, injection.buffer_address(), *hub_xy, *[v for rect in rects for v in rect]])
                    for p, core in members
                ],
            )
        )
    return kernels


def _gate_kernels(w_set, workers, normalized, up, block, n_tiles, up_spill, fidelity=ttnn.MathFidelity.HiFi4):
    """low_rank_gate's gate cores as validated: the whole weight prefetched in one batch, then the four branches."""

    g = GATE_TILES_PER_CORE  # core j's hidden tiles j * g .. j * g + g - 1 (one at TP4 / TP2)
    repeat = [g, 1] if g > 1 else []  # GR_STREAM_REPEAT's (reps, rep_stride)
    receiver = _mcast_reader(
        w_set,
        [(normalized, 10), (up, 9)],
        [
            (
                core,
                [
                    _stream(normalized, 1, BRANCHES, j * g, HIDDEN_TILES, 0, BRANCHES) + repeat,
                    _stream(up, BRANCHES, PARTIAL_TILES, j * g, n_tiles, HIDDEN_TILES, UP_WEIGHT_BATCH) + repeat,
                ],
            )
            for j, core in enumerate(workers)
        ],
        recv_cb=8,
        recv_tiles=PARTIAL_TILES,
        senders=LOW_RANK_CORES,
        zero_cb=11,
        defines=GATE_READER_DEFINES,
    )
    gate_k = fp.compute_kernel(
        GATE,
        w_set,
        [PARTIAL_TILES, BRANCHES, 8, 9, 10, 11, 12, 13, 14, 18, up_spill, 15],
        fidelity=fidelity,  # only the up matmul multiplies on the FPU (sigmoid / product SFPU, branch sum FPU add)
        fp32_dest=True,
        unpack_to_dest_fp32=(10, 12, 13),
        defines=GATE_DEFINES,
    )
    writer = _writer(w_set, [(block, 18)], [(core, [(g, j * g, 1, 1)]) for j, core in enumerate(workers)])
    return [receiver, gate_k, writer]


def _gate_pipe_kernels(w_set, workers, normalized, up, block, n_tiles, fidelity=ttnn.MathFidelity.HiFi4, live_rows=()):
    """The pipelined gate cores (``GATE_PIPE``): per-branch weight pushes in a per-core rotated branch order, each
    column's K split over the two RISCs' NoCs (``GATE_K_SPLIT``), the low-rank row received on the writer RISC."""

    def stream_args(j):
        return [up.buffer_address(), j, n_tiles, HIDDEN_TILES, j % GATE_ROTATIONS]

    reader = fp.reader_kernel(
        GATE_PIPE_READER,
        w_set,
        [10, 9, GATE_K_TILES, BRANCHES, 11, GATE_K_SPLIT, GATE_HALF_SEM]
        + fp.accessor_args(normalized)
        + fp.accessor_args(up),
        [(core, [normalized.buffer_address(), j, HIDDEN_TILES, *stream_args(j)]) for j, core in enumerate(workers)],
    )
    writer = fp.writer_kernel(
        GATE_PIPE_WRITER,
        w_set,
        [8, PARTIAL_TILES, ROW_FLAG, 18, 9, GATE_K_TILES, BRANCHES, GATE_K_SPLIT, GATE_HALF_SEM]
        + fp.accessor_args(block)
        + fp.accessor_args(up),
        [(core, [block.buffer_address(), j, *stream_args(j)]) for j, core in enumerate(workers)],
    )
    compute = fp.compute_kernel(
        GATE_PIPE_COMPUTE,
        w_set,
        [PARTIAL_TILES, BRANCHES, 8, 9, 10, 11, 12, 13, 14, 18, 15, GATE_K_TILES],
        [(core, [j % GATE_ROTATIONS]) for j, core in enumerate(workers)],
        fidelity=fidelity,  # only the up matmul multiplies on the FPU
        fp32_dest=True,
        unpack_to_dest_fp32=(10, 12, 13),
        defines=live_rows,
    )
    return [reader, compute, writer]


def chain_spills(module) -> tuple[int, int]:
    """The K-block spills of the down+inject and up stages: TP4's validated ``(DOWN_SPILL, UP_SPILL)`` (the module's
    linears' ``in0_block_w``); off TP4 none (the whole K in one block: the chain's exact fp32 partial reload)."""

    if TP_SIZE == 4:
        spills = (int(module.down_inject_program_config.in0_block_w), int(module.up_program_config.in0_block_w))
        if spills != (DOWN_SPILL, UP_SPILL):
            raise RuntimeError(
                f"GR read at TP4 was validated with spills {(DOWN_SPILL, UP_SPILL)}, the chain has {spills}"
            )
        return spills
    return FLAT_TILES, PARTIAL_TILES


def gr_read_fused(module, residual, *, read_front=None):
    """The model-level read: the fused programs around the chain's two collectives; returns (block input, state).

    ``read_front(residual, gamma_rows, down_inject)``, if given, replaces everything before ``low_rank_gate`` and
    returns ``(normalized, gathered_partials)``."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TensorPlacement
    from models.demos.blackhole.qwen38_flash_next.ttnn.gr import Qwen38TTNNGatedResidualState

    rows = residual_rows(residual)
    module.mesh_contract.validate_tensor(residual, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
    down_spill, up_spill = chain_spills(module)
    gamma_rows = module.weights.norm_scale_rows
    if gamma_rows is None:
        raise RuntimeError("the fused GR read needs weights.norm_scale_rows (gamma/4 repeated over the tile rows)")
    if read_front is not None:
        normalized, gathered_partials = read_front(residual, gamma_rows, module.weights.down_inject)
    else:
        stats_local = stats(residual)
        if TP_SIZE == 1:
            gathered_stats = stats_local  # one device: its statistics are the global ones (no collective)
        else:
            gathered_stats = ttnn.all_gather(
                stats_local, dim=3, cluster_axis=TP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            ttnn.deallocate(stats_local)
        module.mesh_contract.validate_tensor(gathered_stats, placement=TensorPlacement.REPLICATED)
        normalized, partial = normalize_down(
            residual, gathered_stats, gamma_rows, module.weights.down_inject, down_spill=down_spill
        )
        ttnn.deallocate(gathered_stats)
        module._mark_partial(partial, (1, 1, rows, PARTIAL_WIDTH))
        if TP_SIZE == 1:
            gathered_partials = partial  # one device: its partial is the sum ([1, 1, rows, 384] = [TP, ...])
        elif module.collective_topology != ttnn.Topology.Linear or module.tt_ccl is None:
            raise RuntimeError("GR partial gather requires the Linear topology and the TT-CCL manager")
        else:
            gathered_partials = ttnn.experimental.all_gather_async(
                partial,
                persistent_output_buffer=None,
                dim=0,
                multi_device_global_semaphore=module.tt_ccl.get_and_cycle_ag_semaphore_handles(TP_AXIS),
                num_links=module.tt_ccl.get_num_links(TP_AXIS),
                cluster_axis=TP_AXIS,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                topology=ttnn.Topology.Linear,
                barrier_semaphore=module.tt_ccl.get_and_cycle_barrier_semaphore_handle(TP_AXIS),
                chunks_per_sync=1,
                num_workers_per_link=1,
                num_buffers_per_channel=2,
            )
            ttnn.deallocate(partial)
    block, injection = low_rank_gate(gathered_partials, normalized, module.weights.up, up_spill=up_spill)
    ttnn.deallocate(gathered_partials)
    ttnn.deallocate(normalized)
    module.mesh_contract.validate_tensor(block, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
    module.mesh_contract.validate_tensor(injection, placement=TensorPlacement.REPLICATED)
    return block, Qwen38TTNNGatedResidualState(residual=residual, injection=injection)


def gr_read_composed(module, residual):
    """The chain as written in ttnn/gr.py (the class method, whatever the instance resolved to)."""

    return type(module).read(module, residual)


register(
    FusedKernel(
        name=NAME,
        replaces="the GR read chain: FillPad, rms_norm_pre/post_all_gather, gamma multiply, down+inject linear, "
        "to_memory_config x2, fast_reduce_nc x2, typecast, slice, silu, up linear, sigmoid, gate multiply, "
        "2*sigmoid (18 programs per read, 96 reads per step; the two collectives stay)",
        tolerance=BITWISE,
        fused=gr_read_fused,
        composed=gr_read_composed,
        gate=None,  # needs the TP4 collectives; checked by the single-chip four-slice replica and the model gate
    )
)
