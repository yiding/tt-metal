# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``moe_grouped``: the prefill routed experts of a row group as a grouped GEMM over the expert-sorted rows.

Replaces moe_compute on the prefill path (moe_compute itself is untouched and keeps decode / verify). Three steps:

1. dispatch: the row group's owned (token, slot) pairs sorted by local expert (token order inside an expert), each
   expert's rows starting at a row tile; the x rows gathered and tilized in that order (``x_sorted``); the
   (token, slot) -> sorted row map; per grid column a job list (expert, first row tile, rows);
2. ``grouped_gemm`` (this module's program): each grid column of ``COLUMN_CORES`` cores (10 at the first model, 8 at
   the second) computes one expert at a time over all of
   its row tiles, so every expert's BF4 weights (moe_compute's ring layout, read in place) are read once per row group;
   gate/up, moe_compute's activation, down: each output row bit for bit moe_compute's;
3. combine: moe_slab_reduce's MAC chain over the sorted rows.

Kernels: ``kernels/gemm_{reader,compute,writer}.cpp``; the per-core weight slices come from ``layout.core_plan``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch

import ttnn

from .. import program as fp
from . import layout
from models.demos.blackhole.qwen38_flash_next.config import DIMS

NAME = "moe_grouped"
SITE = "ttnn/fused/moe_grouped core plan"
HIDDEN = DIMS.hidden_size
INTERMEDIATE = DIMS.expert_intermediate_size
TOP_K = DIMS.top_k
HIDDEN_TILES = HIDDEN // fp.TILE
INTER_TILES = INTERMEDIATE // fp.TILE
COLUMN_CORES = layout.COLUMN_CORES
W01_CORE_TILES = layout.GATE_UP_CORE_WIDTH * HIDDEN_TILES  # per core per expert: 4 tiles per K row x 80 K rows
W2_CORE_TILES = layout.DOWN_CORE_WIDTH * INTER_TILES  # 8 output tiles x 20 K rows
ACT_TILES = 2
OUT_TILES = 8
BF4_TILE = fp.TILE_BYTES[ttnn.bfloat4_b]
BF16_TILE = fp.TILE_BYTES[ttnn.bfloat16]
MAX_JOBS = 256  # local experts per device at TP2
SCHED_WORDS = 784  # 2 + 3 * MAX_JOBS, rounded to a 64-byte page
SCHED_PAGE_BYTES = SCHED_WORDS * 4
SILU = 0  # MoEActivationFunction::SILU
KERNELS = {name: fp.kernel_source(NAME, f"gemm_{name}.cpp") for name in ("reader", "compute", "writer")}
U32 = ttnn.uint32

# (name, index, dtype, page bytes, pages)
GEMM_CBS = (
    ("cb_x", 0, ttnn.bfloat16, BF16_TILE, 2 * HIDDEN_TILES),
    ("cb_w01", 1, ttnn.bfloat4_b, BF4_TILE, 2 * W01_CORE_TILES),
    ("cb_w2", 2, ttnn.bfloat4_b, BF4_TILE, 2 * W2_CORE_TILES),
    ("cb_inter", 3, ttnn.bfloat16, BF16_TILE, 2 * INTER_TILES),
    ("cb_ctl", 4, U32, SCHED_PAGE_BYTES, 1),
    ("cb_wctl", 5, U32, SCHED_PAGE_BYTES, 1),
    ("cb_stage", 6, U32, fp.TILE * OUT_TILES * 64, 1),
    ("cb_xstage", 7, U32, 2 * fp.TILE * (HIDDEN_TILES // COLUMN_CORES) * 64 + 64 * 128, 1),
    # T10 x_tilize: the gathered ROW_MAJOR x piece (two row tiles) and its tiles from the compute
    ("cb_xrm", 8, ttnn.bfloat16, BF16_TILE, 2 * (HIDDEN_TILES // COLUMN_CORES)),
    ("cb_xt", 18, ttnn.bfloat16, BF16_TILE, 2 * (HIDDEN_TILES // COLUMN_CORES)),
    # ... and the whole token rows a core gathers (rows c, c + 10, ... of two row tiles)
    ("cb_xrows", 9, U32, 2 * -(-fp.TILE // COLUMN_CORES) * HIDDEN * 2, 1),
    ("cb_act", 16, ttnn.bfloat16, BF16_TILE, 2 * ACT_TILES),
    ("cb_out", 17, ttnn.bfloat16, BF16_TILE, 2 * OUT_TILES),
)
SEMAPHORES = ("sem_x_free", "sem_x_landed", "sem_inter_free", "sem_inter_landed", "sem_xrm_free", "sem_rows_landed")


# ---------------------------------------------------------------- dispatch (host form)


@dataclass
class HostDispatch:
    """The dispatch of one row group on the host: what the device dispatch program computes."""

    rows: int
    local_experts: int
    counts: np.ndarray  # [local_experts] owned rows per expert
    first_row_tile: np.ndarray  # [local_experts]
    row_tiles: int  # total
    sorted_token: np.ndarray  # [row_tiles * 32] token of each sorted row (-1: pad)
    row_map: np.ndarray  # [rows, top_k] sorted row of an owned (token, slot), else -1
    schedule: np.ndarray  # [columns, SCHED_WORDS] uint32 job lists
    columns: int


def column_cost(row_tiles: int) -> float:
    """Relative time of one job: its row tiles plus the expert's weight load (about 3 row tiles of compute)."""

    return row_tiles + 3.0


def host_dispatch(indices, *, first_expert: int, local_experts: int, columns: int) -> HostDispatch:
    """``indices`` [rows, top_k] global expert ids; this device owns ``[first_expert, first_expert + local_experts)``."""

    idx = np.asarray(indices, dtype=np.int64)
    rows, top_k = idx.shape
    local = idx - first_expert
    owned = (local >= 0) & (local < local_experts)
    counts = np.bincount(local[owned], minlength=local_experts).astype(np.int64)
    tiles = (counts + 31) // 32
    first = np.concatenate([[0], np.cumsum(tiles)[:-1]]).astype(np.int64)
    total = int(tiles.sum())
    sorted_token = np.full(total * 32, -1, dtype=np.int64)
    row_map = np.full((rows, top_k), -1, dtype=np.int64)
    fill = first * 32
    tok, slot = np.nonzero(owned)  # token-major, so token order within an expert
    for t, k in zip(tok.tolist(), slot.tolist()):
        e = int(local[t, k])
        s = int(fill[e])
        fill[e] += 1
        sorted_token[s] = t
        row_map[t, k] = s
    # longest-processing-time deal of the active experts over the grid columns
    loads = [0.0] * columns
    jobs: list[list[int]] = [[] for _ in range(columns)]
    for e in sorted(np.nonzero(counts)[0].tolist(), key=lambda e: (-int(tiles[e]), e)):
        c = min(range(columns), key=lambda c: (loads[c], c))
        jobs[c].append(e)
        loads[c] += column_cost(int(tiles[e]))
    schedule = np.zeros((columns, SCHED_WORDS), dtype=np.uint32)
    for c, es in enumerate(jobs):
        es.sort()
        schedule[c, 0] = len(es)
        schedule[c, 1] = int(sum(int(tiles[e]) for e in es))
        for j, e in enumerate(es):
            schedule[c, 2 + 3 * j : 5 + 3 * j] = (e, int(first[e]), int(counts[e]))
    return HostDispatch(rows, local_experts, counts, first, total, sorted_token, row_map, schedule, columns)


# ---------------------------------------------------------------- dispatch geometry and passes

DISPATCH_CORES = 110  # at most; the row group is cut into chunks of whole row tiles, one per core
CAPACITY_FACTOR = 6  # sorted-rows capacity: about CAPACITY_FACTOR x the row group's rows (real routing: ~4.8 at 16k)


@dataclass(frozen=True)
class Geometry:
    rows: int
    local_experts: int
    columns: int
    chunk: int  # tokens per dispatch core, whole row tiles
    cores: int  # dispatch cores (chunks)
    cap_tiles: int  # sorted-rows capacity in row tiles
    max_passes: int  # GEMM / combine passes enqueued; the dispatch's plan never needs more

    @property
    def cap_rows(self) -> int:
        return self.cap_tiles * 32

    @property
    def list_page_bytes(self) -> int:
        return -(-self.chunk * TOP_K * 4 // 64) * 64


def geometry(rows: int, *, local_experts: int, columns: int, cap_rows: int | None = None, cores: int = DISPATCH_CORES):
    """The dispatch geometry of a row group. A pass is planned on the bound ``ceil(owned / 32) + local_experts`` of its
    row tiles; ``n`` tokens own at most ``10 n`` pairs, so a closed pass holds at least ``m`` chunks and
    ``max_passes`` passes cover any routing."""
    if rows % 32:
        raise ValueError(f"moe_grouped row groups are whole row tiles, got {rows} rows")
    chunk = 32 * -(-rows // (32 * cores))
    n = -(-rows // chunk)
    # about CAPACITY_FACTOR x rows, plus one pad row tile per expert (the pass plan's bound counts them)
    cap_tiles = -(-CAPACITY_FACTOR * rows // 32) + local_experts if cap_rows is None else -(-cap_rows // 32)
    m = (cap_tiles - local_experts) * 32 // (TOP_K * chunk)
    if m < 1:
        raise ValueError(f"capacity {cap_tiles} row tiles cannot hold one {chunk}-token chunk")
    return Geometry(rows, local_experts, columns, chunk, n, cap_tiles, -(-n // m))


@dataclass
class HostPasses:
    """The device dispatch's outputs, computed on the host."""

    starts: list  # chunk index of each pass, plus the end
    row_map: np.ndarray  # [rows, MAP_WORDS] uint32, pass-local sorted rows
    sorted_tokens: np.ndarray  # [max_passes * cap_tiles, 32] uint32 (only each pass's row tiles are defined)
    schedule: np.ndarray  # [max_passes * columns, SCHED_WORDS] uint32
    passes: np.ndarray  # [max_passes, 16] uint32: first row, end row
    row_tiles: list  # per real pass


def host_dispatch_passes(indices, owner, geo: Geometry) -> HostPasses:
    """``indices`` [rows, top_k] global expert ids, ``owner`` [512] (nonzero: this device's experts, ascending = local
    0..)."""

    idx = np.asarray(indices, dtype=np.int64)
    owned_ids = np.nonzero(np.asarray(owner))[0][: geo.local_experts]
    local = np.full(max(512, int(idx.max()) + 1), -1, dtype=np.int64)
    local[owned_ids] = np.arange(len(owned_ids))
    loc = local[idx]
    hist = np.zeros((geo.cores, geo.local_experts), dtype=np.int64)
    for j in range(geo.cores):
        part = loc[j * geo.chunk : (j + 1) * geo.chunk]
        hist[j] = np.bincount(part[part >= 0], minlength=geo.local_experts)
    totals = hist.sum(1)
    starts, owned = [0], 0
    for j in range(geo.cores):
        t = int(totals[j])
        if j > starts[-1] and -(-(owned + t) // 32) + geo.local_experts > geo.cap_tiles and len(starts) < geo.max_passes:
            starts.append(j)
            owned = t
        else:
            owned += t
    starts.append(geo.cores)
    row_map = np.full((geo.rows, MAP_WORDS), UNOWNED, dtype=np.uint32)
    sorted_tokens = np.full((geo.max_passes * geo.cap_tiles, 32), UNOWNED, dtype=np.uint32)
    schedule = np.zeros((geo.max_passes * geo.columns, SCHED_WORDS), dtype=np.uint32)
    passes = np.zeros((geo.max_passes, 16), dtype=np.uint32)
    row_tiles = []
    for k in range(len(starts) - 1):
        t0, t1 = starts[k] * geo.chunk, min(starts[k + 1] * geo.chunk, geo.rows)
        passes[k, :2] = (t0, t1)
        sub = np.where(loc[t0:t1] >= 0, loc[t0:t1], -1)
        hd = host_dispatch(sub, first_expert=0, local_experts=geo.local_experts, columns=geo.columns)
        if hd.row_tiles > geo.cap_tiles:
            raise AssertionError(f"pass {k} needs {hd.row_tiles} row tiles > capacity {geo.cap_tiles}")
        row_tiles.append(hd.row_tiles)
        rm = hd.row_map
        row_map[t0:t1, :TOP_K] = np.where(rm >= 0, rm, UNOWNED).astype(np.uint32)
        st = hd.sorted_token.reshape(-1, 32)
        sorted_tokens[k * geo.cap_tiles : k * geo.cap_tiles + len(st)] = np.where(st >= 0, st + t0, UNOWNED)
        schedule[k * geo.columns : (k + 1) * geo.columns] = hd.schedule
    return HostPasses(starts, row_map, sorted_tokens, schedule, passes, row_tiles)


# ---------------------------------------------------------------- grouped GEMM program


def _banks(tensor) -> list[int]:
    """DRAM bank of each ring position of a moe_compute weight tensor (its shard grid, in order)."""

    grid = tensor.memory_config().shard_spec.grid
    banks = [int(r.start.x) for r in grid.ranges()]
    if len(banks) != layout.RING:
        raise ValueError(f"expected {layout.RING} DRAM shards, got {banks}")
    return banks


def _column_ys(mesh, column: int, cores: int) -> tuple[int, list[int]]:
    coords = [mesh.worker_core_from_logical_core(ttnn.CoreCoord(column, y)) for y in range(cores)]
    xs = {c.x for c in coords}
    ys = [c.y for c in coords]
    if len(xs) != 1 or ys != list(range(ys[0], ys[0] + cores)):
        raise ValueError(f"grid column {column} is not one NoC column of consecutive rows: {coords}")
    return coords[0].x, ys


def _weight_runs(groups, tiles_attr: str) -> list[int]:
    words, dst = [], 0
    for g in groups:
        for run in g.runs:
            words += [run.pos, run.start, run.count, dst]
            dst += run.count
    return [len(words) // 4] + words


def grouped_gemm_program(
    hidden_rm, sorted_tokens, schedule, out_sorted, w01_slots, w2_slots, *, slot_width: int, pass_index: int = 0,
    cap_tiles: int = 0
):
    mesh = hidden_rm.device()
    grid = mesh.compute_with_storage_grid_size()
    if grid.y < COLUMN_CORES:
        raise ValueError(f"moe_grouped needs grid columns of {COLUMN_CORES} cores, got {grid.x}x{grid.y}")
    columns = grid.x
    # one expert per grid column of COLUMN_CORES cores (rows 0..COLUMN_CORES - 1: the whole 10-row column at the
    # first model, 8 of its rows at the second)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(columns - 1, COLUMN_CORES - 1))])
    w01_run_tiles, w2_run_tiles = layout.run_tiles()
    plans = layout.core_plan()
    w01_addr = [t.buffer_address() for t in w01_slots] + [0] * (2 - len(w01_slots))
    w2_addr = [t.buffer_address() for t in w2_slots] + [0] * (2 - len(w2_slots))
    w01_banks, w2_banks = _banks(w01_slots[0]), _banks(w2_slots[0])
    named = [(name, index) for name, index, *_ in GEMM_CBS] + [
        (name, i) for i, name in enumerate(SEMAPHORES)
    ] + [
        ("column_cores", COLUMN_CORES),
        ("hidden_tiles", HIDDEN_TILES),
        ("intermediate_tiles", INTER_TILES),
        ("w01_tiles", W01_CORE_TILES),
        ("w2_tiles", W2_CORE_TILES),
        ("w01_expert_tiles", w01_run_tiles),
        ("w2_expert_tiles", w2_run_tiles),
        ("sched_page_bytes", SCHED_PAGE_BYTES),
        ("ring", layout.RING),
        ("act_tiles", ACT_TILES),
        ("out_tiles", OUT_TILES),
        ("hidden", HIDDEN),
        ("activation_function", SILU),
        ("activation_limit_bits", 0),
        # debug timing ablation bits (0 in use): 1 x gather, 2 row writes, 4 gate/up matmuls, 8 down matmuls,
        # 16 weight loads, 32 inter exchange
        ("ablate", int(os.environ.get("MG_ABLATE", "0"))),
        # debug: per-phase wall-clock laps of the reader / writer, DPRINTed at the end (needs TT_METAL_DPRINT_CORES)
        ("timing", int(os.environ.get("MG_TIMING", "0"))),
        ("weight_chunk", int(os.environ.get("MG_WCHUNK", "96"))),  # BF4 tiles of weight reads issued per row tile
        # T10 (debug switches, 1 in use): t10 = the packer untilizes the down output (pack_untilize_dest; 0: the
        # writer RISC), x_tilize = the unpacker tilizes the gathered x piece (tilize_block; 0: the reader RISC)
        ("t10", int(os.environ.get("MG_T10", "1"))),
        ("x_tilize", int(os.environ.get("MG_XTILIZE", "1"))),
    ]
    reader_args, writer_args, compute_args = [], [], []
    for n in range(columns):
        noc_x, ys = _column_ys(mesh, n, COLUMN_CORES)
        for c in range(COLUMN_CORES):
            core = ttnn.CoreCoord(n, c)
            plan = plans[c]
            reader_args.append(
                (
                    core,
                    [hidden_rm.buffer_address(), schedule.buffer_address(), sorted_tokens.buffer_address()]
                    + [pass_index * columns + n, pass_index * cap_tiles, c, noc_x, *ys]
                    + [slot_width]
                    + w01_addr
                    + w2_addr
                    + w01_banks
                    + w2_banks
                    + _weight_runs(plan.gate_up, "gate_up")
                    + _weight_runs(plan.down, "down"),
                )
            )
            writer_args.append(
                (
                    core,
                    [out_sorted.buffer_address(), schedule.buffer_address(), pass_index * columns + n, noc_x, *ys]
                    + list(plan.activated_columns)
                    + [len(plan.down)]
                    + [v for g in plan.down for v in (g.width, g.first_out_tile)],
                )
            )
            words = [len(plan.gate_up)]
            first = 0
            for g in plan.gate_up:
                words += [g.width, first]
                first += g.width * HIDDEN_TILES
            words.append(len(plan.down))
            first = 0
            for g in plan.down:
                words += [g.width, first, *g.korder]
                first += g.width * INTER_TILES
            compute_args.append((core, words))
    reader = fp.reader_kernel(
        KERNELS["reader"],
        cores,
        [*fp.accessor_args(hidden_rm), *fp.accessor_args(schedule), *fp.accessor_args(sorted_tokens)],
        reader_args,
        named=named,
    )
    writer = fp.writer_kernel(
        KERNELS["writer"], cores, [*fp.accessor_args(out_sorted), *fp.accessor_args(schedule)], writer_args, named=named
    )
    compute = fp.compute_kernel(
        KERNELS["compute"],
        cores,
        [],
        compute_args,
        named=named,
        fidelity=ttnn.MathFidelity.LoFi,
        fp32_dest=True,
        approx=True,
    )
    cbs = [fp.cb_descriptor(index, dtype, page, pages, cores) for _n, index, dtype, page, pages in GEMM_CBS]
    sems = [fp.semaphore_descriptor(i, cores, 0) for i in range(len(SEMAPHORES))]
    return fp.program_descriptor([reader, writer, compute], cbs=cbs, semaphores=sems)


def grouped_gemm(
    hidden_rm, sorted_tokens, schedule, out_sorted, w01_slots, w2_slots, *, slot_width: int, pass_index: int = 0,
    cap_tiles: int = 0
):
    """Expert rows of the row group into ``out_sorted`` (ROW_MAJOR bf16 ``[1, 1, C, 2560]``, sorted row s at page s,
    real rows only). ``hidden_rm`` the row group's ROW_MAJOR bf16 ``[1, 1, rows, 2560]`` x (moe_compute's sparse
    input bytes), ``sorted_tokens`` uint32 ``[1, 1, C / 32, 32]`` the token of each sorted row (``UNOWNED``: pad),
    ``schedule`` uint32 ``[1, 1, columns, SCHED_WORDS]`` job lists, ``w01_slots`` / ``w2_slots`` moe_compute's prepared
    BF4 weights (one or two slots of ``slot_width`` experts; a job's expert index counts across slots)."""

    n01, n2 = len(w01_slots), len(w2_slots)
    tensors = (hidden_rm, sorted_tokens, schedule, *w01_slots, *w2_slots, out_sorted)
    key = ("moe_grouped.grouped_gemm", slot_width, cap_tiles, n01, n2, _env_key())
    key += (tuple(_banks(w01_slots[0])), tuple(_banks(w2_slots[0])), *(fp.tensor_key(t) for t in tensors))

    def build(hidden_rm, sorted_tokens, schedule, *rest):
        w01, w2, out_sorted, pass_index = rest[:n01], rest[n01 : n01 + n2], rest[n01 + n2], rest[n01 + n2 + 1]
        return grouped_gemm_program(
            hidden_rm, sorted_tokens, schedule, out_sorted, w01, w2, slot_width=slot_width, pass_index=pass_index,
            cap_tiles=cap_tiles,
        )

    return fp.launch(key, build, tensors, (int(pass_index),))


def _env_key() -> tuple:
    """The debug switches the programs read from the environment (named compile-time args)."""

    get = os.environ.get
    return get("MG_ABLATE", "0"), get("MG_TIMING", "0"), get("MG_WCHUNK", "96"), get("MG_T10", "1"), get("MG_XTILIZE", "1")


# ---------------------------------------------------------------- combine (moe_slab_reduce's chain over sorted rows)

MAP_WORDS = 16  # u32 per row map page: the top_k sorted rows of a token row (0xFFFFFFFF: not owned), 64-byte pages
UNOWNED = 0xFFFFFFFF


COMBINE_CBS = (
    ("cb_ctl", 5, U32, 64, 1),  # the reader's unit count for the compute
    ("cb_wpass", 6, U32, 64, 1),  # the writer's pass table landing page
)
# T10 epilogue (has_shared): the shared partial's band, the broadcast sigmoid, the MAC's routed and the gated tiles
SHARED_CBS = (
    ("cb_shared", 7, ttnn.bfloat16, BF16_TILE, 16),
    ("cb_sig", 8, ttnn.bfloat16, BF16_TILE, 2),
    ("cb_routed", 9, ttnn.bfloat16, BF16_TILE, 8),
    ("cb_gated", 10, ttnn.bfloat16, BF16_TILE, 8),
)


def _route_tiled(scores) -> int:
    """1: ``scores`` is the router's bf16 TILE ``[1, 1, rows, 10]`` (read in place), 0: its ROW_MAJOR copy."""

    return int(scores.layout == ttnn.TILE_LAYOUT)


def combine_program(sorted_rows, scores, row_map, passes, out, shared=None, sig=None, *, rows: int, pass_index: int):
    from .. import moe_slab_reduce as sr

    mesh = sorted_rows.device()
    grid = mesh.compute_with_storage_grid_size()
    ncores = min(grid.x * grid.y, rows // fp.TILE * sr.BANDS)
    work = [fp.CoreWork(ttnn.CoreCoord(i // grid.y, i % grid.y), i, 1) for i in range(ncores)]
    cores = fp.core_rectangle(work, mesh)
    has_shared = shared is not None
    # cb_route: scores rows (or the score tile), the map rows, then (has_shared) the row tile's sigmoid tile
    cb_specs = [
        (c if c[0] != "cb_route" else (c[0], c[1], c[2], c[3], 3)) for c in sr.CBS if c[0] != "cb_owner"
    ] + list(COMBINE_CBS)
    named = [(name, index) for name, index, *_ in cb_specs] + [(name, index) for name, index, *_ in SHARED_CBS] + [
        ("top_k", sr.TOP_K),
        ("band", sr.BAND),
        ("bands", sr.BANDS),
        ("rows", rows),
        ("map_words", MAP_WORDS),
        ("route_tiled", _route_tiled(scores)),
        ("has_shared", int(has_shared)),
    ]
    if has_shared:
        cb_specs += list(SHARED_CBS)
    cbs = [fp.cb_descriptor(index, dtype, page, pages, cores) for _n, index, dtype, page, pages in cb_specs]
    # without the epilogue the shared / sigmoid accessors are placeholders (the scores'), never read
    extra = (shared, sig) if has_shared else (scores, scores)
    reader = fp.reader_kernel(
        fp.kernel_source(NAME, "combine_reader.cpp"),
        cores,
        [
            *fp.accessor_args(sorted_rows),
            *fp.accessor_args(scores),
            *fp.accessor_args(row_map),
            *fp.accessor_args(passes),
            *fp.accessor_args(extra[0]),
            *fp.accessor_args(extra[1]),
        ],
        [
            (
                w.core,
                [sorted_rows.buffer_address(), scores.buffer_address(), row_map.buffer_address()]
                + [passes.buffer_address(), pass_index, w.start, ncores]
                + ([shared.buffer_address(), sig.buffer_address()] if has_shared else [0, 0]),
            )
            for w in work
        ],
        named=named,
    )
    writer = fp.writer_kernel(
        fp.kernel_source(NAME, "combine_writer.cpp"),
        cores,
        [*fp.accessor_args(out), *fp.accessor_args(passes)],
        [(w.core, [out.buffer_address(), passes.buffer_address(), pass_index, w.start, ncores]) for w in work],
        named=named,
    )
    compute = fp.compute_kernel(
        fp.kernel_source(NAME, "combine_compute.cpp"),
        cores,
        [],
        [(w.core, []) for w in work],
        named=named,
        fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest=True,
    )
    return fp.program_descriptor([reader, writer, compute], cbs=cbs)


def combine(sorted_rows, scores, row_map, passes, out, *, pass_index: int = 0, shared=None, sig=None):
    """Pass ``pass_index`` of the routed local partial into ``out`` (``[1, 1, rows, 2560]`` bf16 TILE; the pass's rows
    only): moe_slab_reduce's score-weighted MAC chain (slot order 0..9, HiFi4, fp32 DEST) over the owned slots, each
    read from ``sorted_rows`` (ROW_MAJOR bf16 ``[1, 1, C, 2560]``) at ``row_map`` (uint32 ``[1, 1, rows, MAP_WORDS]``,
    ``UNOWNED`` for the other device's slots). ``scores`` as moe_slab_reduce's: ``[1, 1, rows, 10]`` bf16 ROW_MAJOR.
    ``passes`` uint32 ``[1, 1, max_passes, 16]``: page k = (first row, end row) of pass k. ``scores`` may also be
    the router's bf16 TILE ``[1, 1, rows, 10]`` (read in place, the same values).

    T10: with ``shared`` (the ungated shared-expert partial, bf16 TILE ``[1, 1, rows, 2560]``) and ``sig`` (its
    sigmoid gate, bf16 TILE ``[1, 1, rows, 1]``), ``out`` is moe_post's epilogue: ``routed + shared * sig`` with the
    row group's ``ttnn.mul`` / ``ttnn.add`` arithmetic (the local sum ``forward_rows`` reduce-scatters)."""

    rows = int(scores.shape[-2])
    if (shared is None) != (sig is None):
        raise ValueError("the combine epilogue takes both the shared partial and its sigmoid")
    tensors = (sorted_rows, scores, row_map, passes, out) + ((shared, sig) if shared is not None else ())
    key = ("moe_grouped.combine", rows, shared is not None, *(fp.tensor_key(t) for t in tensors))

    def build(*args):
        *ts, pass_index = args
        return combine_program(*ts, rows=rows, pass_index=pass_index)

    return fp.launch(key, build, tensors, (int(pass_index),))


# ---------------------------------------------------------------- device dispatch

DISPATCH_KERNELS = {name: fp.kernel_source(NAME, f"dispatch_{name}.cpp") for name in ("count", "expert", "map")}
EXPERTS = DIMS.num_experts


def _dispatch_cores(geo: Geometry, mesh):
    grid = mesh.compute_with_storage_grid_size()
    work = [fp.CoreWork(ttnn.CoreCoord(i // grid.y, i % grid.y), i, 1) for i in range(geo.cores)]
    return work, fp.core_rectangle(work, mesh)


def _scratch_cb(bytes_: int, cores):
    bytes_ = -(-bytes_ // 64) * 64
    return fp.cb_descriptor(0, U32, bytes_, 1, cores)


def _hist_page_bytes(geo: Geometry) -> int:
    return geo.local_experts * 8 + 64


def _expert_page_bytes(geo: Geometry) -> int:
    return -(-(2 * geo.cores + 1) * 4 // 64) * 64


def _timing():
    return ("timing", int(os.environ.get("MG_TIMING", "0")))


def dispatch_count_program(routing_rm, owner, hist, lists, geo: Geometry):
    mesh = routing_rm.device()
    work, cores = _dispatch_cores(geo, mesh)
    tiled = _route_tiled(routing_rm)
    index_bytes = 4 if routing_rm.dtype in (ttnn.uint32, ttnn.int32) else 2
    if not tiled and index_bytes != 2:
        raise ValueError(f"ROW_MAJOR routing indices must be uint16, got {routing_rm.dtype}")
    route_bytes = geo.chunk * 32 * index_bytes if tiled else geo.chunk * 64  # whole tiles / 64-byte rows
    scratch = EXPERTS * 4 + _hist_page_bytes(geo) + geo.local_experts * 4 + geo.list_page_bytes + route_bytes
    named = [
        ("route_tiled", tiled),
        ("index_bytes", index_bytes),
        ("cb_scratch", 0),
        ("top_k", TOP_K),
        ("experts", EXPERTS),
        ("local_experts", geo.local_experts),
        ("chunk", geo.chunk),
        ("list_page_bytes", geo.list_page_bytes),
        _timing(),
    ]
    args = []
    for w in work:
        t0 = w.start * geo.chunk
        n = max(0, min(geo.chunk, geo.rows - t0))
        args.append(
            (
                w.core,
                [routing_rm.buffer_address(), owner.buffer_address(), hist.buffer_address(), lists.buffer_address()]
                + [w.start, t0, n],
            )
        )
    reader = fp.reader_kernel(
        DISPATCH_KERNELS["count"],
        cores,
        [*fp.accessor_args(routing_rm), *fp.accessor_args(owner), *fp.accessor_args(hist), *fp.accessor_args(lists)],
        args,
        named=named,
    )
    return fp.program_descriptor([reader], cbs=[_scratch_cb(scratch, cores)])


def dispatch_expert_program(hist, expert_pages, geo: Geometry):
    mesh = hist.device()
    work, cores = _dispatch_cores(geo, mesh)
    named = [("cb_scratch", 0), ("local_experts", geo.local_experts), ("cores", geo.cores)]
    reader = fp.reader_kernel(
        DISPATCH_KERNELS["expert"],
        cores,
        [*fp.accessor_args(hist), *fp.accessor_args(expert_pages)],
        [(w.core, [hist.buffer_address(), expert_pages.buffer_address(), w.start]) for w in work],
        named=named,
    )
    return fp.program_descriptor([reader], cbs=[_scratch_cb(2 * geo.cores * 64 + _expert_page_bytes(geo), cores)])


def dispatch_map_program(hist, expert_pages, lists, row_map, sorted_tokens, schedule, passes, geo: Geometry):
    mesh = hist.device()
    work, cores = _dispatch_cores(geo, mesh)
    pad = lambda b: -(-b // 64) * 64  # noqa: E731
    le = geo.local_experts
    max_expert_tiles = -(-geo.rows // 32)
    scratch = sum(
        pad(b)
        for b in (
            3 * le * 64, geo.cores * 64, _hist_page_bytes(geo), geo.list_page_bytes, *(le * 4,) * 5,
            (max_expert_tiles + 2) * 4, _expert_page_bytes(geo), geo.chunk * MAP_WORDS * 4, SCHED_PAGE_BYTES, 64,
            max_expert_tiles * 128, geo.rows * 4 + geo.cores * 128 + 64,
        )
    )
    named = [
        ("cb_scratch", 0),
        ("local_experts", le),
        ("chunk", geo.chunk),
        ("cores", geo.cores),
        ("rows", geo.rows),
        ("list_page_bytes", geo.list_page_bytes),
        ("cap_tiles", geo.cap_tiles),
        ("max_passes", geo.max_passes),
        ("columns", geo.columns),
        ("sched_words", SCHED_WORDS),
        ("map_words", MAP_WORDS),
        _timing(),
    ]
    tensors = (hist, expert_pages, lists, row_map, sorted_tokens, schedule, passes)
    reader = fp.reader_kernel(
        DISPATCH_KERNELS["map"],
        cores,
        [v for t in tensors for v in fp.accessor_args(t)],
        [(w.core, [t.buffer_address() for t in tensors] + [w.start]) for w in work],
        named=named,
    )
    return fp.program_descriptor([reader], cbs=[_scratch_cb(scratch, cores)])


@dataclass
class Dispatch:
    geo: Geometry
    row_map: object  # uint32 [1, 1, rows, MAP_WORDS]
    sorted_tokens: object  # uint32 [1, 1, max_passes * cap_tiles, 32]
    schedule: object  # uint32 [1, 1, max_passes * columns, SCHED_WORDS]
    passes: object  # uint32 [1, 1, max_passes, 16]


def _u32(shape, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    return fp.allocate(shape, U32, ttnn.ROW_MAJOR_LAYOUT, mesh, memory_config)


def dispatch(routing_rm, owner, geo: Geometry) -> Dispatch:
    """``routing_rm`` uint16 ROW_MAJOR ``[1, 1, rows, 10]`` global expert ids, or (T10) the router's own TILE indices
    (uint16 / uint32, read in place); ``owner`` uint16 ROW_MAJOR ``[1, 512]`` (nonzero: this device's experts)."""

    mesh = routing_rm.device()
    hist = _u32((1, 1, geo.cores, _hist_page_bytes(geo) // 4), mesh)
    lists = _u32((1, 1, geo.cores, geo.list_page_bytes // 4), mesh)
    env = _env_key()
    tensors = (routing_rm, owner, hist, lists)
    key = ("moe_grouped.dispatch_count", geo, env, *(fp.tensor_key(t) for t in tensors))
    fp.launch(key, lambda *args: dispatch_count_program(*args, geo), tensors)
    out = Dispatch(
        geo,
        _u32((1, 1, geo.rows, MAP_WORDS), mesh),
        _u32((1, 1, geo.max_passes * geo.cap_tiles, 32), mesh),
        _u32((1, 1, geo.max_passes * geo.columns, SCHED_WORDS), mesh),
        _u32((1, 1, geo.max_passes, 16), mesh),
    )
    expert_pages = _u32((1, 1, geo.local_experts, _expert_page_bytes(geo) // 4), mesh)
    tensors = (hist, expert_pages)
    key = ("moe_grouped.dispatch_expert", geo, *(fp.tensor_key(t) for t in tensors))
    fp.launch(key, lambda *args: dispatch_expert_program(*args, geo), tensors)
    io = (hist, expert_pages, lists, out.row_map, out.sorted_tokens, out.schedule, out.passes)
    key = ("moe_grouped.dispatch_map", geo, env, *(fp.tensor_key(t) for t in io))
    fp.launch(key, lambda *args: dispatch_map_program(*args, geo), io)
    for t in (hist, expert_pages, lists):
        ttnn.deallocate(t)
    return out


def routed_partial(
    hidden_rm, routing_rm, scores_rm, owner, w01_slots, w2_slots, *, slot_width: int, geo: Geometry, shared=None,
    sig=None
):
    """This device's routed partial of a row group, ``[1, 1, rows, 2560]`` bf16 TILE: dispatch, then per pass the
    grouped GEMM into the sorted rows and the combine of the pass's rows. The routing may be ROW_MAJOR or the
    router's TILE tensors. With ``shared`` / ``sig`` (T10) the result is the local sum ``routed + shared * sig``
    (:func:`combine`'s epilogue)."""

    mesh = hidden_rm.device()
    d = dispatch(routing_rm, owner, geo)
    sorted_rows = fp.allocate((1, 1, geo.cap_rows, HIDDEN), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh)
    out = fp.allocate((1, 1, geo.rows, HIDDEN), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh)
    for k in range(geo.max_passes):
        grouped_gemm(
            hidden_rm, d.sorted_tokens, d.schedule, sorted_rows, w01_slots, w2_slots, slot_width=slot_width,
            pass_index=k, cap_tiles=geo.cap_tiles,
        )
        combine(sorted_rows, scores_rm, d.row_map, d.passes, out, pass_index=k, shared=shared, sig=sig)
    for t in (sorted_rows, d.row_map, d.sorted_tokens, d.schedule, d.passes):
        ttnn.deallocate(t)
    return out
