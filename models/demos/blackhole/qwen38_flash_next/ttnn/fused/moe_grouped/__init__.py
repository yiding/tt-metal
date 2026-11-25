# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``moe_grouped``: the prefill routed experts of a row group as a grouped GEMM over the expert-sorted rows.

Replaces moe_compute on the prefill path (moe_compute itself is untouched and keeps decode / verify). Three steps:

1. dispatch: the row group's owned (token, slot) pairs sorted by local expert (token order inside an expert), each
   expert's rows starting at a row tile; the x rows gathered and tilized in that order (``x_sorted``); the
   (token, slot) -> sorted row map; per grid column a job list (expert, first row tile, rows);
2. ``grouped_gemm`` (this module's program): each grid column of 10 cores computes one expert at a time over all of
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

NAME = "moe_grouped"
HIDDEN = 2560
INTERMEDIATE = 640
TOP_K = 10
HIDDEN_TILES = HIDDEN // fp.TILE
INTER_TILES = INTERMEDIATE // fp.TILE
COLUMN_CORES = layout.COLUMN_CORES
W01_CORE_TILES = 320  # per core per expert: 4 tiles per K row x 80 K rows
W2_CORE_TILES = 160  # 8 output tiles x 20 K rows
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
    ("cb_act", 16, ttnn.bfloat16, BF16_TILE, 2 * ACT_TILES),
    ("cb_out", 17, ttnn.bfloat16, BF16_TILE, 2 * OUT_TILES),
)
SEMAPHORES = ("sem_x_free", "sem_x_landed", "sem_inter_free", "sem_inter_landed")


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


def grouped_gemm_program(hidden_rm, sorted_tokens, schedule, out_sorted, w01_slots, w2_slots, *, slot_width: int):
    mesh = hidden_rm.device()
    grid = mesh.compute_with_storage_grid_size()
    if grid.y != COLUMN_CORES:
        raise ValueError(f"moe_grouped needs grid columns of {COLUMN_CORES} cores, got {grid.x}x{grid.y}")
    columns = grid.x
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(columns - 1, grid.y - 1))])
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
        ("w01_expert_tiles", layout.W01_RUN_TILES),
        ("w2_expert_tiles", layout.W2_RUN_TILES),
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
                    [hidden_rm.buffer_address(), schedule.buffer_address(), sorted_tokens.buffer_address(), n, c, noc_x, *ys]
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
                    [out_sorted.buffer_address(), schedule.buffer_address(), n, noc_x, *ys]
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


def grouped_gemm(hidden_rm, sorted_tokens, schedule, out_sorted, w01_slots, w2_slots, *, slot_width: int):
    """Expert rows of the row group into ``out_sorted`` (ROW_MAJOR bf16 ``[1, 1, C, 2560]``, sorted row s at page s,
    real rows only). ``hidden_rm`` the row group's ROW_MAJOR bf16 ``[1, 1, rows, 2560]`` x (moe_compute's sparse
    input bytes), ``sorted_tokens`` uint32 ``[1, 1, C / 32, 32]`` the token of each sorted row (``UNOWNED``: pad),
    ``schedule`` uint32 ``[1, 1, columns, SCHED_WORDS]`` job lists, ``w01_slots`` / ``w2_slots`` moe_compute's prepared
    BF4 weights (one or two slots of ``slot_width`` experts; a job's expert index counts across slots)."""

    descriptor = grouped_gemm_program(
        hidden_rm, sorted_tokens, schedule, out_sorted, w01_slots, w2_slots, slot_width=slot_width
    )
    return fp.run_program([hidden_rm, sorted_tokens, schedule, *w01_slots, *w2_slots, out_sorted], descriptor)


# ---------------------------------------------------------------- combine (moe_slab_reduce's chain over sorted rows)

MAP_WORDS = 16  # u32 per row map page: the top_k sorted rows of a token row (0xFFFFFFFF: not owned), 64-byte pages
UNOWNED = 0xFFFFFFFF


def combine_program(sorted_rows, scores, row_map, out, *, rows: int):
    from .. import moe_slab_reduce as sr

    mesh = sorted_rows.device()
    work = fp.split_work(rows // fp.TILE * sr.BANDS, mesh)
    cores = fp.core_rectangle(work, mesh)
    cb_specs = [c for c in sr.CBS if c[0] != "cb_owner"]
    named = [(name, index) for name, index, *_ in cb_specs] + [
        ("top_k", sr.TOP_K),
        ("band", sr.BAND),
        ("bands", sr.BANDS),
        ("rows", rows),
        ("map_words", MAP_WORDS),
    ]
    cbs = [fp.cb_descriptor(index, dtype, page, pages, cores) for _n, index, dtype, page, pages in cb_specs]
    reader = fp.reader_kernel(
        fp.kernel_source(NAME, "combine_reader.cpp"),
        cores,
        [*fp.accessor_args(sorted_rows), *fp.accessor_args(scores), *fp.accessor_args(row_map)],
        [
            (w.core, [sorted_rows.buffer_address(), scores.buffer_address(), row_map.buffer_address(), w.start, w.count])
            for w in work
        ],
        named=named,
    )
    writer = fp.writer_kernel(
        sr.KERNELS["writer"],
        cores,
        fp.accessor_args(out),
        [(w.core, [out.buffer_address(), w.start, w.count]) for w in work],
        named=named,
    )
    compute = fp.compute_kernel(
        sr.KERNELS["compute"],
        cores,
        [],
        [(w.core, [w.count]) for w in work],
        named=named,
        fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest=True,
    )
    return fp.program_descriptor([reader, writer, compute], cbs=cbs)


def combine(sorted_rows, scores, row_map, *, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """The routed local partial ``[1, 1, rows, 2560]`` bf16 TILE: moe_slab_reduce's score-weighted MAC chain (slot order
    0..9, HiFi4, fp32 DEST) over the owned slots, each read from ``sorted_rows`` (ROW_MAJOR bf16 ``[1, 1, C, 2560]``) at
    ``row_map`` (uint32 ``[1, 1, rows, MAP_WORDS]``, ``UNOWNED`` for the other device's slots). ``scores`` as
    moe_slab_reduce's: ``[1, 1, rows, 10]`` bf16 ROW_MAJOR."""

    rows = int(scores.shape[-2])
    mesh = sorted_rows.device()
    out = fp.allocate((1, 1, rows, HIDDEN), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, memory_config)
    return fp.run_program([sorted_rows, scores, row_map, out], combine_program(sorted_rows, scores, row_map, out, rows=rows))
