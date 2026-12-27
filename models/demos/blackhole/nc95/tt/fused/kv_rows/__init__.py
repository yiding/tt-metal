# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 kv_rows (N48): row ranges of the DSA caches between cache pairs and a staging pair, so the prefix cache's
host copies scale with the prefix (port of qwen38_flash_next swap_blocks, q38fn W19 D5: runtime addresses, a fixed
argument count, one compile, warmed at open; data movement only, so bitwise).

A pair is one DSA state's packed KV cache `kvp` (bf16 ROW_MAJOR [1, 1, S, W], one page per row) and its indexer keys
`ik` (bf16 TILE [1, 1, S, 128]: row tile t = pages 4t .. 4t + 3). Rows [r, r + n) of a pair (r, n multiples of 32)
are kvp pages [r, r + n) and ik pages [r / 8, (r + n) / 8): one contiguous page range per tensor.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import ttnn

from models.demos.blackhole.nc95.tt.fused import small_rust
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = "models/demos/blackhole/nc95/tt/fused/kv_rows/kernels"
COPY = f"{KDIR}/copy_rows.cpp"
GRID_X, GRID_Y = 8, 8
CORES = GRID_X * GRID_Y
MAX_JOBS = 40  # 4 + 7 * 40 = 284 runtime args per core
GROUP = 32
IK_WIDTH = 128
IK_TILES = IK_WIDTH // 32
TILE_BYTES = 2048
SLACK = 128


@dataclass(frozen=True)
class Pair:
    kv: Any
    ik: Any


@dataclass(frozen=True)
class Job:
    """rows [src_row, src_row + rows) of src into [dst_row, dst_row + rows) of dst (multiples of 32)"""

    src: Pair
    src_row: int
    dst: Pair
    dst_row: int
    rows: int


def _dram_interleaved(t) -> bool:
    c = t.memory_config()
    return c.buffer_type == ttnn.BufferType.DRAM and c.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED


def pair_rows(p: Pair) -> tuple[int, int]:
    """(rows, kv row bytes), checked against the pair form"""
    ks, iks = tuple(p.kv.shape), tuple(p.ik.shape)
    if p.kv.layout != ttnn.ROW_MAJOR_LAYOUT or p.kv.dtype != ttnn.bfloat16 or len(ks) != 4 or ks[:2] != (1, 1):
        raise ValueError(f"kv: bf16 ROW_MAJOR [1, 1, S, W], got {ks} {p.kv.layout} {p.kv.dtype}")
    if p.ik.layout != ttnn.TILE_LAYOUT or p.ik.dtype != ttnn.bfloat16 or iks != (1, 1, ks[2], IK_WIDTH):
        raise ValueError(f"ik: bf16 TILE [1, 1, {ks[2]}, {IK_WIDTH}], got {iks} {p.ik.layout} {p.ik.dtype}")
    if not (_dram_interleaved(p.kv) and _dram_interleaved(p.ik)):
        raise ValueError("pairs must be DRAM interleaved")
    if ks[2] % GROUP:
        raise ValueError(f"{ks[2]} rows are not whole 32-row tiles")
    rb = ks[3] * 2
    if rb % 64:
        raise ValueError(f"kv rows of {rb} bytes are not 64-byte aligned")
    return ks[2], rb


def check_jobs(jobs: Sequence[Job]) -> int:
    """the launch's kv row bytes; raises on rows outside a tensor, not multiples of 32, mixed widths, or a written row
    that the launch also reads or writes twice"""
    rb, reads, writes = None, [], []
    for j in jobs:
        if j.rows <= 0 or j.rows % GROUP or j.src_row % GROUP or j.dst_row % GROUP:
            raise ValueError(f"rows {j.src_row}+{j.rows} -> {j.dst_row}: multiples of {GROUP}")
        for lab, p, r in (("src", j.src, j.src_row), ("dst", j.dst, j.dst_row)):
            n, w = pair_rows(p)
            if not (0 <= r and r + j.rows <= n):
                raise ValueError(f"{lab} rows [{r}, {r + j.rows}) outside the tensor's {n}")
            if rb is None:
                rb = w
            elif w != rb:
                raise ValueError(f"{lab} rows of {w} bytes, the launch's are {rb}")
        reads.append((j.src.kv.buffer_address(), j.src_row, j.src_row + j.rows))
        w_ = (j.dst.kv.buffer_address(), j.dst_row, j.dst_row + j.rows)
        if any(a == w_[0] and s < w_[2] and w_[1] < e for a, s, e in writes + reads):
            raise ValueError(f"dst rows [{w_[1]}, {w_[2]}) overlap rows the launch reads or writes")
        writes.append(w_)
    if any(a == r_[0] and s < r_[2] and r_[1] < e for a, s, e in writes for r_ in reads):
        raise ValueError("a launch reads rows it writes")
    if rb is None:
        raise ValueError("no jobs")
    return rb


def _cores(count: int) -> ttnn.CoreRangeSet:
    rows = -(-count // GRID_X)
    ranges = [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(GRID_X - 1, rows - 2))] if rows > 1 else []
    last = count - (rows - 1) * GRID_X
    ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, rows - 1), ttnn.CoreCoord(last - 1, rows - 1)))
    return ttnn.CoreRangeSet(ranges)


def _coords(cores: int) -> list:
    return [ttnn.CoreCoord(j % GRID_X, j // GRID_X) for j in range(cores)]


def _in_rust(batch, cores: int):
    """The launch's program in Rust, or None if it stays with C++"""
    if "prefix" not in small_rust.wanted():
        small_rust.select("prefix")
        return None
    from models.demos.blackhole.nc95.tt.fused.kv_rows import rust

    return rust.program(batch, cores, _coords, GROUP) if small_rust.select("prefix", rust.unsupported(batch)) else None


def _in_cpp(batch, cores: int, rb: int):
    core_set, coords = _cores(cores), _coords(cores)
    flat = []
    for j in batch:
        flat += [j.src.kv.buffer_address(), j.src.ik.buffer_address(), int(j.src_row),
                 j.dst.kv.buffer_address(), j.dst.ik.buffer_address(), int(j.dst_row), int(j.rows) // GROUP]
    flat += [0] * (7 * MAX_JOBS - len(flat))
    kernel = fp.reader_kernel(
        COPY, core_set, [*fp.accessor_args(batch[0].src.kv), *fp.accessor_args(batch[0].src.ik)],
        [(c, [len(batch), i, len(coords), rb, *flat]) for i, c in enumerate(coords)],
    )
    unit = GROUP * rb + IK_TILES * TILE_BYTES
    return fp.program_descriptor([kernel], cbs=[fp.cb_descriptor(0, ttnn.uint32, 2 * unit + SLACK, 1, core_set)])


def run(jobs: Sequence[Job], *, cores: int = CORES) -> None:
    """Run the row copies (one launch per MAX_JOBS jobs; enqueued, not synchronized). Every launch is the same
    program (fixed argument count), so it is warmed by any one run."""
    jobs = list(jobs)
    if not jobs:
        return
    rb = check_jobs(jobs)
    for first in range(0, len(jobs), MAX_JOBS):
        batch = jobs[first : first + MAX_JOBS]
        desc = _in_rust(batch, cores) or _in_cpp(batch, cores, rb)
        io = [batch[0].src.kv, batch[-1].dst.kv]
        topo = [(t, t.tensor_topology()) for t in io]
        fp.run_program(io, desc, meta=None)
        del desc  # the library changes a program that nobody else has, which is faster than a copy
        for t, tp in topo:  # generic_op stamps its output with the first input's topology
            t.update_tensor_topology(tp)
