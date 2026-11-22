# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``state_rows``: device-side copies of fixed-size per-conversation state between tensors (M4 W14b).

The batched lanes keep each conversation's fixed-size state (GDN recurrent state and conv ring slots, the PLE conv
slots, the QSA staging tile and raw-key ring) at one lane of B-lane tensors, while the B=1 chain keeps its own one-lane
copy.  Admitting a conversation the chain prefilled moves that state into a lane on the device (no host round trip):

* :func:`copy_pages`: whole-page runs (a lane that is a batch index: recurrent ``[B, Hv, 128, 128]``, staging and ring
  ``[1, B, 32, W]``, PLE ``[1, B, 4, W]``; tile pages in page-id order);
* :func:`copy_rows`: single rows of TILE tensors (a lane that is a tile row: the conv slots ``[1, 1, B, W]``), the row
  gather / scatter that M4 W17's MambaSpec boundary save / restore shares (a conv row, the PLE rows).

Both take a list of jobs (several tensors per launch, the addresses runtime arguments over one compile-time accessor:
every tensor DRAM interleaved with one page size) and pad it to a fixed argument count, so each kernel compiles once
per launch shape (core count): the vLLM chain forbids program-cache misses after its captures, so the lanes' warm runs
each form once.  Data movement only: the copies are bitwise.  Not registered: no decode-chain program replaces a chain
here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import ttnn

from .. import program as fp

NAME = "state_rows"
PAGES = fp.kernel_source(NAME, "copy_pages.cpp")
ROWS = fp.kernel_source(NAME, "copy_rows.cpp")

GRID_X, GRID_Y = 8, 4  # 32 cores, the first four core rows
MAX_PAGE_JOBS = 48  # 4 + 5 * 48 = 244 runtime args per core
MAX_ROW_JOBS = 64  # 6 + 4 * 64 = 262 runtime args per core
MAX_TILE_BYTES = 4096  # fp32 tiles
SLACK = 128
TILE = 32


def _cores(count: int) -> ttnn.CoreRangeSet:
    rows = -(-count // GRID_X)
    ranges = [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(GRID_X - 1, rows - 2))] if rows > 1 else []
    last = count - (rows - 1) * GRID_X
    ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, rows - 1), ttnn.CoreCoord(last - 1, rows - 1)))
    return ttnn.CoreRangeSet(ranges)


def _core_coords(count: int) -> list:
    return [ttnn.CoreCoord(j % GRID_X, j // GRID_X) for j in range(count)]


def _launch(io, descriptor) -> None:
    """One launch over ``io`` (the first source, the last destination: generic_op's declared tensors).  generic_op
    stamps its output with the first input's topology; the jobs mix families (a pair-grouped staging source, a
    hidden-sharded PLE destination), so every tensor keeps the topology it had."""

    topologies = [(tensor, tensor.tensor_topology()) for tensor in io]
    fp.run_program(io, descriptor, meta=None)
    for tensor, topology in topologies:
        tensor.update_tensor_topology(topology)


def _dram_interleaved(tensor) -> bool:
    config = tensor.memory_config()
    return config.buffer_type == ttnn.BufferType.DRAM and config.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED


def page_bytes_of(tensor) -> int:
    """One page of a DRAM-interleaved tensor: a tile (TILE) or a row (ROW_MAJOR)."""

    if not _dram_interleaved(tensor):
        raise ValueError("state_rows copies DRAM-interleaved tensors")
    if tensor.layout == ttnn.TILE_LAYOUT:
        if tensor.dtype not in fp.TILE_BYTES:
            raise ValueError(f"unsupported TILE dtype {tensor.dtype}")
        return fp.TILE_BYTES[tensor.dtype]
    if tensor.dtype not in fp.ELEMENT_BYTES:
        raise ValueError(f"unsupported dtype {tensor.dtype}")
    return int(tuple(tensor.shape)[-1]) * fp.ELEMENT_BYTES[tensor.dtype]


def page_count(tensor) -> int:
    """Pages of the (per-device) tensor."""

    if tensor.layout == ttnn.TILE_LAYOUT:
        return math.prod(tuple(tensor.padded_shape)) // (TILE * TILE)
    return math.prod(tuple(tensor.shape)[:-1])


@dataclass(frozen=True)
class PageJob:
    """``pages`` pages of ``src`` from ``src_first`` into ``dst`` from ``dst_first``."""

    src: Any
    dst: Any
    src_first: int
    dst_first: int
    pages: int


@dataclass(frozen=True)
class RowJob:
    """Row ``src_row`` of TILE ``src`` into row ``dst_row`` of TILE ``dst`` (rows of the padded row grid)."""

    src: Any
    dst: Any
    src_row: int
    dst_row: int


def batch_pages(tensor, index: int, *, dim: int) -> tuple[int, int]:
    """(first page, pages) of index ``index`` along a leading dim ``dim`` (0 or 1) of a TILE tensor: every index of
    that dim is a contiguous page run when the dims before it are 1."""

    shape = tuple(tensor.padded_shape)
    if tensor.layout != ttnn.TILE_LAYOUT or len(shape) != 4 or dim not in (0, 1) or (dim == 1 and shape[0] != 1):
        raise ValueError(f"batch_pages takes a TILE [.., .., H, W] tensor along dim 0, or dim 1 with dim 0 = 1: {shape}")
    if not 0 <= index < shape[dim]:
        raise ValueError(f"index {index} outside dim {dim} of {shape}")
    per_index = page_count(tensor) // shape[dim]
    return index * per_index, per_index


def tile_row_count(tensor) -> int:
    """Rows of a TILE tensor's padded row grid."""

    shape = tuple(tensor.padded_shape)
    return math.prod(shape[:-1])


def _check_page_job(job: PageJob, page_bytes: int) -> None:
    for label, tensor, first in (("src", job.src, job.src_first), ("dst", job.dst, job.dst_first)):
        if page_bytes_of(tensor) != page_bytes:
            raise ValueError(f"{label} pages of {page_bytes_of(tensor)} bytes, the launch's are {page_bytes}")
        if first < 0 or job.pages < 0 or first + job.pages > page_count(tensor):
            raise ValueError(f"{label} pages [{first}, {first + job.pages}) outside the tensor's {page_count(tensor)}")


def copy_pages(jobs: Sequence[PageJob], *, cores: int = GRID_X * GRID_Y) -> None:
    """Run the page copies (one launch per :data:`MAX_PAGE_JOBS` jobs; every tensor of one page size)."""

    jobs = [job for job in jobs if job.pages]
    if not jobs:
        return
    page_bytes = page_bytes_of(jobs[0].src)
    if page_bytes > MAX_TILE_BYTES or page_bytes % 64:
        raise ValueError(f"page bytes {page_bytes}: a multiple of 64 up to {MAX_TILE_BYTES}")
    for job in jobs:
        _check_page_job(job, page_bytes)
    core_set = _cores(cores)
    for first in range(0, len(jobs), MAX_PAGE_JOBS):
        batch = jobs[first : first + MAX_PAGE_JOBS]
        flat = [v for job in batch for v in (job.src.buffer_address(), job.dst.buffer_address(), job.src_first, job.dst_first, job.pages)]
        flat += [0] * (5 * MAX_PAGE_JOBS - len(flat))  # fixed argument count: one program for every job count
        kernel = fp.reader_kernel(
            PAGES,
            core_set,
            fp.accessor_args(batch[0].src),
            [(coord, [j, cores, page_bytes, len(batch), *flat]) for j, coord in enumerate(_core_coords(cores))],
        )
        cbs = [fp.cb_descriptor(0, ttnn.uint32, MAX_TILE_BYTES + SLACK, 1, core_set)]
        _launch([batch[0].src, batch[-1].dst], fp.program_descriptor([kernel], cbs=cbs))


def copy_rows(jobs: Sequence[RowJob], *, cores: int = GRID_X * GRID_Y) -> None:
    """Run the row copies (one launch per :data:`MAX_ROW_JOBS` jobs; every tensor TILE with one dtype and width)."""

    if not jobs:
        return
    first_src = jobs[0].src
    dtype = first_src.dtype
    width = int(tuple(first_src.padded_shape)[-1])
    for job in jobs:
        for label, tensor, row in (("src", job.src, job.src_row), ("dst", job.dst, job.dst_row)):
            if tensor.layout != ttnn.TILE_LAYOUT or tensor.dtype != dtype or not _dram_interleaved(tensor):
                raise ValueError(f"{label}: copy_rows takes DRAM-interleaved TILE {dtype} tensors, got {tensor.dtype}")
            if int(tuple(tensor.padded_shape)[-1]) != width:
                raise ValueError(f"{label} width {tuple(tensor.padded_shape)[-1]}, the launch's is {width}")
            if not 0 <= row < tile_row_count(tensor):
                raise ValueError(f"{label} row {row} outside the {tile_row_count(tensor)} rows")
    tile_bytes = fp.TILE_BYTES[dtype]
    element_bytes = fp.ELEMENT_BYTES[dtype]
    width_tiles = width // TILE
    cores = min(cores, width_tiles)
    core_set = _cores(cores)
    for first in range(0, len(jobs), MAX_ROW_JOBS):
        batch = jobs[first : first + MAX_ROW_JOBS]
        flat = [v for job in batch for v in (job.src.buffer_address(), job.dst.buffer_address(), job.src_row, job.dst_row)]
        flat += [0] * (4 * MAX_ROW_JOBS - len(flat))
        kernel = fp.reader_kernel(
            ROWS,
            core_set,
            fp.accessor_args(batch[0].src),
            [
                (coord, [j, cores, tile_bytes, element_bytes, width_tiles, len(batch), *flat])
                for j, coord in enumerate(_core_coords(cores))
            ],
        )
        cbs = [fp.cb_descriptor(0, ttnn.uint32, 2 * MAX_TILE_BYTES + 2 * SLACK, 1, core_set)]
        _launch([batch[0].src, batch[-1].dst], fp.program_descriptor([kernel], cbs=cbs))
