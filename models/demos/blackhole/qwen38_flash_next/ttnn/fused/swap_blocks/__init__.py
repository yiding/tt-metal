# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``swap_blocks``: whole vLLM blocks between a layer's paged QSA pools and a staging pair of the same block form
(M4 W19, the host swap's device-side gather and scatter).

A *pair* is the two tensors of one block form (``qsa_pages`` layout, per device): a KV tensor ``[1, 1, NB * bs, W]``
BF16 ROW_MAJOR (block ``b`` = rows ``[b * bs, (b + 1) * bs)``) and an index tensor ``[NB, 1, bs / 4, 128]`` BF16 TILE
(block ``b`` = tile ids ``[b * bs / 32, (b + 1) * bs / 32)``).  The paged pools are pairs; so are the swap's staging
tensors, whose blocks are one per QSA layer, and whose whole-tensor host copies are the only host transfers (ttnn copies
whole tensors).

:func:`transfer_blocks` runs a list of :class:`BlockJob` (any pairs of one KV row width, several layers per launch):
the tensors' addresses are runtime arguments over the two compile-time accessors (every tensor DRAM interleaved), and
the argument list is padded to a fixed length, so the kernel compiles once per row width and core count (the vLLM
chain forbids program-cache misses after its captures: the swap warms it before them).  Data movement only: bitwise.
Not registered: no decode-chain program replaces a chain here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import ttnn

from .. import program as fp

NAME = "swap_blocks"
TRANSFER = fp.kernel_source(NAME, "transfer_blocks.cpp")

GRID_X, GRID_Y = 8, 8
CORES = GRID_X * GRID_Y
MAX_JOBS = 48  # 5 + 6 * 48 = 293 runtime args per core
GROUP_ROWS = fp.TILE
INDEX_WIDTH = 128
INDEX_TILE_BYTES = 2048
SLACK = 128


@dataclass(frozen=True)
class BlockPair:
    """The KV and index tensors of one block form."""

    kv: Any
    index: Any


@dataclass(frozen=True)
class BlockJob:
    """Block ``src_block`` of ``src`` into block ``dst_block`` of ``dst``."""

    src: BlockPair
    src_block: int
    dst: BlockPair
    dst_block: int


def _dram_interleaved(tensor) -> bool:
    config = tensor.memory_config()
    return config.buffer_type == ttnn.BufferType.DRAM and config.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED


def page_shift(page_size: int) -> int:
    shift = int(page_size).bit_length() - 1
    if page_size < 128 or 1 << shift != page_size:
        raise ValueError(f"block size {page_size} must be a power of two >= 128")
    return shift


def pair_geometry(pair: BlockPair, page_size: int) -> tuple[int, int]:
    """``(blocks, row bytes)`` of a pair, checked against the block form."""

    kv_shape, index_shape = tuple(pair.kv.shape), tuple(pair.index.shape)
    if pair.kv.layout != ttnn.ROW_MAJOR_LAYOUT or pair.kv.dtype != ttnn.bfloat16 or len(kv_shape) != 4:
        raise ValueError(f"a KV block tensor is ROW_MAJOR bf16 [1, 1, NB * bs, W], got {kv_shape} {pair.kv.dtype}")
    if kv_shape[2] % page_size:
        raise ValueError(f"the KV tensor's {kv_shape[2]} rows are not whole {page_size}-row blocks")
    blocks = kv_shape[2] // page_size
    if pair.index.layout != ttnn.TILE_LAYOUT or pair.index.dtype != ttnn.bfloat16:
        raise ValueError(f"an index block tensor is TILE bf16, got {pair.index.layout} {pair.index.dtype}")
    if index_shape != (blocks, 1, page_size // 4, INDEX_WIDTH):
        raise ValueError(f"index tensor {index_shape} for {blocks} blocks of {page_size}")
    if not (_dram_interleaved(pair.kv) and _dram_interleaved(pair.index)):
        raise ValueError("block tensors must be DRAM interleaved")
    row_bytes = kv_shape[3] * 2
    if row_bytes % 64:
        raise ValueError(f"KV rows of {row_bytes} bytes are not 64-byte aligned")
    return blocks, row_bytes


def unit_bytes(row_bytes: int) -> int:
    return GROUP_ROWS * row_bytes + INDEX_TILE_BYTES


def _cores(count: int) -> ttnn.CoreRangeSet:
    rows = -(-count // GRID_X)
    ranges = [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(GRID_X - 1, rows - 2))] if rows > 1 else []
    last = count - (rows - 1) * GRID_X
    ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, rows - 1), ttnn.CoreCoord(last - 1, rows - 1)))
    return ttnn.CoreRangeSet(ranges)


def check_jobs(jobs: Sequence[BlockJob], page_size: int) -> int:
    """The launch's row bytes; raises on a job outside its tensors, mixed row widths, or a dst that is a src."""

    row_bytes = None
    reads, writes = set(), set()
    for job in jobs:
        for label, pair, block in (("src", job.src, job.src_block), ("dst", job.dst, job.dst_block)):
            blocks, width = pair_geometry(pair, page_size)
            if not 0 <= int(block) < blocks:
                raise ValueError(f"{label} block {block} outside the tensor's {blocks}")
            if row_bytes is None:
                row_bytes = width
            elif width != row_bytes:
                raise ValueError(f"{label} rows of {width} bytes, the launch's are {row_bytes}")
        reads.add((job.src.kv.buffer_address(), int(job.src_block)))
        key = (job.dst.kv.buffer_address(), int(job.dst_block))
        if key in writes:
            raise ValueError(f"block {job.dst_block} of one dst tensor written twice")
        writes.add(key)
    clash = reads & writes
    if clash:
        raise ValueError(f"blocks {sorted(b for _, b in clash)} are both read and written in one launch")
    if row_bytes is None:
        raise ValueError("no jobs")
    return row_bytes


def transfer_blocks(jobs: Sequence[BlockJob], *, page_size: int, cores: int = CORES) -> None:
    """Run the block copies (one launch per :data:`MAX_JOBS` jobs; enqueued, not synchronized)."""

    jobs = list(jobs)
    if not jobs:
        return
    shift = page_shift(page_size)
    row_bytes = check_jobs(jobs, page_size)
    if not 1 <= cores <= CORES:
        raise ValueError(f"cores must be in [1, {CORES}], got {cores}")
    core_set = _cores(cores)
    coords = [ttnn.CoreCoord(j % GRID_X, j // GRID_X) for j in range(cores)]
    cb_bytes = 2 * unit_bytes(row_bytes) + SLACK
    for first in range(0, len(jobs), MAX_JOBS):
        batch = jobs[first : first + MAX_JOBS]
        flat = []
        for job in batch:
            flat += [
                job.src.kv.buffer_address(),
                job.src.index.buffer_address(),
                int(job.src_block),
                job.dst.kv.buffer_address(),
                job.dst.index.buffer_address(),
                int(job.dst_block),
            ]
        flat += [0] * (6 * MAX_JOBS - len(flat))  # fixed argument count: one program for every job count
        kernel = fp.reader_kernel(
            TRANSFER,
            core_set,
            [*fp.accessor_args(batch[0].src.kv), *fp.accessor_args(batch[0].src.index)],
            [(coord, [len(batch), shift, j, cores, row_bytes, *flat]) for j, coord in enumerate(coords)],
        )
        cbs = [fp.cb_descriptor(0, ttnn.uint32, cb_bytes, 1, core_set)]
        io = [batch[0].src.kv, batch[-1].dst.kv]
        topologies = [(tensor, tensor.tensor_topology()) for tensor in io]
        fp.run_program(io, fp.program_descriptor([kernel], cbs=cbs), meta=None)
        for tensor, topology in topologies:  # generic_op stamps its output with the first input's topology
            tensor.update_tensor_topology(topology)
