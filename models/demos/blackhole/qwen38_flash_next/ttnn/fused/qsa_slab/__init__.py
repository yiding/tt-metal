# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``qsa_slab``: the prefill slab's position-derived QSA selection inputs (W33) as two data-movement programs.

Per QSA layer and slab the chain ran (profile 3: ~1.0 s of a 32k prompt's 15.7 s of kernel, ~40 programs a layer):

- ``derive_qsa_chunk_inputs``: 17 uint32 elementwise ops over ``[rows, 2080]`` templates for ``row_keep_bits`` /
  ``row_fill`` (they depend on the slab position only);
- ``_sparse_indices_slab``'s expansion of the top-k block ids: shift, ``repeat_interleave``, offsets add, sentinel
  concat, ``& keep``, ``| fill``, then (a paged state) ``qsa_pages.paged_rows_composed``'s translation;
- ``slab_block_mask`` per score block: broadcast ``ge``, typecast, multiply, untilize.

All of it is integer arithmetic on the position and the block ids (the masks: two bf16 constants), so the programs
compute the values directly on the RISC-V cores:

- ``select``: the sparse rows from the block ids and P (``chunk.kv_block_start``: P for a slab, P % 128 == 0), with
  the paged translation folded in (``PAGED``);
- ``block_mask``: one score block's mask rows from P.

Registry ``qsa_slab`` (BITWISE, default on, TP1 / TP2): the slab's chunk inputs then carry no ``row_keep_bits`` /
``row_fill``; ``QWEN38_FUSED_OFF=qsa_slab`` keeps the chain.
"""

from __future__ import annotations

import struct

import torch

import ttnn

from .. import program as fp
from ..registry import BITWISE, FusedKernel, register

NAME = "qsa_slab"
BLOCK_TOPK = 512
SLOTS = 2080
SELECT = fp.kernel_source(NAME, "select.cpp")
MASK = fp.kernel_source(NAME, "mask.cpp")
SLACK = 128


def _bf16_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(torch.tensor(value, dtype=torch.bfloat16).float())))[0] >> 16


def _mask_bits(value: float) -> tuple[int, int]:
    """The chain's mask values as bf16 bits: ``typecast(b >= C) * value``, i.e. 0.0 x value and 1.0 x value. The
    device's 0.0 x value is +0.0 whatever the sign of value (0x0000, not IEEE's -0.0: tests/test_qsa_slab_device.py
    against the chain)."""

    return 0x0000, _bf16_bits(value)


def _grid(mesh):
    grid = mesh.compute_with_storage_grid_size()
    return grid.x, grid.y


def _expect_u32_rows(tensor, width, label):
    shape = tuple(tensor.shape)
    if len(shape) != 4 or shape[:2] != (1, 1) or shape[3] != width:
        raise ValueError(f"qsa_slab {label} must be [1, 1, rows, {width}], got {shape}")
    if tensor.dtype != ttnn.uint32 or tensor.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError(f"qsa_slab {label} must be uint32 ROW_MAJOR, got {tensor.dtype} {tensor.layout}")


def select(block_ids, position, page_table=None, page_size: int = 0):
    """The slab's sparse rows ``[1, 1, rows, 2080]`` uint32 ROW_MAJOR from its top-k block ids ``[1, 1, rows, 512]``
    and the slab position ``position`` (uint32 ``[1, 1, 1, 1]``); with ``page_table`` (int32 ROW_MAJOR ``[1, 1, 32,
    max_blocks]``, table row 0) and ``page_size`` the ids are pool rows."""

    _expect_u32_rows(block_ids, BLOCK_TOPK, "block ids")
    _expect_u32_rows(position, 1, "position")
    rows = int(block_ids.shape[2])
    mesh = block_ids.device()
    gx, gy = _grid(mesh)
    count = min(rows, gx * gy)  # core k takes rows k, k + count, ...
    cores = [ttnn.CoreCoord(k // gy, k % gy) for k in range(count)]
    core_set = fp.core_rectangle([fp.CoreWork(c, 0, 1) for c in cores], mesh)
    out = fp.allocate((1, 1, rows, SLOTS), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh)
    tensors = [block_ids, position, out]
    compile_args = [a for t in tensors for a in fp.accessor_args(t)]
    paged_args, defines, io = [], [], [block_ids, position]
    cb_bytes = 64 + BLOCK_TOPK * 4 + SLOTS * 4 + 3 * SLACK
    if page_table is not None:
        from ..qsa_pages import page_shift, page_table_entries

        max_blocks = page_table_entries(page_table)
        compile_args += fp.accessor_args(page_table)
        paged_args = [page_table.buffer_address(), page_shift(page_size), page_size]
        defines = [("PAGED", "1")]
        cb_bytes += max_blocks * 4 + SLACK
        io.append(page_table)
    kernel = fp.reader_kernel(
        SELECT,
        core_set,
        compile_args,
        [
            (c, [block_ids.buffer_address(), position.buffer_address(), out.buffer_address(), rows, k, count, *paged_args])
            for k, c in enumerate(cores)
        ],
        defines=defines,
        named={"block_topk": BLOCK_TOPK, "slots": SLOTS},
    )
    cbs = [fp.cb_descriptor(0, ttnn.uint32, cb_bytes, 1, core_set)]
    fp.run_program([*io, out], fp.program_descriptor([kernel], cbs=cbs))
    return out


def block_mask(position, start: int, rows: int, width: int, value: float):
    """The causal block mask of the ``rows``-row score block at slab row ``start``: bf16 ROW_MAJOR ``[1, 1, rows,
    width]``, block b of row j hidden (``value``) when ``b >= (P + start + j + 1) >> 2``."""

    _expect_u32_rows(position, 1, "position")
    if width % fp.TILE:
        raise ValueError(f"qsa_slab mask width must be whole tiles, got {width}")
    mesh = position.device()
    work = fp.split_work(rows, mesh, cores=min(rows, 64))
    core_set = fp.core_rectangle(work, mesh)
    out = fp.allocate((1, 1, rows, width), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh)
    zero, hidden = _mask_bits(value)
    kernel = fp.reader_kernel(
        MASK,
        core_set,
        fp.accessor_args(position) + fp.accessor_args(out),
        [
            (w.core, [position.buffer_address(), out.buffer_address(), start, width, w.start, w.count, zero, hidden])
            for w in work
        ],
    )
    cbs = [fp.cb_descriptor(0, ttnn.bfloat16, 64 + width * 2 + 2 * SLACK, 1, core_set)]
    fp.run_program([position, out], fp.program_descriptor([kernel], cbs=cbs))
    return out


def select_composed(block_ids, row_keep_bits, row_fill, block_offsets_rows, sentinel_pad_rows):
    """The chain's expansion (``_sparse_indices_slab`` before W33), without the paged translation."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    starts = ttnn.bitwise_left_shift(block_ids, 2, memory_config=dram)
    repeated = ttnn.repeat_interleave(starts, repeats=4, dim=3, memory_config=dram)
    ttnn.deallocate(starts)
    expanded = ttnn.add(repeated, block_offsets_rows, memory_config=dram)
    ttnn.deallocate(repeated)
    template = ttnn.concat([expanded, sentinel_pad_rows], dim=3, memory_config=dram)
    ttnn.deallocate(expanded)
    kept = ttnn.bitwise_and(template, row_keep_bits, memory_config=dram)
    ttnn.deallocate(template)
    out = ttnn.bitwise_or(kept, row_fill, memory_config=dram)
    ttnn.deallocate(kept)
    return out


register(
    FusedKernel(
        name=NAME,
        replaces="the slab's row_keep_bits / row_fill derivation (derive_qsa_chunk_inputs), its sparse-row expansion "
        "and paged translation (_sparse_indices_slab), and its per-layer block masks (slab_block_mask)",
        tolerance=BITWISE,
        fused=select,
        composed=select_composed,
        gate=None,
    )
)
