# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``moe_slab_reduce``: a prefill slab's routed weighted reduce in one program.

Replaces ``Qwen38TTNNMoE._weighted_reduce_slab_blocks``: per 512-row block a k-strided slice of the ``[10, rows,
2560]`` combine buffer, its tilize, ``deepseek_moe_fast_reduce_nc_fused`` (unowned slots scored 0), the slices of the
block's scores / indices, and the partials' concat (about 4 x 5 + 1 programs per slab-layer). One unit per (row tile,
band of ``BAND`` output column tiles): the reader stages the owned (row, slot) rows of the band onto zeros and builds
the reduce's score tiles, the compute kernel tilizes each slot's rows (an exact copy) and issues the chain's MAC
sequence, the writer stores the band's tiles. The output is the chain's bit for bit; unowned slots are never read.
"""

from __future__ import annotations

import ttnn

from .. import program as fp
from ..moe_post import owner_rows  # noqa: F401  (the same [devices, 512] owner rows)
from ..registry import BITWISE, FusedKernel, register
from models.demos.blackhole.qwen38_flash_next.config import DIMS

NAME = "moe_slab_reduce"
TOP_K = DIMS.top_k
HIDDEN = DIMS.hidden_size
HIDDEN_TILES = HIDDEN // fp.TILE
EXPERTS = DIMS.num_experts
OWNER_BYTES = EXPERTS * 2
ROUTE_PAGE_BYTES = 32 * 64  # 32 staged routing rows at a 64-byte pitch
BAND = 8  # output column tiles per unit: 512-byte DRAM reads per owned (row, slot)
BANDS = HIDDEN_TILES // BAND
KERNELS = {name: fp.kernel_source(NAME, f"{name}_moe_slab_reduce.cpp") for name in ("reader", "compute", "writer")}
BF16, U16 = ttnn.bfloat16, ttnn.uint16
TILE_BYTES = fp.TILE_BYTES[BF16]
# (name, index, dtype, page bytes, pages); the names are the kernels' named compile-time args
CBS = (
    ("cb_stage", 0, BF16, TILE_BYTES, 2 * TOP_K * BAND),  # two units of row-major slot rows
    ("cb_act", 1, BF16, TILE_BYTES, TOP_K * BAND),
    ("cb_scores", 2, BF16, TILE_BYTES, 2 * TOP_K),
    ("cb_owner", 3, U16, OWNER_BYTES, 1),
    ("cb_route", 4, U16, ROUTE_PAGE_BYTES, 2),  # indices rows, then scores rows
    ("cb_out", 16, BF16, TILE_BYTES, 2 * BAND),
)


def _check_inputs(pages, scores, indices, owner, *, owner_check: bool = True) -> int:
    shape = tuple(int(v) for v in scores.shape)
    if len(shape) != 4 or shape[:2] != (1, 1) or shape[-1] != TOP_K or shape[-2] % fp.TILE:
        raise ValueError(f"moe_slab_reduce scores must be [1, 1, rows (whole tiles), {TOP_K}], got {list(shape)}")
    rows = shape[-2]
    for name, tensor, dtype in (("scores", scores, BF16), ("indices", indices, U16)):
        if tuple(int(v) for v in tensor.shape) != (1, 1, rows, TOP_K) or tensor.dtype != dtype:
            raise ValueError(
                f"moe_slab_reduce {name} must be {dtype} [1, 1, {rows}, {TOP_K}], got {list(tensor.shape)}"
            )
        if tensor.layout != ttnn.ROW_MAJOR_LAYOUT or tensor.memory_config().is_sharded():
            raise ValueError(f"moe_slab_reduce {name} must be interleaved ROW_MAJOR")
    if (
        tuple(int(v) for v in pages.shape) != (TOP_K, rows, HIDDEN)
        or pages.dtype != BF16
        or pages.layout != ttnn.ROW_MAJOR_LAYOUT
        or pages.memory_config().is_sharded()
    ):
        raise ValueError(
            f"moe_slab_reduce pages must be interleaved ROW_MAJOR bf16 [{TOP_K}, {rows}, {HIDDEN}], got "
            f"{list(pages.shape)}"
        )
    if owner_check and (
        tuple(int(v) for v in owner.shape) != (1, EXPERTS)
        or owner.dtype != U16
        or owner.layout != ttnn.ROW_MAJOR_LAYOUT
    ):
        raise ValueError(f"moe_slab_reduce owner must be ROW_MAJOR uint16 [1, {EXPERTS}], got {list(owner.shape)}")
    return rows


def admits(pages, scores, indices) -> bool:
    """Whether the program takes these tensors (``_check_inputs``' rules); the caller's composed chain serves the rest."""

    try:
        _check_inputs(pages, scores, indices, None, owner_check=False)
    except ValueError:
        return False
    return True


def moe_slab_reduce_program(pages, scores, indices, owner, out, *, rows: int) -> "ttnn.ProgramDescriptor":
    mesh = pages.device()
    work = fp.split_work(rows // fp.TILE * BANDS, mesh)
    cores = fp.core_rectangle(work, mesh)
    named = [(name, index) for name, index, _dtype, _bytes, _pages in CBS] + [
        ("top_k", TOP_K),
        ("band", BAND),
        ("bands", BANDS),
        ("rows", rows),
        ("owner_bytes", OWNER_BYTES),
    ]
    cbs = [fp.cb_descriptor(index, dtype, page_bytes, pages_, cores) for _n, index, dtype, page_bytes, pages_ in CBS]
    reader = fp.reader_kernel(
        KERNELS["reader"],
        cores,
        [*fp.accessor_args(pages), *fp.accessor_args(scores), *fp.accessor_args(indices), *fp.accessor_args(owner)],
        [
            (
                w.core,
                [
                    pages.buffer_address(),
                    scores.buffer_address(),
                    indices.buffer_address(),
                    owner.buffer_address(),
                    w.start,
                    w.count,
                ],
            )
            for w in work
        ],
        named=named,
    )
    writer = fp.writer_kernel(
        KERNELS["writer"],
        cores,
        fp.accessor_args(out),
        [(w.core, [out.buffer_address(), w.start, w.count]) for w in work],
        named=named,
    )
    compute = fp.compute_kernel(
        KERNELS["compute"],
        cores,
        [],
        [(w.core, [w.count]) for w in work],
        named=named,
        fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest=True,
    )
    return fp.program_descriptor([reader, writer, compute], cbs=cbs)


def moe_slab_reduce(pages, scores, indices, *, owner, mapping=None, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """The slab's routed local partial ``[1, 1, rows, 2560]`` bf16 TILE: the score-weighted sum of the owned slots of
    ``pages`` (``moe_compute``'s ``[10, rows, 2560]`` ROW_MAJOR combine buffer; unowned slots are never read).
    ``scores`` / ``indices`` are the slab's ``[1, 1, rows, 10]`` routing tables, ``owner`` this device's ``[1, 512]``
    uint16 expert owner row (``owner_rows``). ``mapping`` is the composed chain's and unused here."""

    rows = _check_inputs(pages, scores, indices, owner)
    mesh = pages.device()
    out = fp.allocate((1, 1, rows, HIDDEN), BF16, ttnn.TILE_LAYOUT, mesh, memory_config)
    out.update_tensor_topology(pages.tensor_topology())  # a local partial, as the combine pages are
    tensors = (pages, scores, indices, owner, out)
    key = ("moe_slab_reduce", rows, *(fp.tensor_key(t) for t in tensors))
    result = fp.launch(key, lambda *args: moe_slab_reduce_program(*args, rows=rows), tensors)
    result.update_tensor_topology(pages.tensor_topology())
    return result


def _compute_config(mesh):
    return ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


def moe_slab_reduce_composed(
    pages, scores, indices, *, mapping, owner=None, block=512, cluster_axis=0, memory_config=ttnn.DRAM_MEMORY_CONFIG
):
    """The composed chain, op for op as ``Qwen38TTNNMoE._weighted_reduce_slab_blocks`` issues it: per ``block`` rows a
    k-strided slice of the pages, its tilize, the fused weighted reduce with ``mapping`` (the moe_compute expert owner
    mapping) on ``cluster_axis``, and the partials' concat. ``owner`` is the fused program's and unused here."""

    rows = int(scores.shape[-2])
    dram = ttnn.DRAM_MEMORY_CONFIG
    compute_config = _compute_config(pages.device())
    one_block = rows == block
    partials = []
    for start in range(0, rows, block):
        block_pages = (
            pages if one_block else ttnn.slice(pages, (0, start, 0), (TOP_K, start + block, HIDDEN), memory_config=dram)
        )
        stack = ttnn.experimental.view(
            ttnn.to_layout(
                ttnn.reshape(block_pages, (TOP_K * block, HIDDEN)), ttnn.TILE_LAYOUT, memory_config=dram, pad_value=0.0
            ),
            (TOP_K, 1, block, HIDDEN),
        )
        block_scores = (
            scores
            if one_block
            else ttnn.slice(scores, (0, 0, start, 0), (1, 1, start + block, TOP_K), memory_config=dram)
        )
        block_indices = (
            indices
            if one_block
            else ttnn.slice(indices, (0, 0, start, 0), (1, 1, start + block, TOP_K), memory_config=dram)
        )
        partials.append(
            ttnn.experimental.deepseek_moe_fast_reduce_nc_fused(
                stack,
                block_indices,
                mapping,
                reduce_dim=0,
                split_size=HIDDEN,
                cluster_axis=cluster_axis,
                output_memory_config=dram,
                scores_tensor=ttnn.reshape(block_scores, (block, 1, 1, TOP_K)),
                num_shared_experts=0,
                shared_expert_scale=1.0,
                compute_kernel_config=compute_config,
            )[0]
        )
        ttnn.deallocate(stack)
        if not one_block:
            for t in (block_pages, block_scores, block_indices):
                ttnn.deallocate(t)
    if one_block:
        return partials[0]
    out = ttnn.concat(partials, dim=2, memory_config=memory_config)
    for t in partials:
        ttnn.deallocate(t)
    return out


register(
    FusedKernel(
        name=NAME,
        replaces="the slab's per-512-row-block slices, tilizes, deepseek_moe_fast_reduce_nc_fused and the partials' "
        "concat (about 21 programs per 2048-row slab-layer)",
        tolerance=BITWISE,
        fused=moe_slab_reduce,
        composed=moe_slab_reduce_composed,
    )
)
