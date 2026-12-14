# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``host_routed_pack``: the host-routed MoE readback row as two programs (W32).

``Qwen38TTNNMoE._host_routed_readback`` packs what the host needs into one ``[1, 1, rows, 2592]`` UINT16 ROW_MAJOR
DRAM tensor: the gathered hidden's bf16 bits, the 10 scores' bf16 bits, the 10 indices and zero padding. The chain
ran ``to_layout(ROW_MAJOR) -> bitcast(uint16)`` on the hidden, ``reshape -> to_memory_config(DRAM) -> bitcast`` on the
scores, ``reshape -> to_memory_config(DRAM)`` on the indices and a four-way ``concat`` (about ten programs). This keeps
the chain's untilize (its compute flushes bf16 denormals and -0 to +0 and turns a quiet NaN into inf: the host must see
those bits) and replaces the rest with one data-movement program that reads the untilized row and the routing rows,
assembles each packed row in L1 and writes it (the concat's bits: BITWISE). One row tile (rows <= 32); one core per row.
"""

from __future__ import annotations

import ttnn

from .. import program as fp
from ..registry import BITWISE, FusedKernel, register
from models.demos.blackhole.qwen38_flash_next.config import DIMS

NAME = "host_routed_pack"
KERNEL = fp.kernel_source(NAME, "pack_rows.cpp")
HIDDEN = DIMS.hidden_size
TOP_K = DIMS.top_k
WIDTH = HIDDEN + 32
STAGE_BYTES = 8192  # the packed row (5184 B) + 64 + three 128-B routing scratch pages + the 1 KB remap table row


def admits(full_hidden, scores, indices) -> bool:
    """One row tile of the hidden ([1, 1, rows, 2560] bf16 TILE, rows <= 32) and ROW_MAJOR [.., rows, 10] bf16 scores
    and uint16 indices."""

    try:
        rows = fp.rows_of(full_hidden)
    except Exception:  # noqa: BLE001 -- a host fake without a padded shape
        return False
    return (
        full_hidden.layout == ttnn.TILE_LAYOUT
        and full_hidden.dtype == ttnn.bfloat16
        and int(full_hidden.shape[-1]) == HIDDEN
        and scores.layout == ttnn.ROW_MAJOR_LAYOUT
        and indices.layout == ttnn.ROW_MAJOR_LAYOUT
        and scores.dtype == ttnn.bfloat16
        and indices.dtype == ttnn.uint16
        and tuple(scores.shape)[-2:] == (rows, TOP_K)
        and tuple(indices.shape)[-2:] == (rows, TOP_K)
    )


def pack(hidden_rm, scores, indices, remap=None):
    """The packed readback ``[1, 1, rows, 2592]`` UINT16 ROW_MAJOR DRAM (replicated) from the untilized hidden
    ``[1, 1, rows, 2560]`` bf16 ROW_MAJOR and the routing rows.

    ``remap`` = ``(table, layer, remapped)`` (the expert cache's layers): the program also writes ``remapped`` (a tensor
    of ``indices``' spec) = ``fused.expert_cache.remap(indices, table, layer)``'s bits from the index rows it reads."""

    rows = int(hidden_rm.shape[-2])
    if hidden_rm.layout != ttnn.ROW_MAJOR_LAYOUT or int(hidden_rm.shape[-1]) != HIDDEN or not 1 <= rows <= fp.TILE:
        raise ValueError(
            f"host_routed_pack: the hidden must be [1, 1, 1..32, {HIDDEN}] ROW_MAJOR, got {hidden_rm.shape}"
        )
    mesh = hidden_rm.device()
    out = fp.allocate((1, 1, rows, WIDTH), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
    work = fp.split_work(rows, mesh)
    cores = fp.core_set(work)
    compile_args = [HIDDEN // fp.TILE]
    io = [hidden_rm, scores, indices, out]
    for tensor in io:
        compile_args.extend(fp.accessor_args(tensor))
    addresses = [t.buffer_address() for t in io]
    defines = ()
    outputs = [(out, None)]
    if remap is not None:
        table, layer, remapped = remap
        if tuple(remapped.shape) != tuple(indices.shape) or remapped.dtype != ttnn.uint16:
            raise ValueError(f"host_routed_pack: the remapped indices must be {tuple(indices.shape)} uint16")
        for tensor in (table, remapped):
            compile_args.extend(fp.accessor_args(tensor))
        io = [hidden_rm, scores, indices, table, out, remapped]
        defines = (("PACK_REMAP", "1"),)
        outputs.append((remapped, None))
        tail = [table.buffer_address(), remapped.buffer_address(), int(layer)]
    else:
        tail = []
    kernel = fp.reader_kernel(
        KERNEL, cores, compile_args, [(w.core, [*addresses, w.start, w.count, *tail]) for w in work], defines=defines
    )
    stage = ttnn.CBDescriptor(
        total_size=STAGE_BYTES,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint16, page_size=STAGE_BYTES)],
    )
    meta = fp.program_meta(NAME, "rows" if remap is None else "rows-remap", outputs=tuple(outputs))
    fp.run_program(io, fp.program_descriptor([kernel], [stage]), meta=meta)
    return out


def pack_for_cache(moe, full_hidden, routing, table, layer: int):
    """OM2 (the expert cache's layers): the fused readback plus what the cached experts' ``moe_compute`` reads, from
    the same two programs: returns ``(packed, hidden_rm, remapped)`` -- the readback, the untilized hidden (the
    ``to_layout`` the cache's ``moe_compute`` would run again on the same input: the same bits) and the indices
    remapped through ``table``'s row ``layer`` (``fused.expert_cache.remap``'s bits). The caller owns ``hidden_rm``
    and ``remapped``."""

    from .. import expert_cache

    expert_cache.remap_rows_of(routing.indices)
    hidden_rm = ttnn.to_layout(full_hidden, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    remapped = None
    try:
        indices = routing.indices
        remapped = fp.allocate(tuple(indices.shape), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, indices.device(), indices.memory_config())
        packed = pack(hidden_rm, routing.scores, indices, remap=(table, layer, remapped))
    except BaseException:
        for tensor in (hidden_rm, remapped):
            if tensor is not None:
                ttnn.deallocate(tensor)
        raise
    return packed, hidden_rm, remapped


def _composed(moe, full_hidden, routing):
    return moe._host_routed_readback_composed(full_hidden, routing)


def _fused(moe, full_hidden, routing):
    hidden_rm = ttnn.to_layout(full_hidden, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    try:
        return pack(hidden_rm, routing.scores, routing.indices)
    finally:
        ttnn.deallocate(hidden_rm)


register(
    FusedKernel(
        name=NAME,
        replaces="the host-routed readback: to_layout + bitcast of the gathered hidden, reshape + to_memory_config + "
        "bitcast of the scores, reshape + to_memory_config of the indices, the four-way concat (~10 programs; the "
        "untilize stays)",
        tolerance=BITWISE,
        fused=_fused,
        composed=_composed,
        admits=lambda moe, full_hidden, routing: admits(full_hidden, routing.scores, routing.indices),
        gate=None,
    )
)
