# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gdn_body`` (T4 of the fused prefill plan): a GDN layer's attention over a row group of slab passes.

The T1 row-group schedule (``Qwen38TTNNDecoderLayer.forward_row_group``) ran the GDN attention per pass: per 2048-row
pass the hidden all-gather, the in-projection (two column blocks sliced from the resident weight, two matmuls, a
concat), ``gdn_pre_rows``, the chunk prims, ``gdn_post_rows``, an interleaved copy of the out weight, the out matmul,
the reduce-scatter, the copy into the pass's persistent output, the commit (state copy and five history ops), then a
clone and a concat of the pass outputs. Only the recurrence and the FIR history are sequential across passes, so this
body runs:

1. **per row group** (R rows): the hidden all-gather, the in-projection as ONE matmul over R rows and all columns
   (``prefill_dense.row_group_blocked_program_config``: the slab column block's K blocking, subblocks and block sizes,
   so every tile is bitwise the slab's; one interleaved copy of the weight per row group instead of two column-block
   slices per pass; no concat);
2. **per pass, in order**: ``gdn_pre_rows`` reading the pass's tile rows of the row group's projection (a runtime row
   base), the chunk prims (unchanged), ``gdn_post_rows``' cast and norm writing the gated rows straight into the row
   group's gated rows (a runtime row base) and, on a full pass, the next pass's FIR history tile straight into the
   form's persistent history (the same bits as ``commit_rows_full``'s five-op history: rows T-3..T-1 of q|k|v in rows
   0..2 of a zero tile), and the scan writes the final state over the committed one in place (no copy). A padded pass (the prompt's last) lands its q|k|v rows and
   commits through ``commit_rows_padded`` as before;
3. **per row group**: the out-projection over R rows (the slab config extended, as T1's GR / MoE linears) and one
   reduce-scatter, into the row group's attention output.

Every arithmetic op is the per-pass body's on the same operands (matmul tiles by the K-order argument above; the pre /
post / scan programs unchanged but for where they read and write), so the class is BITWISE against the per-pass
schedule (tests/test_gdn_body_device.py; the streamed bench's logits). TP2 (the speed target); TP1 keeps the per-pass
schedule (row groups are off there). ``QWEN38_FUSED_OFF=gdn_body`` restores the per-pass GDN attention inside the
row-group schedule (kept until T8).
"""

from __future__ import annotations

import ttnn

from .. import gdn_post_rows as post
from .. import gdn_pre_rows as pre
from .. import gdn_slab_rows as slab
from .. import program as fp
from ..registry import BITWISE, FusedKernel, register

NAME = "gdn_body"
TILE = pre.TILE
HEADS, HEAD_DIM, VALUE_WIDTH = pre.HEADS, pre.HEAD_DIM, pre.VALUE_WIDTH
BF16, FP32 = ttnn.bfloat16, ttnn.float32


def _release(*tensors) -> None:
    for tensor in tensors:
        if tensor is not None and tensor.is_allocated():
            ttnn.deallocate(tensor)


def pass_body(gdn, projected, gated, start: int, rows_state, state, padding=None) -> None:
    """One slab pass of a row group from the row group's projection ``projected`` ``[1, 1, R, P]`` (rows ``start ..
    start + T``), committed: the pass's gated rows land in ``gated`` ``[1, 1, R, VALUE_WIDTH]`` at the same rows, the
    state after its last real row in ``state.recurrent`` and its FIR history in ``rows_state.history``."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.gdn import QKV_WIDTH_PER_DEVICE

    buffers = slab.buffers_of(rows_state)
    tile_rows = rows_state.constants.tile_rows
    real = tile_rows if padding is None else int(padding.real)
    chunks = tile_rows // TILE
    if start % TILE:
        raise ValueError(f"a row-group pass starts on a tile row, got row {start}")
    base = start // TILE
    mesh = gdn.mesh_device
    dram = ttnn.DRAM_MEMORY_CONFIG
    _release(rows_state.qkv_last_tile)
    rows_state.qkv_last_tile = None
    if padding is not None:
        # the padded commit selects q|k|v rows real-3 .. real-1 of the pass's landed qkv (commit_rows_padded)
        landed = ttnn.slice(
            projected, (0, 0, start, 0), (1, 1, start + tile_rows, QKV_WIDTH_PER_DEVICE), output_tensor=rows_state.qkv
        )
        if landed.buffer_address() != rows_state.qkv.buffer_address():
            raise RuntimeError("the row-group pass's q|k|v rows did not land in the persistent qkv")
    q_c = fp.allocate((HEADS, chunks, TILE, HEAD_DIM), BF16, ttnn.TILE_LAYOUT, mesh, dram)
    k_c = fp.allocate((HEADS, chunks, TILE, HEAD_DIM), BF16, ttnn.TILE_LAYOUT, mesh, dram)
    beta = fp.allocate((1, tile_rows, HEADS), FP32, ttnn.TILE_LAYOUT, mesh, dram)
    g = fp.allocate((1, tile_rows, HEADS), FP32, ttnn.TILE_LAYOUT, mesh, dram)
    sig = fp.allocate((1, 1, tile_rows, VALUE_WIDTH), BF16, ttnn.TILE_LAYOUT, mesh, dram)
    pre.run(
        projected,
        rows_state.history,
        gdn.weights.conv_taps,
        buffers.pre_constants,
        buffers.pre_selects,
        buffers.pre_scalars,
        q_c,
        k_c,
        rows_state.v,
        beta,
        g,
        sig,
        rows=real,
        token_major_gates=True,
        chain_softplus=True,
        row_base=base,
        tile_rows=tile_rows,
    )
    constants = rows_state.constants
    recurrent_output, final_state = slab.chunk(
        q_c,
        k_c,
        rows_state.v,
        g,
        beta,
        state.recurrent,
        (constants.eye, constants.tril, constants.ones, constants.masks),
        rows_total=tile_rows,
        final_in_place=padding is None,  # a full pass commits its state in the scan itself
    )
    _release(q_c, k_c, beta, g)
    recurrent_output, final_state = gdn._validate_chunk_rows(
        recurrent_output, final_state, rows_state, state.recurrent, tile_rows
    )
    o16 = fp.allocate((HEADS, tile_rows, HEAD_DIM), BF16, ttnn.TILE_LAYOUT, mesh, dram)
    post.post_cast(recurrent_output, o16)
    _release(recurrent_output)
    full = padding is None
    # A full pass's history tile goes straight into the form's history: this pass's pre program has read it already
    # (programs run in order on the queue) and the next pass of the form reads the new one.
    post.post_norm(
        o16,
        sig,
        gdn.weights.norm,
        buffers.post_scalars,
        projected,
        gated,
        rows_state.history if full else None,
        history=full,
        projected_row_base=base,
        gated_row_base=base,
    )
    _release(o16, sig)
    if full:
        # generic_op leaves a written buffer's default placement: re-tag the form's head-sharded history
        fp.stamp_topology(rows_state.history, rows_state.v, shard_dim=3)
        if final_state.buffer_address() != state.recurrent.buffer_address():
            raise RuntimeError("the row-group pass's scan did not write its final state in place")
        state.validate()
    else:
        gdn.commit_rows_padded(state, rows_state, final_state, padding)


def warm_pass_programs(gdn, projected, gated, rows_state) -> None:
    """Compile the per-pass programs the slab body does not run, on scratch tensors (no GDN state): the full pass's
    scan writing its final state in place (``chunk_gdn_fused`` with ``o_out`` / ``final_state_out``) and its
    ``post_norm`` with the FIR history output. ``projected`` / ``gated`` are the row group's (their values are
    irrelevant: ``gated``'s first pass rows are overwritten with scratch results)."""

    constants = rows_state.constants
    tile_rows = constants.tile_rows
    chunks = tile_rows // TILE
    mesh = gdn.mesh_device
    dram = ttnn.DRAM_MEMORY_CONFIG
    buffers = slab.buffers_of(rows_state)
    o16 = sig = history = q_c = k_c = beta = g = s0 = output = None
    try:
        q_c = fp.allocate((HEADS, chunks, TILE, HEAD_DIM), BF16, ttnn.TILE_LAYOUT, mesh, dram)
        k_c = fp.allocate((HEADS, chunks, TILE, HEAD_DIM), BF16, ttnn.TILE_LAYOUT, mesh, dram)
        beta = fp.allocate((1, tile_rows, HEADS), FP32, ttnn.TILE_LAYOUT, mesh, dram)
        g = fp.allocate((1, tile_rows, HEADS), FP32, ttnn.TILE_LAYOUT, mesh, dram)
        s0 = fp.allocate((1, HEADS, HEAD_DIM, HEAD_DIM), FP32, ttnn.TILE_LAYOUT, mesh, dram)
        output, _final = slab.chunk(
            q_c,
            k_c,
            rows_state.v,  # read only
            g,
            beta,
            s0,
            (constants.eye, constants.tril, constants.ones, constants.masks),
            rows_total=tile_rows,
            final_in_place=True,
        )
        o16 = fp.allocate((HEADS, tile_rows, HEAD_DIM), BF16, ttnn.TILE_LAYOUT, mesh, dram)
        sig = fp.allocate((1, 1, tile_rows, VALUE_WIDTH), BF16, ttnn.TILE_LAYOUT, mesh, dram)
        history = fp.allocate(tuple(rows_state.history.shape), BF16, ttnn.TILE_LAYOUT, mesh, dram)
        post.post_norm(o16, sig, gdn.weights.norm, buffers.post_scalars, projected, gated, history, history=True)
    finally:
        _release(o16, sig, history, q_c, k_c, beta, g, s0, output)


def row_group_body(gdn, hidden_rows, state, passes):
    """The row group's attention: ``hidden_rows`` ``[1, 1, R, H/TP]`` (the attention GR read's output, not consumed),
    ``passes`` the ``(rows_state, padding, start)`` of each slab pass in order. Returns the attention output rows
    ``[1, 1, R, H/TP]`` (a new tensor the caller frees)."""

    return gdn.forward_row_group(hidden_rows, state, passes)


def row_group_body_per_pass(gdn, hidden_rows, state, passes):
    """The per-pass reference (T1's GDN attention inside a row group): ``forward_rows`` + the commit per pass on its
    rows, the outputs concatenated."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    width = int(hidden_rows.shape[3])
    outputs = []
    try:
        for rows_state, padding, start in passes:
            tile_rows = rows_state.constants.tile_rows
            piece = ttnn.slice(hidden_rows, (0, 0, start, 0), (1, 1, start + tile_rows, width), memory_config=dram)
            result = gdn.forward_rows(piece, state, rows_state, padding=padding)
            _release(piece)
            if padding is not None:
                gdn.commit_rows_padded(state, rows_state, result.final_state, padding)
            else:
                gdn.commit_rows_full(state, rows_state, result.final_state)
            outputs.append(ttnn.clone(result.hidden_rows, memory_config=dram))
        return ttnn.concat(outputs, dim=2, memory_config=dram)
    finally:
        _release(*outputs)


def passes_admit(hidden_rows, passes) -> bool:
    """The state-free part of :func:`admits` (the row-group warm has no GDN state): every pass a full-size slab rows
    state carrying the fused slab body's constants, with a padding the slab body admits, the passes covering the row
    group's rows in order."""

    covered = 0
    for rows_state, padding, start in passes:
        if start != covered or slab.buffers_of(rows_state) is None or not slab.qualifies(rows_state):
            return False
        tile_rows = int(rows_state.constants.tile_rows)
        if padding is not None:
            real = int(getattr(padding, "real", 0))
            if getattr(padding, "tile_rows", None) != tile_rows or real % TILE or not TILE <= real < tile_rows:
                return False
        covered += tile_rows
    return covered == int(hidden_rows.shape[2]) and len(passes) > 1


def admits(gdn, hidden_rows, state, passes) -> bool:
    """:func:`passes_admit` plus the slab body's state contract (the single-lane fp32 recurrent state)."""

    if not passes_admit(hidden_rows, passes):
        return False
    return all(slab.admits(gdn, None, rows_state, state, padding=padding) for rows_state, padding, _start in passes)


register(
    FusedKernel(
        name=NAME,
        replaces="the per-pass GDN attention inside a row group (hidden all-gather, column-block in-projection with "
        "its weight slices and concat, out weight copy, out-projection and reduce-scatter per pass, the persistent "
        "output copy, clone and concat, the five-op history commit) with the projections and the collectives over the "
        "row group and gdn_pre_rows / the chunk prims / gdn_post_rows per pass at row offsets",
        tolerance=BITWISE,
        fused=row_group_body,
        composed=row_group_body_per_pass,
        admits=admits,
        gate=None,
    )
)
