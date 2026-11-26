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
schedule (tests/test_gdn_body_device.py; the streamed bench's logits). The span scan (the ``gdn_scan`` port) and the
per-pass body's core-op prims apply the same exact state decay (W49, ``QWEN38_GDN_SCAN_DECAY=sfpu``, the default; the
core op carries the same fix); ``split`` / ``matmul`` select W48's split decay / the old truncating decay in the port
only, which breaks the equality. TP2 (the speed target); TP1 keeps the per-pass
schedule (row groups are off there). ``QWEN38_FUSED_OFF=gdn_body`` restores the per-pass GDN attention inside the
row-group schedule (kept until T8).
"""

from __future__ import annotations

import os

import ttnn

from .. import gdn_post_rows as post
from .. import gdn_pre_rows as pre
from .. import gdn_scan
from .. import gdn_slab_rows as slab
from .. import program as fp
from ..registry import BITWISE, FusedKernel, register

NAME = "gdn_body"
TILE = pre.TILE
HEADS, HEAD_DIM, VALUE_WIDTH = pre.HEADS, pre.HEAD_DIM, pre.VALUE_WIDTH
BF16, FP32 = ttnn.bfloat16, ttnn.float32
# T4b (P5 / P6): the per-pass body runs over SPANS of consecutive passes of one form, up to this many rows each: one
# gdn_pre_rows, one chunk scan, one post_cast and one post_norm per span instead of per pass. 0 = per pass (T4).
SPAN_ROWS_ENV = "QWEN38_GDN_SPAN_ROWS"
DEFAULT_SPAN_ROWS = 8192


def span_rows(environ=None) -> int:
    """The configured span size in rows (a multiple of the 2048-row slab, or 0: the T4 per-pass body)."""

    environ = os.environ if environ is None else environ
    raw = str(environ.get(SPAN_ROWS_ENV, DEFAULT_SPAN_ROWS)).strip().lower()
    if raw in ("0", "off", "pass", ""):
        return 0
    value = int(raw)
    if value <= 0 or value % 2048:
        raise ValueError(f"{SPAN_ROWS_ENV} must be 0 or a positive multiple of 2048, got {raw!r}")
    return value


SCAN_ENV = "QWEN38_GDN_SCAN"


def scan_port(environ=None) -> bool:
    """Whether a span's scan is the model-dir port with the cast fused (:mod:`..gdn_scan`, the default) or the core op
    ``chunk_gdn_fused`` + ``post_cast`` (``QWEN38_GDN_SCAN=core``): bitwise the same under the default
    QWEN38_GDN_SCAN_DECAY=sfpu (the core op's own exact decay, W49)."""

    environ = os.environ if environ is None else environ
    raw = str(environ.get(SCAN_ENV, "port")).strip().lower()
    if raw in ("port", "1", "on", ""):
        return True
    if raw in ("core", "0", "off"):
        return False
    raise ValueError(f"{SCAN_ENV} must be port or core, got {raw!r}")


SCAN_NV_ENV = "QWEN38_GDN_SCAN_NV"
DEFAULT_SCAN_NV = 2


def scan_nv(environ=None) -> int:
    """Receivers per head of the span scan (the port's pinned geometry; 0 = the op's cost-model pick). The model picks
    1 receiver per head from 128 chunks up (106 producers), which measures 0.38-0.40 ms per 2048 rows at 8192 / 16384
    rows; 2 receivers (82 producers, the model's own pick at 64 chunks) 0.31-0.32 ms (tests/test_gdn_scan_device.py).
    Scheduling only: the bits are the same (each receiver computes its V-slice of the same tiles)."""

    environ = os.environ if environ is None else environ
    value = int(str(environ.get(SCAN_NV_ENV, DEFAULT_SCAN_NV)).strip() or 0)
    if value not in (0, 1, 2, 4):
        raise ValueError(f"{SCAN_NV_ENV} must be 0, 1, 2 or 4, got {value}")
    return value


def _scan(q_c, k_c, v, g, beta, constants, s0, rows: int, port: bool):
    """The span's recurrence from ``s0`` (``[1, H, 128, 128]`` fp32, final state written in place) to the bf16
    recurrent output ``[H, rows, 128]``. Returns (o16, owner): ``owner`` is the tensor to free once o16 is consumed
    (o16 may be a view of it)."""

    eye, tril, ones, masks = constants.eye, constants.tril, constants.ones, constants.masks
    dram = ttnn.DRAM_MEMORY_CONFIG
    mesh = q_c.device()
    if port:
        o_c = fp.allocate((HEADS, rows // TILE, TILE, HEAD_DIM), BF16, ttnn.TILE_LAYOUT, mesh, dram)
        state = ttnn.reshape(s0, (HEADS, HEAD_DIM, HEAD_DIM))
        flat = ttnn.reshape(v, (1, rows, VALUE_WIDTH))
        gdn_scan.run(
            q_c, k_c, flat, g, beta, eye, tril, ones, masks, state, o_c, state, scale=slab.QK_SCALE, nv=scan_nv()
        )
        o16 = ttnn.reshape(o_c, (HEADS, rows, HEAD_DIM))
        for view, base in ((state, s0), (flat, v), (o16, o_c)):
            if view.buffer_address() != base.buffer_address():  # the reshapes are views (no copy to leak)
                raise RuntimeError("a gdn_scan reshape is not a view")
        return o16, o_c
    output, final_state = slab.chunk(
        q_c, k_c, v, g, beta, s0, (eye, tril, ones, masks), rows_total=rows, final_in_place=True
    )
    if final_state.buffer_address() != s0.buffer_address():
        raise RuntimeError("the span's scan did not write its final state in place")
    try:
        o16 = fp.allocate((HEADS, rows, HEAD_DIM), BF16, ttnn.TILE_LAYOUT, mesh, dram)
        post.post_cast(output, o16)
    finally:
        _release(output)
    return o16, o16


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


def split_spans(passes, limit: int) -> list[tuple]:
    """The passes in order, cut into spans of consecutive passes of ONE form (one rows state: its history tile is
    the conv history every pass of the form reads and writes) holding at most ``limit`` rows each; a padded pass
    closes its span (it is the prompt's last). ``limit`` 0: one pass per span (the T4 body)."""

    spans: list[list] = []
    rows = 0
    for item in passes:
        rows_state, padding, _start = item
        tile_rows = int(rows_state.constants.tile_rows)
        if (
            spans
            and limit
            and spans[-1][0][0] is rows_state
            and spans[-1][-1][1] is None
            and rows + tile_rows <= limit
        ):
            spans[-1].append(item)
            rows += tile_rows
        else:
            spans.append([item])
            rows = tile_rows
    return [tuple(span) for span in spans]


def span_sizes(group_rows: int, slab_rows: int, limit: int) -> tuple[int, ...]:
    """The span row counts :func:`split_spans` makes of a row group of ``group_rows`` rows of one ``slab_rows`` form
    (padded or not: a padded pass is the last one, so the cut is the same)."""

    count = group_rows // slab_rows
    per = max(1, limit // slab_rows) if limit else 1
    sizes = [per * slab_rows] * (count // per)
    if count % per:
        sizes.append((count % per) * slab_rows)
    return tuple(sizes)


def _span_buffers(mesh, rows: int):
    """The span's pre outputs: q_c / k_c head-major ``[H, NC, 32, 128]``, v and sig token-major ``[1, 1, S, V]``,
    beta / g token-major ``[1, S, H]`` (the slab body's layouts at S rows)."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    chunks = rows // TILE
    return (
        fp.allocate((HEADS, chunks, TILE, HEAD_DIM), BF16, ttnn.TILE_LAYOUT, mesh, dram),
        fp.allocate((HEADS, chunks, TILE, HEAD_DIM), BF16, ttnn.TILE_LAYOUT, mesh, dram),
        fp.allocate((1, 1, rows, VALUE_WIDTH), BF16, ttnn.TILE_LAYOUT, mesh, dram),
        fp.allocate((1, rows, HEADS), FP32, ttnn.TILE_LAYOUT, mesh, dram),
        fp.allocate((1, rows, HEADS), FP32, ttnn.TILE_LAYOUT, mesh, dram),
        fp.allocate((1, 1, rows, VALUE_WIDTH), BF16, ttnn.TILE_LAYOUT, mesh, dram),
    )


def span_body(gdn, projected, gated, span, state) -> None:
    """A span of consecutive passes of one form (:func:`split_spans`) from the row group's projection ``projected``,
    committed: ONE ``gdn_pre_rows`` over the span's rows (the conv history at the span's first row is the form's
    history tile; at every later pass boundary it is the previous tile row of the projection itself, the rows the
    per-pass body's history tile holds: the FIR shifts are exact 0/1 selections either way), ONE chunk scan from the
    committed state through all the span's chunks with the final state written in place (the per-pass scans chain
    their fp32 states through DRAM bit for bit: the per-chunk prep does not read the state), ONE post_cast and ONE
    post_norm writing the gated rows (and, when the span ends on a full pass, the next history tile).

    A padded last pass: its rows past ``padding.real`` are zeroed by the pre program (``rows`` = the span's real rows,
    an identity update in the scan), its q|k|v rows land in ``rows_state.qkv`` and the history is the padded commit's
    exact 0/1 selection of rows real-3 .. real-1."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.gdn import QKV_WIDTH_PER_DEVICE

    rows_state = span[0][0]
    buffers = slab.buffers_of(rows_state)
    tile_rows = int(rows_state.constants.tile_rows)
    start = int(span[0][2])
    rows = tile_rows * len(span)
    padding = span[-1][1]
    for index, (item_state, item_padding, item_start) in enumerate(span):
        if item_state is not rows_state or int(item_start) != start + index * tile_rows:
            raise ValueError("a GDN span is consecutive passes of one form")
        if item_padding is not None and index != len(span) - 1:
            raise ValueError("only a span's last pass may be padded")
    real = rows if padding is None else rows - tile_rows + int(padding.real)
    if start % TILE:
        raise ValueError(f"a GDN span starts on a tile row, got row {start}")
    base = start // TILE
    mesh = gdn.mesh_device
    dram = ttnn.DRAM_MEMORY_CONFIG
    _release(rows_state.qkv_last_tile)
    rows_state.qkv_last_tile = None
    if padding is not None:
        last = start + rows - tile_rows
        landed = ttnn.slice(
            projected, (0, 0, last, 0), (1, 1, last + tile_rows, QKV_WIDTH_PER_DEVICE), output_tensor=rows_state.qkv
        )
        if landed.buffer_address() != rows_state.qkv.buffer_address():
            raise RuntimeError("the span's padded pass q|k|v rows did not land in the persistent qkv")
    q_c = k_c = v = beta = g = sig = owner = None
    port = scan_port()
    try:
        q_c, k_c, v, beta, g, sig = _span_buffers(mesh, rows)
        pre.run(
            projected,
            rows_state.history,
            gdn.weights.conv_taps,
            buffers.pre_constants,
            buffers.pre_selects,
            buffers.pre_scalars,
            q_c,
            k_c,
            v,
            beta,
            g,
            sig,
            rows=real,
            token_major_gates=True,
            chain_softplus=True,
            row_base=base,
            tile_rows=rows,
        )
        fp.stamp_topology(v, rows_state.v, shard_dim=3)
        o16, owner = _scan(q_c, k_c, v, g, beta, rows_state.constants, state.recurrent, rows, port)
        _release(q_c, k_c, v, beta, g)
        q_c = k_c = v = beta = g = None
        gdn._validate_chunk_rows(o16, state.recurrent, rows_state, state.recurrent, rows)
        full = padding is None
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
    finally:
        _release(q_c, k_c, v, beta, g, sig, owner)
    if padding is None:
        fp.stamp_topology(rows_state.history, rows_state.v, shard_dim=3)
    else:
        gdn.commit_rows_padded_history(rows_state, padding)
    state.validate()


def run_passes(gdn, projected, gated, passes, state, limit: int | None = None) -> None:
    """Every pass of a row group in order: spans of up to ``limit`` rows (default :func:`span_rows`) through
    :func:`span_body`, or the T4 per-pass :func:`pass_body` when the span size is 0."""

    limit = span_rows() if limit is None else int(limit)
    if not limit:
        for rows_state, padding, start in passes:
            pass_body(gdn, projected, gated, int(start), rows_state, state, padding)
        return
    for span in split_spans(passes, limit):
        span_body(gdn, projected, gated, span, state)


def warm_span_programs(gdn, projected, gated, rows_state, sizes) -> None:
    """Compile the span programs for every span row count in ``sizes`` on scratch tensors (no GDN state touched):
    ``gdn_pre_rows`` at S rows, the scan with its final state in place, post_cast, and post_norm with and without its
    history output (a span ending on a full pass / on the padded last pass)."""

    constants = rows_state.constants
    buffers = slab.buffers_of(rows_state)
    mesh = gdn.mesh_device
    dram = ttnn.DRAM_MEMORY_CONFIG
    for rows in sorted(set(int(size) for size in sizes)):
        q_c = k_c = v = beta = g = sig = s0 = history = owner = None
        try:
            q_c, k_c, v, beta, g, sig = _span_buffers(mesh, rows)
            history = fp.allocate(tuple(rows_state.history.shape), BF16, ttnn.TILE_LAYOUT, mesh, dram)
            ttnn.copy(rows_state.history, history)
            pre.run(
                projected,
                history,
                gdn.weights.conv_taps,
                buffers.pre_constants,
                buffers.pre_selects,
                buffers.pre_scalars,
                q_c,
                k_c,
                v,
                beta,
                g,
                sig,
                rows=rows,
                token_major_gates=True,
                chain_softplus=True,
                row_base=0,
                tile_rows=rows,
            )
            s0 = fp.allocate((1, HEADS, HEAD_DIM, HEAD_DIM), FP32, ttnn.TILE_LAYOUT, mesh, dram)
            o16, owner = _scan(q_c, k_c, v, g, beta, constants, s0, rows, scan_port())
            for full in (True, False):
                post.post_norm(
                    o16,
                    sig,
                    gdn.weights.norm,
                    buffers.post_scalars,
                    projected,
                    gated,
                    history if full else None,
                    history=full,
                )
        finally:
            _release(q_c, k_c, v, beta, g, sig, s0, history, owner)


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
