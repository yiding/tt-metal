# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gdn_slab_rows``: a full prefill-slab GDN pass with fused input preparation and gated epilogue.

The composed slab body (``ttnn/gdn.py``: ``_project_rows``, ``_shifted_rows_slab``, ``_causal_conv_rows``,
``_make_chunk_inputs``, ``chunk_gated_delta_rule``, ``_gate_and_project_rows``) spends most of its device time moving
data: the row-major FIR shifts of the whole ``[T, q|k|v]`` block, the conv eltwise passes, the GQA expand matmul, the
padded ``[1, T, 12, 128]`` token-major q / k (heads padded to a whole tile) with their norms, and inside the composite
the permutes back to head-major. This body runs instead:

1. the slab in-projection (unchanged) and the q|k|v landing in ``rows_state.qkv`` (the commit's history reads it);
2. ``gdn_pre_rows`` over the slab's ``NC = T / 32`` tile rows: the FIR row shifts (exact 0/1 tile matmuls), the conv,
   SiLU, the q / k RMS norm and scales (q twice: the chain's fold and the composite's), v, beta, g and the z sigmoid,
   each as the chain op's own LLK sequence with one pack per op. q / k land head-major per chunk
   (``[H, NC, 32, 128]``), the layout the chunk prims read; with ``token_major_gates`` beta / g land token-major
   ``[1, T, H]`` (what the composite hands the prims) and with ``chain_softplus`` g uses ``ttnn.softplus``'s LLK;
3. the chunk recurrence through the same prims, with the same arguments and path choice, as
   ``ttnn.transformer.chunk_gated_delta_rule`` dispatches for rank-4 q / k, flat v and this geometry (:func:`chunk`),
   minus its head-split permutes (the producer already wrote that layout);
4. ``gdn_post_rows``' cast and gated RMS norm (token-major gated rows), then the slab out-projection and
   reduce-scatter (unchanged, ``GDN._slab_out_project``).

Every arithmetic step keeps the chain's ops, operand order, precision points and accumulation, so the class is
BITWISE (tests/test_gdn_slab_rows_device.py: the body's output rows and final state against the composed body on the
same inputs). A padded slab (the streamed prefill's last pass) runs the same body with ``gdn_pre_rows``' row count set
to its real rows (tests/test_gdn_slab_rows_device.py's padded case, against the masked chain); the 128-row chunk and
the 32-row forms keep their own bodies.
"""

from __future__ import annotations

import os

import ttnn

from . import gdn_post_rows as post
from . import gdn_pre_rows as pre
from . import gdn_rows_wrap as wrap
from . import program as fp
from .registry import BITWISE, FusedKernel, enabled, register

NAME = "gdn_slab_rows"
# A full slab lands only its last q|k|v tile for the commit (W33); QWEN38_GDN_SLAB_LAND_QKV=1 lands the whole qkv.
LAND_LAST_TILE = os.environ.get("QWEN38_GDN_SLAB_LAND_QKV") != "1"

TILE = pre.TILE  # 32: the recurrence's chunk size
HEADS = pre.HEADS  # value heads per device (12 / 24 / 48 at TP4 / TP2 / TP1)
HEAD_DIM = pre.HEAD_DIM  # 128
VALUE_WIDTH = pre.VALUE_WIDTH
QK_SCALE = pre.QK_SCALE  # the composite's scale (gdn.py passes HEAD_DIM ** -0.5)
BF16, FP32 = ttnn.bfloat16, ttnn.float32
_TRANSFORMER = ttnn._ttnn.operations.transformer


def _release(*tensors) -> None:
    for tensor in tensors:
        if tensor is not None and tensor.is_allocated():
            ttnn.deallocate(tensor)


class Buffers:
    """The per-layer constants of the slab body (the layer's dt_bias / neg_exp_A tiles and the shared selection and
    scalar tiles), allocated with the slab rows state and freed with it. The pass buffers are per call."""

    __slots__ = ("pre_constants", "pre_selects", "pre_scalars", "post_scalars")

    def __init__(self, *, pre_constants, pre_selects, pre_scalars, post_scalars):
        self.pre_constants, self.pre_selects, self.pre_scalars = pre_constants, pre_selects, pre_scalars
        self.post_scalars = post_scalars

    def deallocate(self) -> None:
        _release(self.pre_constants, self.pre_selects, self.pre_scalars, self.post_scalars)


def geometry_admitted() -> bool:
    """The pre / post programs' head geometry is the process width's (the 32-row wrap's own check)."""

    return wrap.geometry_admitted()


def qualifies(rows_state) -> bool:
    """A slab rows state (2048 / 512 rows, every row real) on device tensors; shapes only."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import is_slab_rows

    if not geometry_admitted():
        return False
    constants = getattr(rows_state, "constants", None)
    if constants is None:
        return False
    if not callable(getattr(getattr(rows_state, "v", None), "buffer_address", None)):
        return False
    tile_rows = getattr(constants, "tile_rows", 0)
    return is_slab_rows(tile_rows) and getattr(constants, "rows", 0) == tile_rows and tile_rows % TILE == 0


def attach(gdn, rows_state, environ=None) -> Buffers | None:
    """Upload the layer's constants onto a slab rows state; None when the kernel is off or the state does not qualify.
    Called from ``allocate_rows_state`` (before the warm pass and any capture)."""

    environ = os.environ if environ is None else environ
    if not enabled(NAME, environ) or not qualifies(rows_state):
        return None
    mesh = gdn.mesh_device
    constants, selects, scalars = pre.upload_constants(mesh, gdn.weights.dt_bias, gdn.weights.neg_exp_A)
    buffers = Buffers(
        pre_constants=constants, pre_selects=selects, pre_scalars=scalars, post_scalars=post.scalar_tensor(mesh)
    )
    rows_state.slab_buffers = buffers
    return buffers


def buffers_of(rows_state) -> Buffers | None:
    return getattr(rows_state, "slab_buffers", None)


# ---------------------------------------------------------------------------------------------- the recurrence


def chunk(q_c, k_c, v, g, beta, initial_state, chunk_tiles, *, rows_total: int, final_in_place: bool = False):
    """``chunk_gated_delta_rule(q, k, v, g, beta, scale=QK_SCALE, initial_state, output_final_state=True,
    chunk_size=32, output_head_major=True, eye/tril/ones/masks)`` for rank-4 token-major q / k (already l2-normalized
    and GQA-expanded), flat v and token-major g / beta, with its head-split already done by the producer.

    The composite (ttnn/cpp/.../chunk_gated_delta_rule.cpp) for these inputs: ``q = permute(q) * scale``,
    ``k = permute(k)`` reshaped to ``[BH, NC, C, D]`` (``q_c`` / ``k_c`` here: gdn_pre_rows writes exactly those bits),
    v flat and g / beta token-major as they are, ``s0 = initial_state`` as ``[BH, K, V]``, the HiFi4 / fp32-accumulate
    config, then the fused prim (in waves) when its cost model says it pays or the heads exceed the grid, else the
    phased prep + scan; the head-major output ``[BH, NC, C, V]`` read as ``[BH, T, V]``. This replays that dispatch on
    the same prims with the same arguments. Returns ``(output [H, T, 128] fp32, final_state [1, H, 128, 128] fp32)``.

    ``final_in_place`` (T4's row-group passes): the fused prim writes the final state over ``initial_state`` itself
    (returned as the final state). Safe because receiver core (h, v) reads only its own V-slice of head h's initial
    state, once at its start, and writes the same slice of the final state at its end (reader_chunk_gdn_scan.cpp /
    writer_chunk_gdn_scan.cpp); the arithmetic is the same launch's, so the bits are. Only on the one-wave fused path:
    elsewhere the result is copied into ``initial_state``.
    """

    heads, chunks, chunk_rows, dim = tuple(int(d) for d in q_c.shape)
    if chunk_rows != TILE or chunks * TILE != rows_total or tuple(k_c.shape) != tuple(q_c.shape):
        raise ValueError(f"q_c / k_c must be [H, {rows_total // TILE}, {TILE}, D], got {q_c.shape} / {k_c.shape}")
    eye, tril, ones, masks = chunk_tiles
    v_flat = ttnn.reshape(v, (1, rows_total, heads * dim))
    s0 = ttnn.reshape(initial_state, (heads, dim, dim))
    mesh = q_c.device()
    grid = mesh.compute_with_storage_grid_size()
    vt = dim // TILE
    waves, _t_fused, _t_phased, fused_pays = _TRANSFORMER.chunk_gdn_fused_wave_plan(grid.x, grid.y, heads, chunks, vt)
    common = dict(
        chunk_size=TILE,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        v_flat=True,
        HV=heads,
        qk_norm=False,
        scale=QK_SCALE,
        qk_flat=False,
        Hk=heads,
    )
    if waves and (fused_pays or heads > grid.x * grid.y):
        config = ttnn.ChunkGdnFusedProgramConfig()
        tensors = (q_c, k_c, v_flat, g, beta, eye, tril, ones, masks, s0)
        if len(waves) == 1 and final_in_place:
            o_c = fp.allocate((heads, chunks, TILE, dim), FP32, ttnn.TILE_LAYOUT, mesh)
            _TRANSFORMER.chunk_gdn_fused(
                *tensors,
                output_final_state=True,
                program_config=config,
                num_heads=heads,
                head_offset=0,
                o_out=o_c,
                final_state_out=s0,
                **common,
            )
            return ttnn.reshape(o_c, (heads, rows_total, dim)), initial_state
        if len(waves) == 1:
            o_c, final = _TRANSFORMER.chunk_gdn_fused(*tensors, output_final_state=True, program_config=config, **common)
        else:
            o_c = fp.allocate((heads, chunks, TILE, dim), FP32, ttnn.TILE_LAYOUT, mesh)
            final = fp.allocate((heads, dim, dim), FP32, ttnn.TILE_LAYOUT, mesh)
            offset = 0
            for wave in waves:
                _TRANSFORMER.chunk_gdn_fused(
                    *tensors,
                    output_final_state=True,
                    program_config=config,
                    num_heads=int(wave),
                    head_offset=offset,
                    o_out=o_c,
                    final_state_out=final,
                    **common,
                )
                offset += int(wave)
    else:
        prep = _TRANSFORMER.chunk_gdn_prep(
            q_c, k_c, v_flat, g, beta, eye, tril, ones, masks, prep_serial=False, **common
        )
        o_c, final = _TRANSFORMER.chunk_gdn_scan(
            *prep,
            s0,
            chunk_size=TILE,
            output_final_state=True,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            use_mcast=True,
            force_serial=False,
        )
        _release(*prep)
    output = ttnn.reshape(o_c, (heads, rows_total, dim))
    final_state = ttnn.reshape(final, (1, heads, dim, dim))
    if final_in_place:
        ttnn.copy(final_state, initial_state)
        _release(final_state)
        return output, initial_state
    return output, final_state


# ------------------------------------------------------------------------------------------------- the two bodies


def rows_body_chain(gdn, full_hidden, rows_state, state, *, full_tile: bool = False, padding=None):
    """The composed rows body from ``ttnn/gdn.py`` (every form, every row count); a padded long pass (``padding``)
    masks its chunk inputs with the pass's row masks (rows ``padding.real ..``: an identity update)."""

    z, a, b = gdn._project_rows(full_hidden, rows_state)
    conv = gdn._causal_conv_rows(rows_state)
    gdn._make_chunk_inputs(conv, a, b, rows_state, padding=padding)
    recurrent_output, final_state = gdn._chunk_rows(rows_state, initial_state=state.recurrent)
    output = gdn._gate_and_project_rows(recurrent_output, z, full_hidden, rows_state, full_tile=full_tile)
    return output, final_state


def rows_body_slab(gdn, full_hidden, rows_state, state, *, full_tile: bool = False, padding=None):
    """The fused slab body: in-projection, qkv landing, ``gdn_pre_rows``, the chunk prims, ``gdn_post_rows``,
    out-projection. ``rows_state.q`` / ``k`` / ``beta`` / ``g`` are not written (the pass's own buffers are).

    A padded pass (``padding``: the streamed prefill's last slab, ``padding.real`` real rows, a multiple of 32) runs
    ``gdn_pre_rows`` with ``rows = padding.real``: its writers zero q / k / beta / g of every tile row at or past it and
    its v row mask is the pass's (``+0``, the chain's ``x * row_mask`` multiplies), so the pad rows' updates are the
    identity and the final state is the state after the last real row, as in the masked chain."""

    buffers = buffers_of(rows_state)
    tile_rows = rows_state.constants.tile_rows
    real = tile_rows if padding is None else int(padding.real)
    # Q4c: a padding with a rows word (the traced padded bodies' persistent padding) hands the program the word, so a
    # captured body reads each replay's real rows from device; the value and the arithmetic are the same
    rows_arg = real if padding is None or getattr(padding, "rows_word", None) is None else padding.rows_word
    chunks = tile_rows // TILE
    mesh = gdn.mesh_device
    projected = gdn._project_rows_linear(full_hidden, rows_state)
    dram = ttnn.DRAM_MEMORY_CONFIG
    _release(rows_state.qkv_last_tile)
    rows_state.qkv_last_tile = None
    if padding is None and LAND_LAST_TILE:
        # a full slab's commit reads only the last q|k|v row tile (its history rows T-3..T-1): land that tile alone
        # (W33; the whole-qkv landing was one T x 5120 copy per layer and slab), commit_rows_full takes it
        from models.demos.blackhole.qwen38_flash_next.ttnn.gdn import QKV_WIDTH_PER_DEVICE

        rows_state.qkv_last_tile = ttnn.slice(
            projected, (0, 0, tile_rows - TILE, 0), (1, 1, tile_rows, QKV_WIDTH_PER_DEVICE), memory_config=dram
        )
    else:
        gdn._land_rows_qkv(projected, rows_state)  # the padded commit selects rows real-3..real-1 of qkv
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
        rows=rows_arg,
        token_major_gates=True,
        chain_softplus=True,
    )
    constants = rows_state.constants
    recurrent_output, final_state = chunk(
        q_c,
        k_c,
        rows_state.v,
        g,
        beta,
        state.recurrent,
        (constants.eye, constants.tril, constants.ones, constants.masks),
        rows_total=tile_rows,
    )
    _release(q_c, k_c, beta, g)
    recurrent_output, final_state = gdn._validate_chunk_rows(
        recurrent_output, final_state, rows_state, state.recurrent, tile_rows
    )
    o16 = fp.allocate((HEADS, tile_rows, HEAD_DIM), BF16, ttnn.TILE_LAYOUT, mesh, dram)
    post.post_cast(recurrent_output, o16)
    _release(recurrent_output)
    gated = fp.allocate((1, 1, tile_rows, VALUE_WIDTH), BF16, ttnn.TILE_LAYOUT, mesh, dram)
    post.post_norm(o16, sig, gdn.weights.norm, buffers.post_scalars, projected, gated, None, history=False)
    _release(o16, sig, projected)
    fp.stamp_topology(gated, rows_state.v, shard_dim=3)
    output = gdn._slab_out_project(gated, full_hidden, rows_state)  # consumes gated
    _release(full_hidden)
    return gdn._rows_output_tile(output, rows_state, full_tile=full_tile), final_state


def admits(gdn, full_hidden, rows_state, state, *, full_tile: bool = False, padding=None) -> bool:
    """A qualifying slab rows state carrying the body's constants, the single-lane fp32 recurrent state, and the
    rows form of the pass (no full-tile output: that is the 32-row form's option); a padding, when given, built for
    the slab's rows with whole real tile rows."""

    if full_tile or buffers_of(rows_state) is None or not qualifies(rows_state):
        return False
    if padding is not None:
        real, tile_rows = int(getattr(padding, "real", 0)), int(rows_state.constants.tile_rows)
        if getattr(padding, "tile_rows", None) != tile_rows or real % TILE or not TILE <= real < tile_rows:
            return False
    recurrent = getattr(state, "recurrent", None)
    if recurrent is None:
        return False
    try:
        return tuple(recurrent.shape) == (1, HEADS, HEAD_DIM, HEAD_DIM) and recurrent.dtype == FP32
    except (AttributeError, TypeError):
        return False


register(
    FusedKernel(
        name=NAME,
        replaces="the GDN prefill-slab FIR shifts, conv, chunk inputs (GQA expand, padded q/k reshape, norms, gates), "
        "the composite's head-split permutes and the gated epilogue with gdn_pre_rows, the chunk prims and "
        "gdn_post_rows",
        tolerance=BITWISE,
        fused=rows_body_slab,
        composed=rows_body_chain,
        admits=admits,
        gate=None,
    )
)
