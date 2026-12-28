# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 GDP prefill glue (N7 #3): pre / post row programs around `ttnn.transformer.chunk_gated_delta_rule`.

Per span of n <= PREFILL_SPAN tokens (row-tile aligned start tb0 = c0 / 32), per card (H heads):
  pre rows   P bf16 [1, 1, T, C + 64H] (q | k | v | z), db bf16 [1, 1, T, 64], the bf16 conv window [1, 1, 3, C],
             taps, gate constants -> the op's flat interleaved inputs over 3Np rows (Np = n rounded up to 32):
             row 3t + i = householder step i of token t (k_ti, v_ti, beta_ti; q_t at i = 2; log decay at i = 0),
             plus the next conv window (win_out; the caller copies it into the state after the span).
  chunk op   flat rank-3 path: raw bf16 q / k (l2 norm and dk^-0.5 in-kernel), num_key_heads = H, chunk 32,
             head-major fp32 o [H, 3Np, 64], final state S^T [1, H, 128, 64] fp32.
  post rows  o rows 3t + 2, z, o_norm -> the gated RMS norm out bf16 [1, 1, T, 64H] (wo's input).
Units are (row tile b of the span, head h), dealt to the grid in runs. Padding tokens get zero q / k / v and
beta = g = 0, so the state passes them unchanged. The kernels are in safe Rust (rust.py, kernels/*.rs).
"""

from __future__ import annotations

import torch
import ttnn

from models.demos.blackhole.nc95.tt import fused as F
from models.demos.blackhole.nc95.tt.fused.gdp_prefill import rust
from models.demos.blackhole.nc95.tt.fused.rust_toolchain import refuse

BF16, FP32 = ttnn.bfloat16, ttnn.float32
DK, DV, NH = 128, 64, 3
# Cores per head that carry the state through the chunk op's steps of 32 rows. Left to itself, ttnn takes 1, by a table
# (t_step_us) with 2.63 us per step for 1 core and 3.17 for 2. Measured with 12 heads on Blackhole it is 4.07 and 2.34: a
# span of 2048 tokens takes 507 us with 2 cores and 810 with 1, every size is shorter with 2, and the bits are the same
# (28 Dec 2026, note "nc95 recurrence of prompts in rust"). Can go once ttnn's own choice is 2.
STATE_CORES = 2


def supported(heads: int, db) -> bool:
    """The kernels read two db tiles (decay | beta logits within 64 columns)."""
    return heads + NH * heads <= 64 and int(tuple(db.padded_shape)[-1]) == 64


def pre(P, db, win, taps, gc, win_out, q, k, v, g, beta, *, heads: int, tb0: int, n: int, real: int | None = None, front: int = 0):
    """N32: `real` (<= n, default n) real tokens of the span's n rows, a run-time argument (one program for all n): rows past
    it get zero q / k / v / g / beta (identity updates); real 0 leaves win_out unwritten.
    N34: `front` (< 32, runtime): rows < front are history already in the state (a continuation from a position not on
    the tile grid): zero outputs, and row `front`'s conv reads the window as its previous rows."""
    real = n if real is None else real
    assert 0 <= real <= n and 0 <= front < 32 and (front == 0 or (tb0 == 0 and real > front)), (real, n, front, tb0)
    rows = -(-n // 32)
    refuse("gdp_prefill.pre", rust.unsupported_pre(heads=heads, columns=int(tuple(win.shape)[-1]), width=int(tuple(db.padded_shape)[-1]), rows=rows,
                                                   q_rows=int(tuple(q.padded_shape)[-2]) // 32))
    rust.pre(P, db, win, taps, gc, win_out, q, k, v, g, beta, heads=heads, tb0=tb0, rows=rows, real=real, front=front)


def post(o, P, o_norm, out, *, heads: int, tb0: int, n: int, C: int, real: int | None = None, front: int = 0):
    """real, front: as pre's. The rows of all other tokens are 0."""
    real, rows = n if real is None else real, -(-n // 32)
    refuse("gdp_prefill.post", rust.unsupported_post(dv=DV, rows=rows, o_rows=int(tuple(o.padded_shape)[-2]) // 32))
    rust.post(o, P, o_norm, out, heads=heads, tb0=tb0, rows=rows, z=C // 32, real=real, front=front)


def flat_inputs(mesh, heads: int, n: int):
    """The chunk op's flat inputs for n tokens: q, k, v bf16 and g, beta fp32 over 3 * ceil32(n) rows."""
    R = 3 * (-(-n // 32) * 32)
    return (F.allocate([1, R, heads * DK], BF16, ttnn.TILE_LAYOUT, mesh),
            F.allocate([1, R, heads * DK], BF16, ttnn.TILE_LAYOUT, mesh),
            F.allocate([1, R, heads * DV], BF16, ttnn.TILE_LAYOUT, mesh),
            F.allocate([1, R, heads], FP32, ttnn.TILE_LAYOUT, mesh),
            F.allocate([1, R, heads], FP32, ttnn.TILE_LAYOUT, mesh))


def constants(mesh) -> dict:
    """The chunk op's four constant tensors (six fp32 tiles on each card) as it makes them itself: the unit, lower
    triangular and all-one tile, and the masks of three quadrants. Without them it uploads them in every call. The model makes
    them once, before any recording, and nothing frees them."""
    i = torch.arange(32)
    top, left = (i < 16).view(32, 1), (i < 16).view(1, 32)
    x = dict(eye=torch.eye(32), tril=torch.ones(32, 32).tril(), ones=torch.ones(32, 32),
             masks=torch.cat([top & left, ~top & ~left, ~top & left], dim=1).float())
    host = {n: ttnn.from_torch(t.reshape(1, 1, 32, -1).contiguous(), dtype=FP32, layout=ttnn.TILE_LAYOUT,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)) for n, t in x.items()}
    return {n: ttnn.to_device(t, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG) for n, t in host.items()}  # made into tiles here, not by a program on the card


def run(P, db, win, taps, gc, o_norm, S, *, heads: int, span: int, out=None, real: int | None = None, front: int = 0,
        const: dict | None = None):
    """The whole prefill mixer of one GDP layer over P's T tokens in spans of `span` (a multiple of 32) tokens.
    win (bf16 [1, 1, 3, C]) and S (fp32 [1, H, 128, 64]) are the fused state, updated in place. Returns out.
    N32: `real` (default T) = the real tokens of a fixed row form of T rows; the rest are pad rows with identity state
    updates (zero q / k / v, beta = g = 0), the next conv window comes from the last real rows, and their out rows are
    the gated norm of a zero o (0). The same programs serve every `real` (run-time argument).
    N34: `front` (< 32) rows at the start are history (a continuation from a position off the tile grid; `real` counts
    them): identity updates, zero out rows, and the first real row's conv reads the state's window (pre).
    const: `constants`, or None (tools): the op uploads its own."""
    assert span % 32 == 0
    mesh = P.device()
    T = int(tuple(P.shape)[-2])
    H = heads
    C = H * (DK + NH * DK + NH * DV)
    if out is None:
        out = F.allocate([1, 1, T, H * DV], BF16, ttnn.TILE_LAYOUT, mesh)
    win_out = F.allocate([1, 1, 3, C], BF16, ttnn.TILE_LAYOUT, mesh)
    Sk = S
    for c0 in range(0, T, span):
        n = min(T, c0 + span) - c0
        rs = None if real is None else max(0, min(n, real - c0))
        q, k, v, g, beta = flat_inputs(mesh, H, n)
        pre(P, db, win, taps, gc, win_out, q, k, v, g, beta, heads=H, tb0=c0 // 32, n=n, real=rs, front=front if c0 == 0 else 0)
        if real is None or c0 < real:
            ttnn.copy(win_out, win)
        o, Sn = ttnn.transformer.chunk_gated_delta_rule(
            q, k, v, g, beta, scale=DK**-0.5, initial_state=Sk, output_final_state=True, chunk_size=32,
            output_head_major=True, num_key_heads=H, program_config=ttnn.ChunkGdnFusedProgramConfig(num_receivers=STATE_CORES),
            **(const or {}))
        for t in (q, k, v, g, beta):
            ttnn.deallocate(t)
        if Sk is not S:
            ttnn.deallocate(Sk)
        Sk = Sn
        post(o, P, o_norm, out, heads=H, tb0=c0 // 32, n=n, C=C, real=rs, front=front if c0 == 0 else 0)
        ttnn.deallocate(o)
    ttnn.copy(Sk, S)
    ttnn.deallocate(Sk)
    ttnn.deallocate(win_out)
    out.update_tensor_topology(P.tensor_topology())
    return out
