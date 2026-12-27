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
Units are (row tile b of the span, head h), dealt round-robin over the grid. Padding tokens get zero q / k / v and
beta = g = 0, so the state passes them unchanged. Kernels: kernels/*.cpp (CB indices in kernels/cbs.h), or with
NC95_GDP_PREFILL_RUST=1 (default 0, the server's 1) kernels/*.rs (rust.py).
"""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.nc95.tt import fused as F
from models.demos.blackhole.nc95.tt.fused.gdp_prefill import rust

NAME = "gdp_prefill"
PRE_V2 = os.environ.get("NC95_GDP_PRE_V2", "1") != "0"  # N9 #3: the pre rows v2 program (pre2)
BF16, FP32, U32 = ttnn.bfloat16, ttnn.float32, ttnn.uint32
DK, DV, NH = 128, 64, 3
BT, FT = 2048, 4096

PRE_CBS = (  # kernels/cbs.h gdp_pre: (index, dtype, page bytes, pages)
    (0, BF16, BT, 22),  # cb_p
    (1, BF16, BT, 66),  # cb_slot
    (2, BF16, BT, 88),  # cb_tap
    (3, BF16, BT, 2),  # cb_db
    (4, FP32, FT, 2),  # cb_gc (copy)
    (5, BF16, BT, 22),  # cb_y
    (6, FP32, FT, 3),  # cb_gates
    (7, BF16, BT, 22),  # cb_prev
    (8, BF16, BT, 1),  # cb_rscr
    (9, U32, 30 * BT + 6 * FT, 1),  # cb_wscr
)
PRE_COPY_CBS = (4,)
POST_CBS = (  # kernels/cbs.h gdp_post
    (0, FP32, FT, 2),  # cb_o (copy)
    (1, BF16, BT, 2),  # cb_z
    (2, FP32, FT, 2),  # cb_w
    (3, FP32, FT, 1),  # cb_one
    (4, FP32, FT, 2),  # cb_g (copy)
    (5, FP32, FT, 2),  # cb_wf (copy)
    (6, FP32, FT, 1),  # cb_sqh
    (7, FP32, FT, 1),  # cb_sql
    (8, FP32, FT, 1),  # cb_rsf (copy)
    (9, BF16, BT, 2),  # cb_out
    (10, FP32, FT, 6),  # cb_ost
)
POST_COPY_CBS = (0, 4, 5, 8)


def supported(heads: int, db) -> bool:
    """The kernels read two db tiles (decay | beta logits within 64 columns)."""
    return heads + NH * heads <= 64 and int(tuple(db.padded_shape)[-1]) == 64


def _work(mesh, nunits):
    work = F.grid_cores(mesh, nunits)
    return work, F.core_ranges(work, mesh)


def _cbs(table, crs):
    return [F.cb(i, dt, pb, n, crs) for i, dt, pb, n in table]


def pre(P, db, win, taps, gc, win_out, q, k, v, g, beta, *, heads: int, tb0: int, n: int):
    mesh = P.device()
    H = heads
    nq_t, nk_t = H * DK // 32, H * NH * DK // 32
    pw = int(tuple(P.padded_shape)[-1]) // 32
    nunits = -(-n // 32) * H
    work, crs = _work(mesh, nunits)
    nc = len(work)
    named = {"heads": H, "nq_t": nq_t, "nk_t": nk_t, "pw": pw}
    r_in = (P, win, *taps, db, gc, win_out)
    rd = F.reader(F.kernel_source(NAME, "pre_reader.cpp"), crs, [x for t in r_in for x in F.accessor_args(t)],
                  [(w.core, [t.buffer_address() for t in r_in] + [w.index, nc, nunits, tb0, n]) for w in work],
                  named=named)
    w_out = (q, k, v, g, beta)
    wr = F.writer(F.kernel_source(NAME, "pre_writer.cpp"), crs, [x for t in w_out for x in F.accessor_args(t)],
                  [(w.core, [t.buffer_address() for t in w_out] + [w.index, nc, nunits, n]) for w in work],
                  named=named)
    cp = F.compute(F.kernel_source(NAME, "pre_compute.cpp"), crs, rt_args=[(w.core, [w.index, nc, nunits]) for w in work],
                   named={"heads": H}, fp32_dest=True, unpack_to_dest_fp32=PRE_COPY_CBS)
    F.run([P, db, win, *taps, gc, win_out, q, k, v, g, beta], F.program([rd, cp, wr], _cbs(PRE_CBS, crs)))


PRE2_CBS = (  # kernels/cbs.h gdp_pre2
    (0, BF16, BT, 22),  # cb_p
    (1, BF16, BT, 6),  # cb_slot
    (2, BF16, BT, 88),  # cb_tap
    (3, BF16, BT, 2),  # cb_db
    (4, FP32, FT, 2),  # cb_gc (copy)
    (5, BF16, BT, 22),  # cb_y
    (6, FP32, FT, 3),  # cb_gates
    (7, BF16, BT, 22),  # cb_prev
    (8, BF16, BT, 1),  # cb_rscr
    (9, BF16, BT, 36),  # cb_mat
    (10, BF16, BT, 30),  # cb_out
    (11, FP32, FT, 6),  # cb_wscr
    (12, BF16, BT, 22),  # cb_p2
)


def pre2(P, db, win, taps, gc, win_out, q, k, v, g, beta, *, heads: int, tb0: int, n: int, real: int | None = None,
         front: int = 0):
    """pre v2 (N9 #3): one head per core, contiguous row-tile runs; row shifts and the 3T interleave as 0/1 matmuls.
    N32: `real` (<= n, default n) real tokens of the span's n rows, a run-time argument (one program per n): rows past
    it get zero q / k / v / g / beta (identity updates); real 0 leaves win_out unwritten.
    N34: `front` (< 32, runtime): rows < front are history already in the state (a continuation from a position not on
    the tile grid): zero outputs, and row `front`'s conv reads the window as its previous rows (kernels/pre2_reader)."""
    real = n if real is None else real
    assert 0 <= real <= n and 0 <= front < 32 and (front == 0 or (tb0 == 0 and real > front)), (real, n, front, tb0)
    mesh = P.device()
    H = heads
    nq_t, nk_t = H * DK // 32, H * NH * DK // 32
    pw = int(tuple(P.padded_shape)[-1]) // 32
    NB = -(-n // 32)
    if rust.select("pre", rust.unsupported_pre(heads=H, columns=int(tuple(win.shape)[-1]), width=int(tuple(db.padded_shape)[-1]), rows=NB,
                                               q_rows=int(tuple(q.padded_shape)[-2]) // 32)):
        return rust.pre(P, db, win, taps, gc, win_out, q, k, v, g, beta, heads=H, tb0=tb0, rows=NB, real=real, front=front)
    grid = mesh.compute_with_storage_grid_size()
    Gh = max(1, min(grid.x * grid.y // H, NB))  # cores per head
    work, crs = _work(mesh, H * Gh)
    runs = [(w.index // Gh, (w.index % Gh) * NB // Gh, (w.index % Gh + 1) * NB // Gh) for w in work]
    named = {"heads": H, "nq_t": nq_t, "nk_t": nk_t, "pw": pw}
    r_in = (P, win, *taps, db, gc, win_out)
    rd = F.reader(F.kernel_source(NAME, "pre2_reader.cpp"), crs, [x for t in r_in for x in F.accessor_args(t)],
                  [(w.core, [t.buffer_address() for t in r_in] + [h, b0, b1, tb0, real, front]) for w, (h, b0, b1) in zip(work, runs)],
                  named=named)
    w_out = (q, k, v, g, beta)
    wr = F.writer(F.kernel_source(NAME, "pre2_writer.cpp"), crs, [x for t in w_out for x in F.accessor_args(t)],
                  [(w.core, [t.buffer_address() for t in w_out] + [h, b0, b1, real, front]) for w, (h, b0, b1) in zip(work, runs)],
                  named=named)
    cp = F.compute(F.kernel_source(NAME, "pre2_compute.cpp"), crs,
                   rt_args=[(w.core, [h, b0, b1, real, front]) for w, (h, b0, b1) in zip(work, runs)],
                   named={"heads": H}, fp32_dest=True, unpack_to_dest_fp32=PRE_COPY_CBS)
    F.run([P, db, win, *taps, gc, win_out, q, k, v, g, beta], F.program([rd, cp, wr], _cbs(PRE2_CBS, crs)))


def post(o, P, o_norm, out, *, heads: int, tb0: int, n: int, C: int, real: int | None = None, front: int = 0):
    """real, front: as pre2's. Only the Rust kernels use them, whose rows of all other tokens are 0."""
    mesh = P.device()
    H = heads
    real = n if real is None else real
    if rust.select("post", rust.unsupported_post(dv=DV, rows=-(-n // 32), o_rows=int(tuple(o.padded_shape)[-2]) // 32)):
        return rust.post(o, P, o_norm, out, heads=H, tb0=tb0, rows=-(-n // 32), z=C // 32, real=real, front=front)
    pw = int(tuple(P.padded_shape)[-1]) // 32
    rt3 = int(tuple(o.padded_shape)[-2]) // 32
    nunits = -(-n // 32) * H
    work, crs = _work(mesh, nunits)
    nc = len(work)
    named = {"heads": H, "pw": pw, "z_t": C // 32}
    r_in = (o, P, o_norm)
    rd = F.reader(F.kernel_source(NAME, "post_reader.cpp"), crs, [x for t in r_in for x in F.accessor_args(t)],
                  [(w.core, [t.buffer_address() for t in r_in] + [w.index, nc, nunits, tb0, rt3]) for w in work],
                  named=named)
    wr = F.writer(F.kernel_source(NAME, "post_writer.cpp"), crs, F.accessor_args(out),
                  [(w.core, [out.buffer_address(), w.index, nc, nunits, tb0]) for w in work], named=named)
    cp = F.compute(F.kernel_source(NAME, "post_compute.cpp"), crs, rt_args=[(w.core, [w.index, nc, nunits]) for w in work],
                   fp32_dest=True, unpack_to_dest_fp32=POST_COPY_CBS)
    F.run([o, P, o_norm, out], F.program([rd, cp, wr], _cbs(POST_CBS, crs)))


def flat_inputs(mesh, heads: int, n: int):
    """The chunk op's flat inputs for n tokens: q, k, v bf16 and g, beta fp32 over 3 * ceil32(n) rows."""
    R = 3 * (-(-n // 32) * 32)
    return (F.allocate([1, R, heads * DK], BF16, ttnn.TILE_LAYOUT, mesh),
            F.allocate([1, R, heads * DK], BF16, ttnn.TILE_LAYOUT, mesh),
            F.allocate([1, R, heads * DV], BF16, ttnn.TILE_LAYOUT, mesh),
            F.allocate([1, R, heads], FP32, ttnn.TILE_LAYOUT, mesh),
            F.allocate([1, R, heads], FP32, ttnn.TILE_LAYOUT, mesh))


def run(P, db, win, taps, gc, o_norm, S, *, heads: int, span: int, out=None, real: int | None = None, front: int = 0):
    """The whole prefill mixer of one GDP layer over P's T tokens in spans of `span` (a multiple of 32) tokens.
    win (bf16 [1, 1, 3, C]) and S (fp32 [1, H, 128, 64]) are the fused state, updated in place. Returns out.
    N32: `real` (default T) = the real tokens of a fixed row form of T rows; the rest are pad rows with identity state
    updates (zero q / k / v, beta = g = 0), the next conv window comes from the last real rows, and their out rows are
    the gated norm of a zero o (0). The same programs serve every `real` (run-time argument).
    N34: `front` (< 32) rows at the start are history (a continuation from a position off the tile grid; `real` counts
    them): identity updates, zero out rows, and the first real row's conv reads the state's window (pre2)."""
    assert span % 32 == 0
    assert (real is None and not front) or PRE_V2, "fixed row forms / front rows need the pre v2 program"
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
        if PRE_V2:
            pre2(P, db, win, taps, gc, win_out, q, k, v, g, beta, heads=H, tb0=c0 // 32, n=n, real=rs,
                 front=front if c0 == 0 else 0)
        else:
            pre(P, db, win, taps, gc, win_out, q, k, v, g, beta, heads=H, tb0=c0 // 32, n=n)
        if real is None or c0 < real:
            ttnn.copy(win_out, win)
        o, Sn = ttnn.transformer.chunk_gated_delta_rule(
            q, k, v, g, beta, scale=DK**-0.5, initial_state=Sk, output_final_state=True, chunk_size=32,
            output_head_major=True, num_key_heads=H)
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
