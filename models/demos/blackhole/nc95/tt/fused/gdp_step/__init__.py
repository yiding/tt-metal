# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 fused GDP decode / verify step (N5a): one program per GDP layer call with 1..8 rows.

Inputs (per card, H heads, C = H*(128 + 3*128 + 3*64) conv channels):
  P      bf16 [1, 1, rows, C + 64H]   the qkv | z projection (ops.linear output)
  db     bf16 [1, 1, rows, 32*dbt]    decay (H) | beta (3H) logits
  win    bf16 [1, 1, 3, C]            conv window (rows 0..2 = the last three conv inputs), updated in place
  taps   4 x bf16 [1, 1, 1, C]        depthwise conv taps
  gc     fp32 [1, 1, 32, 64]          tile 0: dt_bias at the decay columns (rows replicated), tile 1: -exp(A_log)
  o_norm fp32 [1, 1, 1, 64H]
  S      fp32 [1, H, 128, 64]         state S^T (dk rows, dv columns), updated in place
Outputs: out bf16 [1, 1, rows, 64H] (the gated RMS norm, wo's input); with `snap` / `hist` (a verify): snap fp32
[R >= rows, H, 128, 64] (state after each row) and hist bf16 [1, 1, R + 3, C] (rows 0..rows+2 = window | rows).
One value head per core (compute.cpp has the math).
"""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = "models/demos/blackhole/nc95/tt/fused/gdp_step/kernels"
READER, COMPUTE, WRITER = (f"{KDIR}/{n}.cpp" for n in ("reader", "compute", "writer"))
BF16, FP32 = ttnn.bfloat16, ttnn.float32
MAX_ROWS = 8


def cb_table(rows: int, dbt: int):
    """(index, dtype, pages) of every CB (kernels/cbs.h)."""
    return (
        (0, BF16, 22),  # P
        (1, BF16, 66),  # SLOT
        (2, BF16, 88),  # TAP
        (3, BF16, 2),  # Z
        (4, BF16, dbt),  # DB
        (5, FP32, 2),  # GC
        (6, FP32, 2),  # W
        (7, FP32, 8),  # STATE
        (8, BF16, rows),  # MASK
        (9, FP32, 1),  # ONE
        (10, BF16, 22),  # X3
        (11, FP32, 4),  # QC
        (12, FP32, 12),  # KC
        (13, FP32, 6),  # V
        (14, FP32, 1),  # SQH
        (15, FP32, 1),  # SQL
        (16, BF16, 1),  # ZERO
        (18, FP32, 1),  # RSF
        (19, FP32, 4),  # QH
        (20, FP32, 4),  # QL
        (21, FP32, 12),  # KH
        (22, FP32, 12),  # KL
        (23, FP32, 12),  # KTH
        (24, FP32, 12),  # KTL
        (25, FP32, 1 + dbt),  # GALL
        (26, FP32, 8),  # SA
        (27, FP32, 8),  # SB
        (28, FP32, 8),  # SH
        (29, FP32, 8),  # SL
        (30, FP32, 2),  # VREAD
        (31, FP32, 2),  # DH
        (32, FP32, 2),  # DL
        (33, FP32, 4),  # OACC
        (34, FP32, 2),  # G
        (35, FP32, 2),  # WF
        (36, FP32, 16),  # OUTS
        (37, BF16, 2),  # OUT
        (38, BF16, 22),  # WSCR
    )


# CBs unpacked to DST as exact fp32 by copy_tile (never FPU operands)
FP32_COPY_CBS = (5, 7, 11, 12, 13, 18, 25, 26, 27, 30, 33, 34, 35)


def cores_for(heads: int):
    return [ttnn.CoreCoord(h % 8, h // 8) for h in range(heads)]


def _lanes(x):
    return list(x) if isinstance(x, (list, tuple)) else [x]


def run(P, db, win, taps, gc, o_norm, S, *, heads: int, rows: int, snap=None, hist=None, out=None):
    """One fused GDP step over `rows` rows; returns out. `snap` and `hist` together make it a verify.

    N13 lanes mode: win, S (and snap, hist) given as lists of B per-lane states; P / db then hold B x rows rows
    (lane-major: lane l = rows l*rows..), lane l's heads run on their own cores (B x heads cores) against lane l's
    state and write output rows l*rows.. . Per lane the arithmetic is the B=1 program's on the same rows (bitwise)."""
    mesh = P.device()
    wins, Ss = _lanes(win), _lanes(S)
    B = len(wins)
    assert 1 <= rows <= MAX_ROWS and len(Ss) == B
    assert B == 1 or B * rows <= 16, (B, rows)  # lanes' rows inside the top faces (reader / writer row moves)
    verify = snap is not None
    assert (hist is not None) == verify
    snaps, hists = (_lanes(snap), _lanes(hist)) if verify else (Ss, wins)
    assert len(snaps) == B and len(hists) == B
    H, dk, dv, nh = heads, 128, 64, 3
    nq, nk, nv = H * dk, H * nh * dk, H * nh * dv
    C = nq + nk + nv
    dbt = int(tuple(db.padded_shape)[-1]) // 32
    assert int(tuple(P.shape)[-2]) == B * rows, (P.shape, B, rows)
    if out is None:
        out = fp.allocate([1, 1, B * rows, H * dv], BF16, ttnn.TILE_LAYOUT, mesh)
    cores = cores_for(B * H)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])

    def cols(h):
        return h * 4, nq // 32 + h * 12, (nq + nk) // 32 + h * 6, C // 32 + h * 2

    r_cta = [rows, dbt, H]
    for t in (P, wins[0], *taps, db, gc, o_norm, Ss[0]):
        r_cta += fp.accessor_args(t)
    w_cta = [rows, H, int(verify)]
    for t in (wins[0], Ss[0], snaps[0], hists[0], out):
        w_cta += fp.accessor_args(t)

    def r_addr(l):
        return [P.buffer_address(), wins[l].buffer_address(), *(t.buffer_address() for t in taps), db.buffer_address(),
                gc.buffer_address(), o_norm.buffer_address(), Ss[l].buffer_address()]

    def w_addr(l):
        return [wins[l].buffer_address(), Ss[l].buffer_address(), snaps[l].buffer_address(), hists[l].buffer_address(),
                out.buffer_address()]

    lh = [(i // H, i % H) for i in range(B * H)]  # core i: (lane, head)
    defines = [("INP_FLOAT32", "1")]
    if os.environ.get("NC95_GDP_SPLIT_MASK"):
        defines.append(("GDP_SPLIT_MASK", os.environ["NC95_GDP_SPLIT_MASK"]))
    if os.environ.get("NC95_GDP_DEBUG") == "1":
        defines.append(("GDP_DEBUG", "1"))
    reader = fp.reader_kernel(READER, crs, r_cta, [(c, [*r_addr(l), h, *cols(h), l * rows]) for (l, h), c in zip(lh, cores)],
                              defines)
    if B > 1:
        from models.demos.blackhole.nc95.tt.fused import resid

        noc = resid.noc_coords(mesh)
        dest = [noc[(cores[h].x, cores[h].y)] for h in range(H)]  # each head's lane-0 core
    else:
        dest = [(0, 0, 0, 0)] * H
    writer = fp.writer_kernel(WRITER, crs, w_cta,
                              [(c, [*w_addr(l), h, *cols(h)[:3], l * rows, B, *dest[h]]) for (l, h), c in zip(lh, cores)],
                              defines)
    compute = fp.compute_kernel(COMPUTE, crs, [rows, dbt, H], [(c, [h]) for (l, h), c in zip(lh, cores)], defines=defines,
                                fp32_dest=True, unpack_to_dest_fp32=FP32_COPY_CBS)
    cbs = [fp.cb_descriptor(i, dt, fp.TILE_BYTES[dt], n, crs) for i, dt, n in cb_table(rows, dbt)]
    sems = []
    if B > 1:  # lanes mode: the lane-0 cores' receive buffer for the other lanes' output rows + its arrival count
        cbs.append(fp.cb_descriptor(39, BF16, fp.TILE_BYTES[BF16], 2, crs))
        sems.append(fp.semaphore_descriptor(0, crs))
    desc = fp.program_descriptor([reader, writer, compute], cbs, sems)
    io = [P, db, *wins, *taps, gc, o_norm, *Ss] + ([*snaps, *hists] if verify else []) + [out]
    fp.run_program(io, desc)
    out.update_tensor_topology(P.tensor_topology())
    return out
