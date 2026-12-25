# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 DSA prefill glue (N26): the layout changes around ttnn.transformer.sparse_sdpa as single programs (exact
bf16 copies; the composed chains are 4-7 programs each, ~1.6-2.1 ms per prefill_select call):

    q_pack(q, hq)        q bf16 TILE [1, 1, Tp, hq * 256] -> [0 | q_h] row-major [1, 16, Tp, 512] (heads >= hq zero)
                         (reshape, permute, zeros_like, concat, pad, to_layout)
    kv_pack(k, v, W)     cache rows < W of v / k bf16 TILE [1, 1, smax, 256] -> [V | K] row-major [1, 1, W, 512]
                         (2 slices, concat, to_layout)
    o_unpack(o, out, r0) sparse_sdpa's o row-major [1, 16, n, 256] heads < hq -> rows r0.. of out bf16 TILE
                         [1, 1, Tp, hq * 256] (slice, to_layout, permute, reshape)
"""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.nc95.tt import fused as F

NAME = "dsa_glue"
HEADS = 16
CORES = int(os.environ.get("NC95_DSA_GLUE_CORES", "110"))
BF16 = ttnn.bfloat16


def _deal(units, mesh, cores=None):
    work = F.grid_cores(mesh, min(cores or CORES, max(units, 1)))
    per, extra = divmod(units, len(work))
    out, u0 = [], 0
    for w in work:
        nu = per + (1 if w.index < extra else 0)
        out.append((w, u0, nu))
        u0 += nu
    return out


def _compute_groups(src, deal, real_fn, named, mesh):
    """one compute kernel per distinct real-unit count (compile-time arg)"""
    groups = {}
    for w, u0, nu in deal:
        groups.setdefault(real_fn(u0, nu), []).append(w)
    return [F.compute(src, ttnn.CoreRangeSet([ttnn.CoreRange(w.core, w.core) for w in ws]), [n], named=named,
                      fp32_dest=False) for n, ws in groups.items()]


def _pack(mode, s0, s1, out, rows, hq, nt, real, units, mesh, cores=None):
    deal = _deal(units, mesh, cores)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(w.core, w.core) for w, _, _ in deal])
    named = {"mode": mode, "hq": hq, "nt": nt, "real_units": real, "rows": rows}
    rd = F.reader(F.kernel_source(NAME, "pack_reader.cpp"), crs, F.accessor_args(s0) + F.accessor_args(s1),
                  [(w.core, [s0.buffer_address(), s1.buffer_address(), u0, nu]) for w, u0, nu in deal], named=named)
    wr = F.writer(F.kernel_source(NAME, "pack_writer.cpp"), crs, F.accessor_args(out),
                  [(w.core, [out.buffer_address(), u0, nu]) for w, u0, nu in deal], named=named)
    real_fn = lambda u0, nu: max(0, min(u0 + nu, real) - u0)  # noqa: E731
    cps = _compute_groups(F.kernel_source(NAME, "pack_compute.cpp"), deal, real_fn, named, mesh)
    cbs = [F.cb(0, BF16, 2048, 16, crs), F.cb(2, BF16, 2048, 8, crs), F.cb(3, BF16, 1024, 1, crs),
           F.cb(16, BF16, 2048, 32, crs)]
    F.run([s0, s1, out], F.program([rd, wr, *cps], cbs))
    out.update_tensor_topology(s0.tensor_topology())
    return out


def q_pack(q, hq, *, cores=None):
    mesh = q.device()
    sh = tuple(q.padded_shape)
    assert q.dtype == BF16 and q.layout == ttnn.TILE_LAYOUT and sh[:2] == (1, 1) and sh[3] == hq * 256, sh
    Tp = sh[2]
    RT = Tp // 32
    out = F.allocate((1, HEADS, Tp, 512), BF16, ttnn.ROW_MAJOR_LAYOUT, mesh)
    real = RT * hq
    return _pack(0, q, q, out, Tp, hq, hq * 8, real, RT * HEADS, mesh, cores)


def kv_pack(k, v, W, *, cores=None):
    mesh = k.device()
    for t in (k, v):
        assert t.dtype == BF16 and t.layout == ttnn.TILE_LAYOUT and tuple(t.padded_shape)[-1] == 256, (t.dtype, t.padded_shape)
    assert W % 32 == 0 and W <= tuple(k.padded_shape)[-2]
    out = F.allocate((1, 1, W, 512), BF16, ttnn.ROW_MAJOR_LAYOUT, mesh)
    RT = W // 32
    return _pack(1, v, k, out, W, 1, 8, RT, RT, mesh, cores)


def o_unpack(o, out, r0, hq, *, cores=None):
    """o: row-major [1, 16, n, 256] bf16 (n % 32 == 0); writes rows r0 .. r0 + n - 1 of out [1, 1, Tp, hq * 256]."""
    mesh = o.device()
    sh = tuple(o.padded_shape)
    assert o.dtype == BF16 and o.layout == ttnn.ROW_MAJOR_LAYOUT and sh[1] >= hq and sh[3] == 256 and sh[2] % 32 == 0, sh
    assert r0 % 32 == 0
    n = sh[2]
    units = (n // 32) * hq
    deal = _deal(units, mesh, cores)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(w.core, w.core) for w, _, _ in deal])
    named = {"hq": hq, "n": n}
    rd = F.reader(F.kernel_source(NAME, "unpack_reader.cpp"), crs, F.accessor_args(o),
                  [(w.core, [o.buffer_address(), u0, nu]) for w, u0, nu in deal], named=named)
    wr = F.writer(F.kernel_source(NAME, "unpack_writer.cpp"), crs, F.accessor_args(out),
                  [(w.core, [out.buffer_address(), u0, nu, r0 // 32]) for w, u0, nu in deal], named=named)
    cps = _compute_groups(F.kernel_source(NAME, "unpack_compute.cpp"), deal, lambda u0, nu: nu, named, mesh)
    cbs = [F.cb(0, BF16, 2048, 16, crs), F.cb(16, BF16, 2048, 16, crs)]
    F.run([o, out], F.program([rd, wr, *cps], cbs))
    return out
