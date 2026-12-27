# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 N54: selected key ids -> pool rows through a lane's table row, in place (port of q38fn's translate_rows,
PER_ROW_TABLE: one table row per call here, the callers attend per lane). Data movement only: the ids keep their order,
sentinels stay, so sparse_sdpa / dsa_select.gather on the pool equal the flat calls bit for bit.

    translate(idx, pv)  # idx uint32 ROW_MAJOR [1, 1, R, K] (DRAM interleaved), pv = tt/paged.PageView
"""

from __future__ import annotations

import ttnn

from models.demos.blackhole.nc95.tt import fused as F
from models.demos.blackhole.nc95.tt.fused.page_rows import rust

KDIR = "models/demos/blackhole/nc95/tt/fused/page_rows/kernels"
TRANSLATE = f"{KDIR}/translate.cpp"
CHUNK = 512  # ids per unit (2 KB)
MAX_CORES = 64


def translate(idx, pv, cores: int | None = None, out=None, out_row0: int = 0):
    """In place; returns idx. DSL2: out (uint32 ROW_MAJOR [1, 1, >= out_row0 + R, K], DRAM interleaved): the translated
    rows go to rows out_row0.. of out instead (idx unchanged); returns out. NC95_PAGE_ROWS_RUST=1: rust.py, the same ids."""
    assert idx.dtype == ttnn.uint32 and idx.layout == ttnn.ROW_MAJOR_LAYOUT, (idx.dtype, idx.layout)
    assert idx.memory_config().buffer_type == ttnn.BufferType.DRAM and not idx.is_sharded(), idx.memory_config()
    R, K = int(tuple(idx.shape)[-2]), int(tuple(idx.shape)[-1])
    assert K % CHUNK == 0, K
    chunks = K // CHUNK
    units = R * chunks
    mesh = idx.device()
    work = F.grid_cores(mesh, min(units, cores or MAX_CORES))
    crs = F.core_ranges(work, mesh)
    n = len(work)
    dst = idx if out is None else out
    if out is not None:
        assert out.dtype == ttnn.uint32 and out.layout == ttnn.ROW_MAJOR_LAYOUT and int(tuple(out.shape)[-1]) == K
        assert out.memory_config().buffer_type == ttnn.BufferType.DRAM and not out.is_sharded(), out.memory_config()
        assert 0 <= out_row0 and out_row0 + R <= int(tuple(out.shape)[-2]), (out_row0, R, tuple(out.shape))
    topo = idx.tensor_topology()
    if rust.select(k=K, width=pv.width):
        F.run([pv.table, idx] + ([] if out is None else [out]), rust.program(idx, pv, dst, out_row0, cores))
        dst.update_tensor_topology(topo)
        return dst
    rt = [(w.core, [idx.buffer_address(), K * 4, units, chunks, w.index, n] + pv.args()
           + [dst.buffer_address(), int(out_row0)]) for w in work]
    k0 = F.reader(TRANSLATE, crs, [CHUNK], rt)
    cbs = [F.cb(0, ttnn.uint32, CHUNK * 4, 1, crs), F.cb(1, ttnn.uint32, pv.page_bytes, 1, crs)]
    F.run([pv.table, idx] + ([] if out is None else [out]), F.program([k0], cbs))
    dst.update_tensor_topology(topo)  # generic_op may re-tag the output from an input (q38fn W14b bug 1)
    return dst
