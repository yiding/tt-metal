# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 row pick (N32): row r of a TILE tensor [1, 1, T, W] as [1, 1, 1, W], with r a run-time argument, so one program
serves every r of a fixed row form (ttnn.slice hashes its start: one program per prompt length). Exact copy, no
arithmetic (bf16 or fp32)."""

from __future__ import annotations

import ttnn

from models.demos.blackhole.nc95.tt import fused as F
from models.demos.blackhole.nc95.tt.fused import small_rust

NAME = "row_pick"
MAX_CORES = 32


def run(x, r: int):
    mesh = x.device()
    T, W = (int(v) for v in tuple(x.shape)[-2:])
    assert tuple(x.shape)[:-2] == (1, 1) and x.layout == ttnn.TILE_LAYOUT and W % 32 == 0 and 0 <= r < T, (x.shape, r)
    eb = {ttnn.bfloat16: 2, ttnn.float32: 4}[x.dtype]
    out = F.allocate([1, 1, 1, W], x.dtype, ttnn.TILE_LAYOUT, mesh)
    wt = W // 32
    work = F.grid_cores(mesh, min(MAX_CORES, wt))
    if small_rust.select("pick"):
        from models.demos.blackhole.nc95.tt.fused.row_pick import rust

        F.run([x, out], rust.program(x, out, r, work))
        out.update_tensor_topology(x.tensor_topology())
        return out
    crs = F.core_ranges(work, mesh)
    rd = F.reader(F.kernel_source(NAME, "pick.cpp"), crs, F.accessor_args(x) + F.accessor_args(out),
                  [(w.core, [x.buffer_address(), out.buffer_address(), r, wt, w.index, len(work)]) for w in work],
                  named={"elem_bytes": eb})
    F.run([x, out], F.program([rd], [F.cb(0, x.dtype, 1024 * eb, 2, crs)]))
    out.update_tensor_topology(x.tensor_topology())
    return out
