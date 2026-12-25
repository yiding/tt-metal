# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 indexed-experts slot sum (N6a): acc[t] = sum_j o[t*k + j] * ws[t*k + j] straight from the second indexed
sparse_matmul's [1, S, 1, L] output (replaces reshape, multiply, sum and the c > 1 reshapes). fp32 SFPU products and a
sequential sum over the ranks (the composed sum is an FPU reduction: not bitwise)."""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = "models/demos/blackhole/nc95/tt/fused/slot_sum/kernels"
READER, COMPUTE, WRITER = (f"{KDIR}/{n}.cpp" for n in ("reader", "compute", "writer"))
FP32 = ttnn.float32
CORES = int(os.environ.get("NC95_SLOT_SUM_CORES", "24"))


def run(o, ws, k: int, cores: int | None = None):
    mesh = o.device()
    sh = tuple(o.padded_shape)
    S = int(tuple(o.shape)[1])
    assert o.dtype == FP32 and sh[0] == 1 and sh[2] == 32 and S % k == 0, (sh, S, k)
    T = S // k
    assert T <= 16
    L = int(tuple(o.shape)[-1])
    LT = L // 32
    WST = (S + 31) // 32
    acc = fp.allocate([1, 1, T, L], FP32, ttnn.TILE_LAYOUT, mesh)
    grid = mesh.compute_with_storage_grid_size()
    N = min(cores or CORES, LT, grid.x * grid.y)
    per, extra = divmod(LT, N)
    groups, c0 = {}, 0
    for i in range(N):
        nc = per + (1 if i < extra else 0)
        groups.setdefault(nc, []).append((ttnn.CoreCoord(i % grid.x, i // grid.x), c0))
        c0 += nc
    kernels, allcs = [], []
    for nc, cs in groups.items():
        allcs += [c for c, _ in cs]
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _ in cs])
        kernels.append(fp.reader_kernel(READER, crs, [T, k, LT, WST] + fp.accessor_args(o) + fp.accessor_args(ws),
                                        [(c, [o.buffer_address(), ws.buffer_address(), a, nc]) for c, a in cs]))
        kernels.append(fp.writer_kernel(WRITER, crs, fp.accessor_args(acc), [(c, [acc.buffer_address(), a, nc]) for c, a in cs]))
        kernels.append(fp.compute_kernel(COMPUTE, crs, [k, nc], fp32_dest=True, unpack_to_dest_fp32=(0, 1)))
    allc = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in allcs])
    tb = fp.TILE_BYTES[FP32]
    cbs = [fp.cb_descriptor(0, FP32, tb, 2 * k, allc), fp.cb_descriptor(1, FP32, tb, k, allc),
           fp.cb_descriptor(2, FP32, tb, WST, allc), fp.cb_descriptor(16, FP32, tb, 2, allc)]
    fp.run_program([o, ws, acc], fp.program_descriptor(kernels, cbs))
    acc.update_tensor_topology(o.tensor_topology())
    return acc
