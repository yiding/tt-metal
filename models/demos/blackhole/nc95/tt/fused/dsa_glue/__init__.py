# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The layouts around sparse_sdpa for the rows of a prompt (N26), each as one program in safe Rust. One program serves all sizes, which are
run-time arguments.

    q_pack(q, hq)            q bf16 in tiles [1, 1, rows, hq * 256] -> [0 | q_h] row-major [1, 16, rows, 512], heads from hq on are 0
    o_unpack(o, out, r0, hq) sparse_sdpa's output, row-major [1, 16, n, 256], heads < hq -> rows r0 to r0 + n - 1 of out, bf16 in tiles
                             [1, 1, rows, hq * 256]
"""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.nc95.tt import fused as F
from models.demos.blackhole.nc95.tt.fused import small_rust
from models.demos.blackhole.nc95.tt.fused.rust_toolchain import refuse

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
Q_PACK, O_UNPACK = (os.path.join(KDIR, f"{n}.rs") for n in ("q_pack", "o_unpack"))
HEADS, HEAD, CORES = 16, 256, 110  # the kernels: heads of sparse_sdpa, numbers of a head


def _launch(kernel, io, tensors, numbers, units, mesh):
    grid = mesh.compute_with_storage_grid_size()
    n, rows = min(CORES, units, int(grid.x) * int(grid.y)), int(grid.y)
    args = lambda: [((i // rows, i % rows), dict(core=i)) for i in range(n)]  # noqa: E731
    F.run(io, small_rust.program(kernel, {}, tensors, dict(cores=n, **numbers), (n, rows), args, mesh, ttnn.ComputeConfigDescriptor()))


def q_pack(q, hq: int):
    shape = tuple(q.padded_shape)
    if q.dtype != ttnn.bfloat16 or q.layout != ttnn.TILE_LAYOUT or shape[:2] != (1, 1) or shape[3] != hq * HEAD or not 1 <= hq <= HEADS:
        refuse("q_pack", f"{q.dtype}, {q.layout}, {shape} with {hq} heads")
    out = F.allocate((1, HEADS, shape[2], 2 * HEAD), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, q.device())
    _launch(Q_PACK, [q, out], dict(q=q, out=out), dict(heads=hq, rows=shape[2]), shape[2] // 32 * hq, q.device())
    out.update_tensor_topology(q.tensor_topology())
    return out


def o_unpack(o, out, r0: int, hq: int):
    shape, to = tuple(o.padded_shape), tuple(out.padded_shape)
    if o.dtype != ttnn.bfloat16 or o.layout != ttnn.ROW_MAJOR_LAYOUT or shape[0] != 1 or shape[1] < hq or shape[3] != HEAD or shape[2] % 32 or r0 % 32:
        refuse("o_unpack", f"{o.dtype}, {o.layout}, {shape} with {hq} heads, to row {r0}")
    if out.dtype != ttnn.bfloat16 or out.layout != ttnn.TILE_LAYOUT or to[:2] != (1, 1) or to[3] != hq * HEAD or r0 + shape[2] > to[2]:
        refuse("o_unpack", f"{shape[2]} rows from {r0} on of {out.dtype}, {out.layout}, {to}")
    _launch(O_UNPACK, [o, out], dict(o=o, out=out), dict(heads=hq, rows=shape[2], start=r0 // 32), shape[2] // 32 * hq, o.device())
    return out
