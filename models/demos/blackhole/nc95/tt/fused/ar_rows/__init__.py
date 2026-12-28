# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 AR rows (N39, DP12 T1): decode all-reduce inputs as row-major fp32 live rows.

A decode / verify / lanes all-reduce gathered whole fp32 tiles ([1, 1, T, N] TILE: 32 rows per tile row) for T <= 16
live rows. Here the producers write the TP partial as row-major fp32 [1, 1, T, N] (page = one row), `ttnn.all_gather`
gathers [tp, 1, T, N] row-major, and the fused residual program (tt/fused/resid, RESID_*_RM) reads the parts' rows
into its tile slots (padding rows zero). The values and the card-order fp32 sum are unchanged: bitwise.

Producers: `unshard` (a DRAM-sharded matmul's L1 width-sharded fp32 output -> row-major rows; replaces the
to_memory_config unshard, so no extra program) and experts_idx (`rows_out=True`, latent rows).

Gate: `ENABLED` (NC95_AR_ROWS, default on) and `admit(T, tp)`.
"""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.nc95.tt import fused as F

ENABLED = os.environ.get("NC95_AR_ROWS", "1") != "0"
MAX_ROWS = 16  # live rows inside a tile's top faces (resid / experts_idx row layout)
FP32 = ttnn.float32


def admit(T: int, tp: int) -> bool:
    """rows form for a T-row all-reduce at TP tp (the gathered parts' consumer must be resid.run)"""
    return ENABLED and tp > 1 and 1 <= T <= MAX_ROWS


def is_rows(t) -> bool:
    return isinstance(t, ttnn.Tensor) and t.layout == ttnn.ROW_MAJOR_LAYOUT


def shard_cores(y):
    """the cores of y's L1 width shard in shard order"""
    spec = y.memory_config().shard_spec
    assert spec is not None and y.memory_config().memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
    cores = ttnn.corerange_to_cores(spec.grid, row_wise=spec.orientation == ttnn.ShardOrientation.ROW_MAJOR)
    return cores, tuple(spec.shape)


def unshard(y, T: int | None = None, gather: bool = False):
    """y: fp32 [1, 1, T, N] TILE, L1 width-sharded (a DRAM-sharded matmul output) -> fp32 [1, 1, T, N] ROW_MAJOR DRAM
    interleaved (rows 0..T-1 only). gather (N49 / B1, TP2, T <= line_gather.MAX_ROWS): the all-gather rides in this
    program (tt/fused/line_gather): returns the gathered [2, 1, T, N] row-major, byte for byte ttnn.all_gather's."""
    if gather:
        return _unshard_gather(y, T)
    assert y.dtype == FP32 and y.layout == ttnn.TILE_LAYOUT, (y.dtype, y.layout)
    sh = tuple(y.shape)
    T = T or int(sh[-2])
    N = int(sh[-1])
    assert all(v == 1 for v in sh[:-2]) and 1 <= T <= MAX_ROWS, (sh, T)
    cores, (sh_h, sh_w) = shard_cores(y)
    assert sh_h == 32 and sh_w % 32 == 0 and sh_w * len(cores) == N, (sh_h, sh_w, len(cores), N)
    NT = sh_w // 32
    mesh = y.device()
    out = F.allocate([1, 1, T, N], FP32, ttnn.ROW_MAJOR_LAYOUT, mesh)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    rd = F.reader(F.kernel_source("ar_rows", "unshard.cpp"), crs, [T, NT] + F.accessor_args(out),
                  [(c, [y.buffer_address(), out.buffer_address(), i]) for i, c in enumerate(cores)])
    cbs = [F.cb(0, FP32, T * NT * 128, 1, crs)]
    F.run([y, out], F.program([rd], cbs))
    out.update_tensor_topology(y.tensor_topology())
    return out


def _unshard_gather(y, T):
    from models.demos.blackhole.nc95.tt.fused import line_gather as LG
    from models.demos.blackhole.nc95.tt.fused import resid

    assert y.dtype == FP32 and y.layout == ttnn.TILE_LAYOUT, (y.dtype, y.layout)
    sh = tuple(y.shape)
    T = T or int(sh[-2])
    N = int(sh[-1])
    assert all(v == 1 for v in sh[:-2]) and 1 <= T <= LG.MAX_ROWS, (sh, T)
    cores, (sh_h, sh_w) = shard_cores(y)
    assert sh_h == 32 and sh_w % 32 == 0 and sh_w * len(cores) == N, (sh_h, sh_w, len(cores), N)
    NT = sh_w // 32
    seg = NT * 128
    H = LG.link_bytes(N)
    assert H % seg == 0, (H, seg)  # a producer's segment never straddles the links
    mesh = y.device()
    links = LG.transport_cores(mesh, exclude=cores)
    out = F.allocate([2, 1, T, N], FP32, ttnn.ROW_MAJOR_LAYOUT, mesh)
    staging = ttnn.allocate_tensor_on_device(ttnn.Shape([LG.LINKS * T, H // 4]), FP32, ttnn.ROW_MAJOR_LAYOUT, mesh,
                                             LG.staging_config(links, T, H))
    noc = resid.noc_coords(mesh)
    per_link = [sum(1 for i in range(len(cores)) if (i * seg) // H == l) for l in range(LG.LINKS)]
    prod = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    every = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in list(cores) + links])
    src = F.kernel_source("ar_rows", "unshard.cpp")
    defs = [("AR_GATHER", "1"), ("AR_GATHER_READY_SEM", str(LG.READY_SEM))]

    def build(rank, connections):
        lc = [noc[(t.x, t.y)] for t in links]
        rd = F.reader(src, prod, [T, NT] + F.accessor_args(out),
                      [(c, [y.buffer_address(), out.buffer_address(), i, rank, staging.buffer_address(), H,
                             *lc[(i * seg) // H] * 2]) for i, c in enumerate(cores)], defines=defs)
        snd = LG.sender_kernels(mesh, rank, links, staging, out, T=T, H=H, producers=per_link,
                                connections=connections)
        cbs = [F.cb(0, FP32, T * NT * 128, 1, prod)]
        sems = [ttnn.SemaphoreDescriptor(id=LG.READY_SEM, core_ranges=every, initial_value=0)]
        return F.program([rd, *snd], cbs, sems)

    LG.launch(build, [y, staging, out], ("ar_rows.unshard_gather", T, N, NT, tuple((c.x, c.y) for c in cores)))
    ttnn.deallocate(staging)  # in queue order: the next program to take these L1 bytes runs after this one
    out.update_tensor_topology(y.tensor_topology())
    return out
