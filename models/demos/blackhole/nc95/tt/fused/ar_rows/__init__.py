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
from models.demos.blackhole.nc95.tt.fused import line_gather as LG
from models.demos.blackhole.nc95.tt.fused import resid, rust_kept
from models.demos.blackhole.nc95.tt.fused.rust_toolchain import helper, kernel_of

ENABLED = os.environ.get("NC95_AR_ROWS", "1") != "0"
MAX_ROWS = 16  # live rows inside a tile's top faces (resid / experts_idx row layout)
FP32 = ttnn.float32
KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "unshard.rs")
PROGRAMS = rust_kept.Programs()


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


def _at(cores) -> list:
    return [(int(c.x), int(c.y)) for c in cores]


def _producer(y, staging, out, T, cores, links=()):
    """kernels/unshard.rs (safe Rust) for these tensors: the kernel, `part(args, card)`, and `args()`, the cores' arguments"""
    N, tiles, mesh = int(tuple(y.shape)[-1]), int(shard_cores(y)[1][1]) // 32, y.device()
    k = kernel_of(helper(), KERNEL, ROWS=T, N=N)

    def args():
        noc = resid.noc_coords(mesh)
        link = [i * tiles * 32 * len(links) // N for i in range(len(cores))]
        return [(c, k.Args(shard=i, gather=k.Gather(first_page=n * T, ready=noc[links[n]]) if links else None)) for i, (c, n) in enumerate(zip(cores, link))]

    def part(args=None, card=0):
        return k.part(dict(y=y, staging=staging, out=out), args, ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True),
                      shared=dict(tiles=tiles, first_page=card * T))

    return k, part, args


def unshard(y, T: int | None = None, gather: bool = False):
    """y: fp32 [1, 1, T, N] TILE, L1 width-sharded (a DRAM-sharded matmul output) -> fp32 [1, 1, T, N] ROW_MAJOR DRAM
    interleaved (rows 0..T-1 only). gather (N49 / B1, TP2, T <= line_gather.MAX_ROWS): the all-gather rides in this
    program (tt/fused/line_gather): returns the gathered [2, 1, T, N] row-major, byte for byte ttnn.all_gather's."""
    assert y.dtype == FP32 and y.layout == ttnn.TILE_LAYOUT, (y.dtype, y.layout)
    sh = tuple(y.shape)
    T, N, mesh = T or int(sh[-2]), int(sh[-1]), y.device()
    assert all(v == 1 for v in sh[:-2]) and 1 <= T <= MAX_ROWS, (sh, T)
    cores, (sh_h, sh_w) = shard_cores(y)
    assert sh_h == 32 and sh_w % 32 == 0 and sh_w * len(cores) == N, (sh_h, sh_w, len(cores), N)
    out = F.allocate([2 if gather else 1, 1, T, N], FP32, ttnn.ROW_MAJOR_LAYOUT, mesh)
    if gather:
        _run_gather(y, out, T, N, cores, sh_w * 4)
    else:
        at = _at(cores)
        k, part, args = _producer(y, None, out, T, at)
        key = (KERNEL, *k.constants.values(), *(x for c in at for x in c))
        F.run([y, out], PROGRAMS.program(helper(), mesh, key, lambda of=None: [part(of)], lambda: (args(),)))
    out.update_tensor_topology(y.tensor_topology())
    return out


def _run_gather(y, out, T, N, cores, seg):
    H = LG.link_bytes(N)
    assert H % seg == 0, (H, seg)  # a producer's segment never straddles the links
    mesh = y.device()
    links = LG.transport_cores(mesh, exclude=cores)
    staging = ttnn.allocate_tensor_on_device(ttnn.Shape([LG.LINKS * T, H // 4]), FP32, ttnn.ROW_MAJOR_LAYOUT, mesh,
                                             LG.staging_config(links, T, H))
    per_link = [sum(1 for i in range(len(cores)) if (i * seg) // H == l) for l in range(LG.LINKS)]

    at, ends = _at(cores), _at(links)
    _, part, args = _producer(y, staging, out, T, at, ends)
    of = args()
    LG.launch([y, staging, out], lambda card: part(of, card), at, ends, per_link, staging=staging, out=out, T=T)
    ttnn.deallocate(staging)  # in queue order: the next program to take these L1 bytes runs after this one
