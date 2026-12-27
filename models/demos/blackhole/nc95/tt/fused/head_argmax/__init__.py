# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 greedy-head argmax (N6c item 3): the per-card [max logit, global argmax] pair of NC95Device.head_top1 as one
program (replaces max, eq, where, min and concat). Data-movement cores scan rows < T of their logit tile range
(reader: partial-face DRAM reads; writer: ordered integer keys, first maximum), then core 0 merges the per-core rows in
core order and writes the pair tile. Exact: the maximum is one of the inputs and the index is the first one equal to it
(-0 == +0), as the composed ops.

lg fp32 [1, 1, T, Vc] TILE (T <= 16), vocab_ar fp32 [1, 1, 1, Vc] (global index; only element 0 is read).
Returns fp32 [1, 1, T, 2]: column 0 the maximum, column 1 the global index.

With `argmax` in NC95_SAMPLER_RUST the kernel is kernels/argmax.rs (rust.py), with the same tile.
"""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.nc95.tt.fused import resid, sampler_rust
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = "models/demos/blackhole/nc95/tt/fused/head_argmax/kernels"
READER, WRITER = (f"{KDIR}/{n}.cpp" for n in ("reader", "writer"))
FP32 = ttnn.float32
CORES = int(os.environ.get("NC95_ARGMAX_CORES", "0")) or None  # None: the kernel's own best number
CPP_CORES, RUST_CORES = 64, 110  # C++ on 110 cores is slower for 1 to 3 rows, Rust isn't slower for any number of rows
BATCH = int(os.environ.get("NC95_ARGMAX_BATCH", "8"))
MAX_ROWS = 16
# I3 stage A: the block prefilter scan (kernels/samp_scan.h), on by default; NC95_SCAN_LOOP=0 = the pre-I3 scan (and
# head_sample's), the same pairs
LOOP = os.environ.get("NC95_SCAN_LOOP", "1") != "0"
ZONES = os.environ.get("NC95_SAMPLE_ZONES", "0") != "0"  # measurement only


def run(lg, vocab_ar, cores: int | None = None, batch: int | None = None):
    mesh = lg.device()
    T = int(tuple(lg.shape)[-2])
    V = int(tuple(lg.shape)[-1])
    assert lg.dtype == FP32 and T <= MAX_ROWS and V % 32 == 0, (lg.dtype, T, V)
    G = V // 32
    grid = mesh.compute_with_storage_grid_size()
    in_rust = sampler_rust.select("argmax")
    N = min(cores or CORES or (RUST_CORES if in_rust else CPP_CORES), G, grid.x * grid.y)
    if in_rust:
        from models.demos.blackhole.nc95.tt.fused.head_argmax import rust

        out = fp.allocate([1, 1, T, 2], FP32, ttnn.TILE_LAYOUT, mesh)
        fp.run_program([lg, vocab_ar, out], rust.program(lg, vocab_ar, out, N))
        out.update_tensor_topology(lg.tensor_topology())
        return out
    B = batch or BATCH
    cs = resid.cores_for(mesh, N)
    noc = resid.noc_coords(mesh)
    out = fp.allocate([1, 1, T, 2], FP32, ttnn.TILE_LAYOUT, mesh)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cs])
    per, extra = divmod(G, N)
    owner = noc[(cs[0].x, cs[0].y)]
    r_rt, w_rt, g0 = [], [], 0
    for i, c in enumerate(cs):
        ng = per + (1 if i < extra else 0)
        r_rt.append((c, [lg.buffer_address(), vocab_ar.buffer_address(), g0, ng, int(i == 0)]))
        w_rt.append((c, [out.buffer_address(), g0, ng, i, *owner, 0]))
        g0 += ng
    reader = fp.reader_kernel(READER, crs, [T, B] + fp.accessor_args(lg) + fp.accessor_args(vocab_ar), r_rt)
    writer = fp.writer_kernel(WRITER, crs, [T, B, N] + fp.accessor_args(out), w_rt,
                              defines=([("SAMP_LOOP", "1")] if LOOP else []) + ([("SAMP_ZONES", "1")] if ZONES else []))
    cbs = [fp.cb_descriptor(0, FP32, T * 128, 2 * B, crs), fp.cb_descriptor(1, FP32, 128, N, crs),
           fp.cb_descriptor(2, FP32, 4096, 1, crs), fp.cb_descriptor(3, FP32, 64, 1, crs)]
    fp.run_program([lg, vocab_ar, out], fp.program_descriptor([reader, writer], cbs, [fp.semaphore_descriptor(0, crs)]))
    out.update_tensor_topology(lg.tensor_topology())
    return out
