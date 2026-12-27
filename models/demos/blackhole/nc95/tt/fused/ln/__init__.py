# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 fused LayerNorm (N11 item 3): bf16(((x - mean) * rsqrt(var + eps)) * w + b) of x [1, 1, rows, D] (rows <= 16)
as one program (the DSA indexer's q-input and k norms; replaces ~15 composed programs each). N cores split the hidden;
the row sums of x and x^2 are exchanged as in tt/fused/resid and summed in core order on every core. Not bitwise
against Ops.layer_norm: one-pass variance (E[x^2] - mean^2) and a different summation order (~1e-7 relative), output
rounded to bf16 (what both consumers do next).

NC95_LN_RUST=1 (default 0, the server's 1): the same in safe Rust (tt/fused/resid/rust.py), the same bits.

w_rep, b_rep: fp32 [1, 1, 32, D] (resid.replicate_rows of the host vectors).
"""

from __future__ import annotations

import os
import struct

import ttnn

from models.demos.blackhole.nc95.tt.fused import resid
from models.demos.blackhole.nc95.tt.fused.resid import rust
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = "models/demos/blackhole/nc95/tt/fused/ln/kernels"
READER, COMPUTE, WRITER = (f"{KDIR}/{n}.cpp" for n in ("reader", "compute", "writer"))
BF16, FP32 = ttnn.bfloat16, ttnn.float32
MAX_ROWS = 16
CORES = int(os.environ.get("NC95_LN_CORES", "32"))


def f32bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def run(x, w_rep, b_rep, eps: float, cores: int | None = None, shard=None):
    """shard (N29, rows <= 32): an L1 width-sharded memory config (a DRAM-sharded matmul's activation layout): the
    output tiles are also written there; returns (out, shard tensor)."""
    mesh = x.device()
    rows = int(tuple(x.shape)[-2])
    D = int(tuple(x.shape)[-1])
    assert rows <= MAX_ROWS and D % 32 == 0 and x.dtype in (BF16, FP32) and x.layout == ttnn.TILE_LAYOUT, (x.shape, x.dtype)
    DT = D // 32
    N = cores or max(n for n in range(1, min(CORES, DT) + 1) if DT % n == 0)
    assert DT % N == 0
    if rust.select("ln", rust.unsupported_ln(rows=rows, bf16=x.dtype == BF16, n=N)):
        out, sht = rust.ln(x, w_rep, b_rep, eps, n=N, shard=shard)
        return out if shard is None else (out, sht)
    K = DT // N
    G = (N + 3) // 4
    cs = resid.cores_for(mesh, N)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cs])
    noc = resid.noc_coords(mesh)
    out = fp.allocate([1, 1, rows, D], BF16, ttnn.TILE_LAYOUT, mesh)
    sh_rt, sht = [0, 1, 0], None
    if shard is not None:
        spec = shard.shard_spec
        sw = int(spec.shape[1])
        assert shard.memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED and int(spec.shape[0]) == 32 and sw % 32 == 0
        scs = [c for rg in spec.grid.ranges() for c in resid._range_cores(rg)]
        assert len(scs) * sw == D, (len(scs), sw, D)
        sht = fp.allocate([1, 1, rows, D], BF16, ttnn.TILE_LAYOUT, mesh, shard)
        sh_rt = [sht.buffer_address(), sw // 32, len(scs)] + [v for c in scs for v in noc[(c.x, c.y)]]
    xb = fp.TILE_BYTES[x.dtype]
    r_cta = [K, N, xb] + fp.accessor_args(x) + fp.accessor_args(w_rep) + fp.accessor_args(b_rep)
    w_cta = [K, N] + fp.accessor_args(out)
    nocs = [v for c in cs for v in noc[(c.x, c.y)]]
    r_rt = [(c, [x.buffer_address(), w_rep.buffer_address(), b_rep.buffer_address(), i * K, 0, 1]) for i, c in enumerate(cs)]
    w_cta = w_cta + [sh_rt[2]]  # N29: the shard core count (the runtime-arg count differs: its own program)
    w_rt = [(c, [out.buffer_address(), i * K, i, 0, 1, *nocs, *sh_rt]) for i, c in enumerate(cs)]
    c_rt = [(c, [f32bits(1.0 / D), f32bits(eps)]) for c in cs]
    reader = fp.reader_kernel(READER, crs, r_cta, r_rt)
    writer = fp.writer_kernel(WRITER, crs, w_cta, w_rt)
    copy = [2, 4, 6, 7, 11, 13, 14, 15, 16] + ([0] if x.dtype == FP32 else [])
    defs = [("LN_ROWS", str(rows))] + ([("LN_LIVE", "1")] if resid.LIVE_ROWS else [])  # N17 sums; N41 live rows
    compute = fp.compute_kernel(COMPUTE, crs, [K, N], c_rt, defs, fp32_dest=True,
                                unpack_to_dest_fp32=tuple(copy))
    table = ((0, x.dtype, K), (2, FP32, 2 * K), (3, FP32, 1), (4, FP32, 2 * G), (6, FP32, K), (7, FP32, K), (8, FP32, 2),
             (9, FP32, 1), (10, FP32, 1), (11, FP32, 1), (12, BF16, K), (13, FP32, 1), (14, FP32, 1), (15, FP32, 1),
             (16, FP32, 1))
    cbs = [fp.cb_descriptor(i, dt, fp.TILE_BYTES[dt], n, crs) for i, dt, n in table]
    sems = [fp.semaphore_descriptor(0, crs), fp.semaphore_descriptor(1, crs)]
    fp.run_program([x, w_rep, b_rep, out] + ([sht] if sht is not None else []), fp.program_descriptor([reader, writer, compute], cbs, sems))
    out.update_tensor_topology(x.tensor_topology())
    if sht is not None:
        sht.update_tensor_topology(x.tensor_topology())
        return out, sht
    return out
