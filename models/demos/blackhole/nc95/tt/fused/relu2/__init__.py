# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 fused clamped relu^2 (N6a): bf16(relu(clamp * tanh(x / clamp))^2) as one program (Ops.relu2 + Ops.bf16 are
7 programs). bf16 tile input; `gather=True` takes the indexed experts' [1, S, 1, H] layout (slot s = row 0 of tile row
s) directly, packing 16 slots per compact tile and writing rows 0..1 of each slot's tile back (row 1 is padding), so
the flat path's two reshapes go too.
"""

from __future__ import annotations

import os
import struct

import ttnn

from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = "models/demos/blackhole/nc95/tt/fused/relu2/kernels"
READER, COMPUTE, WRITER = (f"{KDIR}/{n}.cpp" for n in ("reader", "compute", "writer"))
ROWS_READER, ROWS_WRITER = (f"{KDIR}/{n}.cpp" for n in ("rows_reader", "rows_writer"))
BF16 = ttnn.bfloat16
CORES = int(os.environ.get("NC95_RELU2_CORES", "64"))  # plain (card: 64 ~ 128 > 32)
ROWS_CORES = int(os.environ.get("NC95_RELU2_ROWS_CORES", "110"))  # N26 rows mode (prefill)
ROWS_RB = int(os.environ.get("NC95_RELU2_ROWS_RB", "4"))  # row tiles per rows-mode unit
GATHER_CORES = int(os.environ.get("NC95_RELU2_GATHER_CORES", "128"))  # gather: the 64 B reads spread (card: 128 > 64 > 32)


def f32bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def run(x, clamp: float, *, gather: bool = False, cores: int | None = None, shard=None):
    """shard (N29, plain mode, one tile row): an L1 width-sharded memory config (a DRAM-sharded matmul's activation
    layout): the output tiles are also written there; returns (out, shard tensor)."""
    mesh = x.device()
    assert x.dtype == BF16 and x.layout == ttnn.TILE_LAYOUT
    sh = tuple(x.padded_shape)
    NT = sh[-1] // 32
    if gather:
        assert sh[0] == 1 and sh[2] == 32, sh
        SR = int(tuple(x.shape)[1])
        CT = (SR + 15) // 16
    else:
        assert all(v == 1 for v in sh[:-2]), sh
        SR = sh[-2] // 32
        CT = SR
    out = fp.allocate(list(tuple(x.shape)), BF16, ttnn.TILE_LAYOUT, mesh)
    sh_rt, sht = [0, 1, 0], None
    if shard is not None:
        from models.demos.blackhole.nc95.tt.fused import resid

        assert not gather and SR == 1, "shard: plain mode, one tile row"
        spec = shard.shard_spec
        sw = int(spec.shape[1])
        assert shard.memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED and int(spec.shape[0]) == 32 and sw % 32 == 0
        scs = [c for rg in spec.grid.ranges() for c in resid._range_cores(rg)]
        assert len(scs) * sw == sh[-1], (len(scs), sw, sh)
        sht = fp.allocate(list(tuple(x.shape)), BF16, ttnn.TILE_LAYOUT, mesh, shard)
        noc = resid.noc_coords(mesh)
        sh_rt = [sht.buffer_address(), sw // 32, len(scs)] + [v for c in scs for v in noc[(c.x, c.y)]]
    grid = mesh.compute_with_storage_grid_size()
    N = min(cores or (GATHER_CORES if gather else CORES), NT, grid.x * grid.y)
    per, extra = divmod(NT, N)
    work, c0 = [], 0
    for i in range(N):
        nc = per + (1 if i < extra else 0)
        work.append((ttnn.CoreCoord(i % grid.x, i // grid.x), c0, nc))
        c0 += nc
    kernels = []
    cta = [int(gather), SR, NT]
    groups = {}
    for core, c0, nc in work:
        groups.setdefault(nc, []).append((core, c0))
    for nc, cs in groups.items():
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _ in cs])
        kernels.append(fp.reader_kernel(READER, crs, cta + fp.accessor_args(x), [(c, [x.buffer_address(), a, nc]) for c, a in cs]))
        kernels.append(fp.writer_kernel(WRITER, crs, cta + fp.accessor_args(out) + [sh_rt[2]], [(c, [out.buffer_address(), a, nc, *sh_rt]) for c, a in cs]))
        kernels.append(fp.compute_kernel(COMPUTE, crs, [nc * CT, f32bits(clamp), f32bits(1.0 / clamp)], fp32_dest=True))
    allc = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])
    tb = fp.TILE_BYTES[BF16]
    cbs = [fp.cb_descriptor(0, BF16, tb, 2 * CT, allc), fp.cb_descriptor(16, BF16, tb, 2 * CT, allc)]
    fp.run_program([x, out] + ([sht] if sht is not None else []), fp.program_descriptor(kernels, cbs))
    out.update_tensor_topology(x.tensor_topology())
    if sht is not None:
        sht.update_tensor_topology(x.tensor_topology())
        return out, sht
    return out


def run_rows(x, clamp: float, *, cores: int | None = None, rb: int | None = None):
    """N26: the plain mode's math for prefill rows: bf16 TILE [1, 1, T, H] (any T), work units of `rb` row tiles of
    one column dealt contiguously over the cores (the plain mode keeps a whole column of row tiles in L1)."""
    mesh = x.device()
    assert x.dtype == BF16 and x.layout == ttnn.TILE_LAYOUT
    sh = tuple(x.padded_shape)
    assert all(v == 1 for v in sh[:-2]), sh
    SR, NT = sh[-2] // 32, sh[-1] // 32
    RB = max(1, min(rb or ROWS_RB, SR))
    NB = -(-SR // RB)
    units = NT * NB
    out = fp.allocate(list(tuple(x.shape)), BF16, ttnn.TILE_LAYOUT, mesh)
    grid = mesh.compute_with_storage_grid_size()
    N = min(cores or ROWS_CORES, units, grid.x * grid.y)
    per, extra = divmod(units, N)
    work, u0 = [], 0
    for i in range(N):
        nu = per + (1 if i < extra else 0)
        work.append((ttnn.CoreCoord(i % grid.x, i // grid.x), u0, nu))
        u0 += nu
    cta = [SR, NT, RB]
    kernels, groups = [], {}
    for core, a, nu in work:
        groups.setdefault(nu, []).append((core, a))
    for nu, cs in groups.items():
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _ in cs])
        kernels.append(fp.reader_kernel(ROWS_READER, crs, cta + fp.accessor_args(x), [(c, [x.buffer_address(), a, nu]) for c, a in cs]))
        kernels.append(fp.writer_kernel(ROWS_WRITER, crs, cta + fp.accessor_args(out), [(c, [out.buffer_address(), a, nu]) for c, a in cs]))
        kernels.append(fp.compute_kernel(COMPUTE, crs, [nu * RB, f32bits(clamp), f32bits(1.0 / clamp)], fp32_dest=True))
    allc = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])
    tb = fp.TILE_BYTES[BF16]
    cbs = [fp.cb_descriptor(0, BF16, tb, 2 * RB, allc), fp.cb_descriptor(16, BF16, tb, 2 * RB, allc)]
    fp.run_program([x, out], fp.program_descriptor(kernels, cbs))
    out.update_tensor_topology(x.tensor_topology())
    return out
