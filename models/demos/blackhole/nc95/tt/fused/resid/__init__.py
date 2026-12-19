# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 fused residual-stream program (N6a): one program for a block's stream write and the reads that follow it.

    write:  S'_s = S_s * ret_s + y * w_s                                  (ops.write; optional)
    read r: bf16( rms( bf16( sum_s f_s S'_s ) ) * norm_w_r )               (ops.read; 0..2 reads)

S fp32 [1, 3, rows, D] with rows <= 16 (one tile row: decode / verify rows 1..8, B=2 included); y fp32 or bf16
[1, 1, rows, D] or the all-gathered TP partials [tp, 1, rows, D] (summed in card order: ops.all_reduce's sum); norm weights fp32 [1, 1, 32, D] with the weight replicated on every row (`replicate_rows`). The
scalars (ret, w, f) are host floats (the model's static connection factors). N cores split the hidden; the RMS
statistic sums every core's partial (exchanged through L1 with semaphores), in core order on every core.
"""

from __future__ import annotations

import os
import struct

import torch
import ttnn

from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = "models/demos/blackhole/nc95/tt/fused/resid/kernels"
READER, COMPUTE, WRITER, PROBE = (f"{KDIR}/{n}.cpp" for n in ("reader", "compute", "writer", "noc_probe"))
BF16, FP32 = ttnn.bfloat16, ttnn.float32
MAX_ROWS = 16
CORES = int(os.environ.get("NC95_RESID_CORES", "32"))  # card: 32 fastest of 12/24/32/48/96 (N6a)
_NOC = {}


def f32bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def replicate_rows(w_host: torch.Tensor, mesh):
    """fp32 [1, 1, 32, D] (the weight on every row) from a host vector [D]."""
    w = w_host.float().reshape(1, 1, 1, -1).expand(1, 1, 32, -1).contiguous()
    return ttnn.from_torch(w, dtype=FP32, layout=ttnn.TILE_LAYOUT, device=mesh,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), memory_config=ttnn.DRAM_MEMORY_CONFIG)


def noc_coords(mesh):
    """logical (x, y) -> (noc0 x, noc0 y, noc1 x, noc1 y), probed once per mesh (identical on every device)."""
    key = id(mesh)
    if key not in _NOC:
        grid = mesh.compute_with_storage_grid_size()
        cores = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)]
        out = fp.allocate((1, 1, 32, 32 * len(cores)), ttnn.uint32, ttnn.TILE_LAYOUT, mesh)
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        probe = fp.writer_kernel(PROBE, crs, fp.accessor_args(out), [(c, [out.buffer_address(), i]) for i, c in enumerate(cores)])
        fp.run_program([out, out], fp.program_descriptor([probe], cbs=[fp.cb_descriptor(0, ttnn.uint32, fp.TILE_BYTES[ttnn.uint32], 1, crs)]))
        maps = []
        for shard in ttnn.get_device_tensors(out):
            words = ttnn.to_torch(shard).reshape(32, len(cores), 32)[0]
            maps.append({(c.x, c.y): tuple(int(words[i, j]) for j in range(4)) for i, c in enumerate(cores)})
        ttnn.deallocate(out)
        assert all(m == maps[0] for m in maps[1:]), "NoC maps differ across devices"
        _NOC[key] = (mesh, maps[0])  # keep the mesh alive with its map (no id reuse while cached)
    return _NOC[key][1]


def cores_for(mesh, n):
    grid = mesh.compute_with_storage_grid_size()
    assert n <= grid.x * grid.y
    return [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(n)]


def cb_table(K, N, reads, y_dtype, NS=3, YP=1):
    G = (N + 3) // 4
    R = max(reads, 1)
    return (
        (0, FP32, NS * K), (1, y_dtype, YP * K), (2, FP32, R * K), (3, FP32, 1), (4, FP32, R * G), (5, FP32, 3 * K),
        (6, FP32, R * K), (7, FP32, K), (8, FP32, R), (9, FP32, 1), (10, FP32, 1), (11, FP32, 1), (12, BF16, R * K),
    )


def run(S, *, y=None, ret=None, wr=None, reads=(), cores: int | None = None):
    """Returns (S' or None, [outputs of the reads]). reads: [(f[3] host floats, norm_w replicated fp32 [1,1,32,D])]."""
    mesh = S.device()
    sh = tuple(S.padded_shape)
    rows = int(tuple(S.shape)[-2])
    NS = sh[1]
    assert NS in (1, 3) and sh[2] == 32 and rows <= MAX_ROWS, sh
    assert NS == 3 or y is None, "one stream: reads only"
    D = sh[3]
    DT = D // 32
    N = cores or max(n for n in range(1, min(CORES, DT) + 1) if DT % n == 0)  # D = 768: 24
    assert DT % N == 0, (DT, N)
    K = DT // N
    write = y is not None
    nr = len(reads)
    assert write or nr > 0 and nr <= 2
    cs = cores_for(mesh, N)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cs])
    noc = noc_coords(mesh)
    y_dtype = y.dtype if write else FP32
    YP = int(tuple(y.shape)[0]) if write else 1  # gathered TP partials (ops.all_gather_parts): summed in order
    assert not write or tuple(y.shape)[1:] == (1, rows, D), (tuple(y.shape), rows, D)
    y_t = y if write else S
    nws = [r[1] for r in reads] + [S] * (2 - nr)
    Sn = fp.allocate(list(tuple(S.shape)), FP32, ttnn.TILE_LAYOUT, mesh) if write else None
    outs = [fp.allocate([1, 1, rows, D], BF16, ttnn.TILE_LAYOUT, mesh) for _ in range(nr)]
    out_t = outs + [Sn if write else S] * (2 - nr)
    sn_t = Sn if write else S

    r_cta = [K, N, int(write), nr, DT, fp.TILE_BYTES[y_dtype]]
    for t in (S, y_t, *nws):
        r_cta += fp.accessor_args(t)
    w_cta = [K, N, int(write), nr, DT]
    for t in (sn_t, *out_t):
        w_cta += fp.accessor_args(t)
    c_rt = [f32bits(v) for v in (list(ret) if write else [0.0] * 3) + (list(wr) if write else [0.0] * 3)]
    for f, _ in reads:
        assert len(f) == NS
        c_rt += [f32bits(v) for v in f]
    nocs = [v for c in cs for v in noc[(c.x, c.y)]]
    r_rt, w_rt = [], []
    for i, c in enumerate(cs):
        r_rt.append((c, [S.buffer_address(), y_t.buffer_address(), nws[0].buffer_address(), nws[1].buffer_address(),
                         i * K, 0, 1]))
        w_rt.append((c, [sn_t.buffer_address(), out_t[0].buffer_address(), out_t[1].buffer_address(), i * K, i, 0, 1,
                         *nocs]))
    defs = [("RESID_NS", str(NS)), ("RESID_YP", str(YP))]
    reader = fp.reader_kernel(READER, crs, r_cta, r_rt, defines=defs)
    writer = fp.writer_kernel(WRITER, crs, w_cta, w_rt)
    copy = [0, 2, 4, 5, 6, 7, 11] + ([1] if y_dtype == FP32 else [])
    compute = fp.compute_kernel(COMPUTE, crs, [K, N, int(write), nr, DT], [(c, c_rt) for c in cs], defs, fp32_dest=True,
                                unpack_to_dest_fp32=tuple(copy))
    cbs = [fp.cb_descriptor(i, dt, fp.TILE_BYTES[dt], n, crs) for i, dt, n in cb_table(K, N, nr, y_dtype, NS, YP)]
    sems = [fp.semaphore_descriptor(0, crs), fp.semaphore_descriptor(1, crs)]
    desc = fp.program_descriptor([reader, writer, compute], cbs, sems)
    io = [S] + ([y] if write else []) + [r[1] for r in reads] + ([Sn] if write else []) + outs
    fp.run_program(io, desc)
    for t in ([Sn] if write else []) + outs:
        t.update_tensor_topology(S.tensor_topology())
    return Sn, outs


def norm(x, nw_rep, cores: int | None = None):
    """bf16(rms(bf16(x)) * w) of an fp32 [1, 1, rows, D] (Ops.rms after an Ops.bf16 round trip, then Ops.bf16): the
    one-stream read. nw_rep: `replicate_rows` of the weight."""
    return run(x, reads=[((1.0,), nw_rep)], cores=cores)[1][0]
