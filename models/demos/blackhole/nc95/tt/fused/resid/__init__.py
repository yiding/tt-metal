# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 fused residual-stream program (N6a): one program for a block's stream write and the reads that follow it.

    write:  S'_s = S_s * ret_s + y * w_s                                  (ops.write; optional)
    read r: bf16( rms( bf16( sum_s f_s S'_s ) ) * norm_w_r )               (ops.read; 0..2 reads)

S fp32 [1, 3, rows, D] with rows <= 16 (one tile row: decode / verify rows 1..8, B=2 included); y fp32 or bf16
[1, 1, rows, D] or the all-gathered TP partials [tp, 1, rows, D] (summed in card order: ops.all_reduce's sum; TILE, or
N39's row-major live rows, tt/fused/ar_rows); norm weights fp32 [1, 1, 32, D] with the weight replicated on every row (`replicate_rows`). The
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
# N41: the element-wise SFPU ops over the live rows only (kernels/live_rows.h; the decode / verify forms here and the
# fused LayerNorm, tt/fused/ln). Live rows bitwise the whole-tile ops; tile padding rows keep their inputs. 0 = whole tiles.
LIVE_ROWS = os.environ.get("NC95_RESID_LIVE_ROWS", "1") != "0"
# NX1 measurement only: profiler zones in the decode / verify program's three kernels (kernels/resid_zone.h); off = the
# zone-free build (the writer then gets no defines, as before)
ZONES = os.environ.get("NC95_RESID_ZONES", "0") == "1"
# Resid bundle switches (default on, RB1 bench 12-25; 0 = the previous program): T1 the 1.0 tile filled after the
# inputs' push; C3 the partials gathered at core 0 and broadcast back once (cores on a logical rectangle,
# kernels/writer.cpp). (T2, stateful row-part reads, was dropped: no gain at 1-3 rows, +0.7..1.9 us at 12.)
T1 = os.environ.get("NC95_RESID_T1", "1") == "1"
C3 = os.environ.get("NC95_RESID_C3", "1") == "1"
# RECT_AT: the C3 rectangle's logical origin "x,y" (a negative value: flush with the far edge, -1 = right / bottom).
# Default -1,-1 = the bottom-right corner (RB1 q4 placement bench 12-25: the only places that pass every bar are the
# right edge ones, bottom right best, mean 12-row gain -2.16 us; the top-left corner is slow for small DRAM reads).
# RECT (bench only) puts a program WITHOUT C3 on the same rectangle cores (to separate the placement from the exchange)
RECT_AT = tuple(int(v) for v in os.environ.get("NC95_RESID_RECT_AT", "-1,-1").split(","))
RECT = os.environ.get("NC95_RESID_RECT", "0") == "1"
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


def rect_cores(mesh, n, at=(0, 0)):
    """C3: n cores on a logical rectangle w x h (the widest w <= grid.x dividing n with h <= grid.y), row-major, and
    the multicast rectangle (NoC 0 numbers x0, y0, x1, y1). Every grid Tensix inside that NoC rectangle must be one of
    the n cores (non-Tensix columns inside it are masked by firmware on BH), and both NoCs must use the same numbers."""
    grid = mesh.compute_with_storage_grid_size()
    gx, gy = int(grid.x), int(grid.y)
    w = next((w for w in range(min(gx, n), 0, -1) if n % w == 0 and n // w <= gy), None)
    assert w is not None, f"resid C3: no rectangle of {n} cores in the {gx} x {gy} grid"
    h = n // w
    x0 = at[0] if at[0] >= 0 else gx - w
    y0 = at[1] if at[1] >= 0 else gy - h
    assert 0 <= x0 and x0 + w <= gx and 0 <= y0 and y0 + h <= gy, f"resid C3: {w} x {h} at {at} leaves the {gx} x {gy} grid"
    cs = [ttnn.CoreCoord(x0 + x, y0 + y) for y in range(h) for x in range(w)]
    noc = noc_coords(mesh)
    assert all(noc[(c.x, c.y)][:2] == noc[(c.x, c.y)][2:] for c in cs), "resid C3: NoC 0 and NoC 1 numbers differ"
    xs = [noc[(c.x, c.y)][0] for c in cs]
    ys = [noc[(c.x, c.y)][1] for c in cs]
    rect = (min(xs), min(ys), max(xs), max(ys))
    inside = {(x, y) for x in range(gx) for y in range(gy)
              if rect[0] <= noc[(x, y)][0] <= rect[2] and rect[1] <= noc[(x, y)][1] <= rect[3]}
    assert inside == {(c.x, c.y) for c in cs}, f"resid C3: the NoC rectangle {rect} holds other cores"
    return cs, rect


def cb_table(K, N, reads, y_dtype, NS=3, YP=1, SP=1, Z=False):
    G = (N + 3) // 4
    R = max(reads, 1)
    return (
        (0, FP32, NS * SP * K), (1, y_dtype, YP * K), (2, FP32, R * K), (3, FP32, 1), (4, FP32, R * G), (5, FP32, 3 * K),
        (6, FP32, R * K), (7, FP32, K), (8, FP32, R), (9, FP32, 1), (10, FP32, 1), (11, FP32, 1), (12, BF16, R * K),
    ) + (((13, FP32, K),) if Z else ())


class ZParts:
    """A block output as the gathered TP partials g [tp, 1, rows, D] fp32 plus a replicated term z [1, 1, rows, D]
    fp32 that every card adds as zs * z before the all-reduce (MoE tail: part_c + routed / tp; N18): y = sum_c (g_c +
    zs * z), each card's add and the card-order sum as in the composed ops. resid.run takes it as y (rows <= MAX_ROWS)."""

    def __init__(self, g, z, zs):
        self.g, self.z, self.zs = g, z, float(zs)

    def resolve(self):
        """the composed y (the gathered parts with zs * z added to each): for consumers other than resid.run"""
        tp = int(tuple(self.g.shape)[0])
        h = ttnn.multiply(self.z, self.zs)
        sh = list(tuple(self.g.shape))
        ps = [ttnn.add(ttnn.slice(self.g, [c, 0, 0, 0], [c + 1] + sh[1:]), h) for c in range(tp)]
        return ps[0] if tp == 1 else ttnn.concat(ps, dim=0)


def run(S, *, y=None, ret=None, wr=None, reads=(), cores: int | None = None, shards=None, add=None, keep=False):
    """Returns (S' or None, [outputs of the reads]).
    shards (N29, decode rows only): per read None or an L1 width-sharded memory config (the DRAM-sharded matmul's
    activation layout, tt/dsmm Plan.activation_memory_config): that read's tiles are also written there; the outputs
    are then (dram, shard) pairs for those reads. reads: [(f[3] host floats, norm_w replicated fp32 [1,1,32,D])].
    y: [1|tp, 1, rows, D] or ZParts. A one-stream S (reads only) may be gathered partials [tp, 1, rows, D] (summed in
    card order first; N18). More than MAX_ROWS rows (prefill): the rows form (run_rows).
    add (N49, the one-stream fold of the MTP layer's ARs): S is the gathered parts [tp, 1, rows, D] (TILE or N39 rows)
    or a ZParts; v = sum_c (S_c [+ zs * z]) + add (add fp32 TILE [1, 1, rows, D]; ops.all_reduce's card-order sum, then
    ttnn.add) and the reads mix v; keep: v is also returned as S' fp32 [1, 1, rows, D] (else None)."""
    z = None
    if add is not None:
        assert y is None and int(tuple(add.shape)[-2]) <= MAX_ROWS and add.dtype == FP32, "fold: one stream, decode rows"
        assert add.layout == ttnn.TILE_LAYOUT, add.layout
        if isinstance(S, ZParts):
            S, z, zs = S.g, S.z, S.zs
    else:
        assert not keep, "keep: a fold"
    mesh = S.device()
    sh = tuple(S.padded_shape)
    rows = int(tuple(S.shape)[-2])
    if isinstance(y, ZParts):
        if rows > MAX_ROWS:
            y = y.resolve()
        else:
            y, z, zs = y.g, y.z, y.zs
    if rows > MAX_ROWS:
        assert not shards or not any(shards), "rows form: no shards"
        assert sh[0] == 1, "rows form: no S parts"
        return run_rows(S, y=y, ret=ret, wr=wr, reads=reads, cores=cores)
    NS = sh[1]
    SP = sh[0]
    s_rm = S.layout == ttnn.ROW_MAJOR_LAYOUT  # N39: gathered row-major parts (tt/fused/ar_rows)
    if s_rm:
        assert NS == 1 and SP > 1 and S.dtype == FP32 and y is None, (sh, S.dtype)  # (a fold's add is not y)
        sh = (SP, 1, 32, sh[3])
    assert NS in (1, 3) and sh[2] == 32 and rows <= MAX_ROWS, sh
    assert SP == 1 or NS == 1 and y is None, "S parts: a one-stream read"
    assert NS == 3 or y is None, "one stream: reads only"
    fold = add is not None
    assert not fold or (NS == 1 and S.dtype == FP32 and tuple(add.shape)[1:] == (1, rows, sh[3])), (sh, tuple(add.shape))
    D = sh[3]
    DT = D // 32
    N = cores or max(n for n in range(1, min(CORES, DT) + 1) if DT % n == 0)  # D = 768: 24
    assert DT % N == 0, (DT, N)
    K = DT // N
    write = y is not None
    nr = len(reads)
    assert write or nr > 0 and nr <= 2
    if C3 or RECT:
        cs, rect = rect_cores(mesh, N, RECT_AT)
    else:
        cs = cores_for(mesh, N)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cs])
    noc = noc_coords(mesh)
    y_dtype = y.dtype if write else FP32  # a fold's add: fp32
    y_rm = write and y.layout == ttnn.ROW_MAJOR_LAYOUT  # N39: gathered row-major parts (tt/fused/ar_rows)
    assert not y_rm or y_dtype == FP32, y_dtype
    YP = int(tuple(y.shape)[0]) if write else 1  # gathered TP partials (ops.all_gather_parts): summed in order
    assert not write or tuple(y.shape)[1:] == (1, rows, D), (tuple(y.shape), rows, D)
    y_t = y if write else (add if fold else S)
    nws = [r[1] for r in reads] + [S] * (2 - nr)
    if z is not None:
        assert tuple(z.padded_shape) == (1, 1, 32, D) and z.dtype == FP32, (tuple(z.padded_shape), z.dtype)
    z_t = z if z is not None else S
    if write:
        Sn = fp.allocate(list(tuple(S.shape)), FP32, ttnn.TILE_LAYOUT, mesh)
    else:
        Sn = fp.allocate([1, 1, rows, D], FP32, ttnn.TILE_LAYOUT, mesh) if keep else None
    outs = [fp.allocate([1, 1, rows, D], BF16, ttnn.TILE_LAYOUT, mesh) for _ in range(nr)]
    out_t = outs + [Sn if Sn is not None else S] * (2 - nr)
    sn_t = Sn if Sn is not None else S

    shards = list(shards or []) + [None] * (nr - len(shards or []))
    sh_t, mask, tpc, sh_cores = [None, None], 0, 1, []
    for r, mc in enumerate(shards[:nr]):
        if mc is None:
            continue
        spec = mc.shard_spec
        sw = int(spec.shape[1])
        assert mc.memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED and int(spec.shape[0]) == 32 and sw % 32 == 0, mc
        cs_r = [c for rg in spec.grid.ranges() for c in _range_cores(rg)]
        assert len(cs_r) * sw == D, (len(cs_r), sw, D)
        assert not sh_cores or (cs_r == sh_cores and sw // 32 == tpc), "shards of one program share the grid"
        sh_cores, tpc = cs_r, sw // 32
        sh_t[r] = fp.allocate([1, 1, rows, D], BF16, ttnn.TILE_LAYOUT, mesh, mc)
        mask |= 1 << r
    from models.demos.blackhole.nc95.tt.fused.resid import rust

    why = rust.unsupported_step(rows=rows, n=N, reads=nr, parts=SP, y_parts=YP, fp32=y_dtype == FP32)
    if rust.select("step", why or ("zones" if ZONES else None)):
        rust.step(S, y, add, z, Sn, reads, outs, sh_t, ret=ret, wr=wr, by=zs if z is not None else 0.0, n=N)
        for t in ([Sn] if Sn is not None else []) + outs + [t for t in sh_t if t is not None]:
            t.update_tensor_topology(S.tensor_topology())
        return Sn, [o if sh_t[r] is None else (o, sh_t[r]) for r, o in enumerate(outs)]
    sh_rt = [t.buffer_address() if t is not None else 0 for t in sh_t] + [len(sh_cores)]
    sh_rt += [v for c in sh_cores for v in noc[(c.x, c.y)]]

    r_cta = [K, N, int(write), nr, DT, fp.TILE_BYTES[y_dtype]]
    for t in (S, y_t, *nws, z_t):
        r_cta += fp.accessor_args(t)
    w_cta = [K, N, 1 if write else (2 if keep else 0), nr, DT, mask, tpc]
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
                         i * K, 0, 1, z_t.buffer_address()]))
        w_rt.append((c, [sn_t.buffer_address(), out_t[0].buffer_address(), out_t[1].buffer_address(), i * K, i, 0, 1,
                         *nocs, *sh_rt] + ([*rect, 2] if C3 else [])))
    defs = [("RESID_NS", str(NS)), ("RESID_YP", str(YP)), ("RESID_ROWS", str(rows))]  # N17: row-invariant sums
    if LIVE_ROWS:
        defs.append(("RESID_LIVE", "1"))  # N41 (rows <= MAX_ROWS = 16 here)
    if SP > 1:
        defs.append(("RESID_SP", str(SP)))
    if s_rm:
        defs.append(("RESID_S_RM", "1"))
    if y_rm:
        defs.append(("RESID_Y_RM", "1"))
    if z is not None:
        defs += [("RESID_Z", "1"), ("RESID_ZS", f"{f32bits(zs):#x}u")]
    if fold:
        defs.append(("RESID_A", "1"))
    if ZONES:
        defs.append(("RESID_ZONES", "1"))
    if T1:
        defs.append(("RESID_ONES_LATE", "1"))
    if C3:
        defs.append(("RESID_XC", "1"))
    reader = fp.reader_kernel(READER, crs, r_cta, r_rt, defines=defs)
    wdefs = ([("RESID_ZONES", "1")] if ZONES else []) + ([("RESID_XC", "1")] if C3 else [])
    writer = fp.writer_kernel(WRITER, crs, w_cta, w_rt, defines=wdefs) if wdefs else \
        fp.writer_kernel(WRITER, crs, w_cta, w_rt)
    copy = [0, 2, 4, 5, 6, 7, 11] + ([1] if y_dtype == FP32 else []) + ([13] if z is not None else [])
    compute = fp.compute_kernel(COMPUTE, crs, [K, N, int(write), nr, DT], [(c, c_rt) for c in cs], defs, fp32_dest=True,
                                unpack_to_dest_fp32=tuple(copy))
    cbs = [fp.cb_descriptor(i, dt, fp.TILE_BYTES[dt], n, crs) for i, dt, n in cb_table(K, N, nr, y_dtype, NS, YP, SP, z is not None)]
    sems = [fp.semaphore_descriptor(0, crs), fp.semaphore_descriptor(1, crs)]
    if C3:
        sems.append(fp.semaphore_descriptor(2, crs, 1))  # the flag broadcast's source word (never written)
    desc = fp.program_descriptor([reader, writer, compute], cbs, sems)
    shs = [t for t in sh_t if t is not None]
    io = [S] + ([y] if write else []) + ([add] if fold else []) + ([z] if z is not None else []) + [r[1] for r in reads] + \
        ([Sn] if Sn is not None else []) + outs + shs
    fp.run_program(io, desc)
    for t in ([Sn] if Sn is not None else []) + outs + shs:
        t.update_tensor_topology(S.tensor_topology())
    return Sn, [o if sh_t[r] is None else (o, sh_t[r]) for r, o in enumerate(outs)]


def _range_cores(rg):
    """the cores of a CoreRange, row-major (the ROW_MAJOR shard orientation's order)"""
    a, b = rg.start, rg.end
    return [ttnn.CoreCoord(x, y) for y in range(a.y, b.y + 1) for x in range(a.x, b.x + 1)]


def norm(x, nw_rep, cores: int | None = None, shard=None):
    """bf16(rms(bf16(x)) * w) of an fp32 [1, 1, rows, D] (Ops.rms after an Ops.bf16 round trip, then Ops.bf16): the
    one-stream read. nw_rep: `replicate_rows` of the weight. x may be the gathered TP partials [tp, 1, rows, D] (rows <=
    MAX_ROWS): x = x_0 + x_1 + ... first, ops.all_reduce's sum (N18)."""
    return run(x, reads=[((1.0,), nw_rep)], cores=cores, shards=[shard])[1][0]


# ------------------------------------------------------------------------------------------------ prefill rows (N9)
# One core per row tile (all D columns): no cross-core statistic. Column chunks of ROWS_KC tiles stream through; the
# bf16 mixes of the row tile stay in L1 for the second (normalize) pass; norm weights are bf16 (exact: the checkpoint's
# norm weights are bf16 values), rows replicated, resident per core.
ROWS_KC = int(os.environ.get("NC95_RESID_ROWS_KC", "4"))
ROWS_DEFINES = ()  # measurement only: ROWS_SPREAD, ROWS_NO_READ, ROWS_NO_WRITE (kernels/rows_cbs.h, tools/rows_limits.py)
_BF16_NW = {}


def _nw_bf16(nw_rep):
    """bf16 copy of a replicated fp32 norm weight (cached per source tensor; the source is kept alive with it)."""
    key = id(nw_rep)
    hit = _BF16_NW.get(key)
    if hit is None or hit[0] is not nw_rep:
        w = ttnn.to_torch(ttnn.get_device_tensors(nw_rep)[0]).float()
        assert torch.equal(w.bfloat16().float(), w), "rows form: norm weights must be bf16 values"
        hit = (nw_rep, ttnn.typecast(nw_rep, BF16))
        _BF16_NW[key] = hit
    return hit[1]


def rows_cb_table(NS, YP, KC, DT, R, y_dtype):
    yb = fp.TILE_BYTES[y_dtype]
    Rm = max(R, 1)
    return (
        (0, FP32, 4096, 2 * NS * KC), (1, y_dtype, yb, 2 * YP * KC), (2, BF16, 2048, Rm * DT), (3, FP32, 4096, 1),
        (4, FP32, 4096, 3 * KC), (5, FP32, 4096, 3 * KC), (6, BF16, 2048, Rm * DT), (7, FP32, 4096, KC),
        (8, FP32, 4096, 2), (9, FP32, 4096, 1), (10, FP32, 4096, 1), (11, FP32, 4096, 1), (12, BF16, 2048, 2 * KC),
        (13, FP32, 4096, 2),
    )


ROWS_COPY_CBS = (0, 4, 5, 7, 8, 11, 13)


def run_rows(S, *, y=None, ret=None, wr=None, reads=(), cores: int | None = None):
    """The rows form of `run` (any row count; one core per row tile). Same arguments and results."""
    from models.demos.blackhole.nc95.tt import fused as F

    mesh = S.device()
    sh = tuple(S.padded_shape)
    NS, Tp, D = sh[1], sh[2], sh[3]
    assert NS in (1, 3) and Tp % 32 == 0 and D % 32 == 0
    assert NS == 3 or y is None, "one stream: reads only"
    RT, DT = Tp // 32, D // 32
    KC = ROWS_KC
    assert DT % KC == 0, (DT, KC)
    write = y is not None
    nr = len(reads)
    assert (write or nr > 0) and nr <= 2
    y_dtype = y.dtype if write else FP32
    y_rm = write and y.layout == ttnn.ROW_MAJOR_LAYOUT  # N39: gathered row-major parts (tt/fused/ar_rows)
    assert not y_rm or y_dtype == FP32, y_dtype
    YP = int(tuple(y.shape)[0]) if write else 1
    if write:
        assert tuple(y.padded_shape)[1:] == (1, Tp, D), (tuple(y.padded_shape), Tp, D)
    work = F.grid_cores(mesh, min(RT, cores or RT))
    crs = F.core_ranges(work, mesh)
    nc = len(work)
    nws = [_nw_bf16(r[1]) for r in reads]
    nw_t = nws + [S] * (2 - nr)
    Sn = F.allocate(list(tuple(S.shape)), FP32, ttnn.TILE_LAYOUT, mesh) if write else None
    outs = [F.allocate(list(tuple(S.shape)[:1]) + [1] + list(tuple(S.shape)[2:]), BF16, ttnn.TILE_LAYOUT, mesh)
            for _ in range(nr)]
    from models.demos.blackhole.nc95.tt.fused.resid import rust

    why = rust.unsupported_rows(rows=int(tuple(S.shape)[2]), padded=Tp, tiles=DT, parts=YP if write else 0, fp32=y_dtype == FP32, tile_layout=not y_rm)
    if rust.select("rows", why or ("measurement defines" if ROWS_DEFINES else None)):
        rust.run_rows(S, y, Sn, [(f, w) for (f, _), w in zip(reads, nws)], outs, ret=ret, wr=wr, work=work, mesh=mesh)
        for t in ([Sn] if write else []) + outs:
            t.update_tensor_topology(S.tensor_topology())
        return Sn, outs
    y_t = y if write else S
    sn_t = Sn if write else S
    out_t = outs + [sn_t] * (2 - nr)
    named = {"ns": NS, "yp": YP, "kc": KC, "dt": DT, "rt": RT, "write": int(write), "reads": nr,
             "y_bytes": fp.TILE_BYTES[y_dtype], "inv_d_bits": f32bits(1.0 / D)}
    rows_defs = [(d, "1") for d in ROWS_DEFINES]
    r_in = (S, y_t, *nw_t)
    rd = F.reader(F.kernel_source("resid", "rows_reader.cpp"), crs, [v for t in r_in for v in F.accessor_args(t)],
                  [(w.core, [t.buffer_address() for t in r_in] + [w.index, nc]) for w in work], named=named, defines=rows_defs)
    w_out = (sn_t, *out_t)
    wt = F.writer(F.kernel_source("resid", "rows_writer.cpp"), crs, [v for t in w_out for v in F.accessor_args(t)],
                  [(w.core, [t.buffer_address() for t in w_out] + [w.index, nc]) for w in work], named=named, defines=rows_defs)
    c_rt = [f32bits(v) for v in (list(ret) if write else [0.0] * 3) + (list(wr) if write else [0.0] * 3)]
    for f, _ in reads:
        assert len(f) == NS
        c_rt += [f32bits(v) for v in f]
    copy = ROWS_COPY_CBS + ((1,) if y_dtype == FP32 else ())
    cp = F.compute(F.kernel_source("resid", "rows_compute.cpp"), crs, rt_args=[(w.core, [w.index, nc] + c_rt) for w in work],
                   named=named, fp32_dest=True, unpack_to_dest_fp32=copy)
    cbs = [F.cb(i, dt, pb, n, crs) for i, dt, pb, n in rows_cb_table(NS, YP, KC, DT, nr, y_dtype)]
    io = [S] + ([y] if write else []) + nws + ([Sn] if write else []) + outs
    F.run(io, F.program([rd, cp, wt], cbs))
    for t in ([Sn] if write else []) + outs:
        t.update_tensor_topology(S.tensor_topology())
    return Sn, outs
