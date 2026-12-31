# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 fused residual-stream program (N6a): one program for a block's stream write and the reads that follow it.

    write:  S'_s = S_s * ret_s + y * w_s                                  (ops.write; optional)
    read r: bf16( rms( bf16( sum_s f_s S'_s ) ) * norm_w_r )               (ops.read; 0..2 reads)

S fp32 [1, 3, rows, D] with rows <= 16 (one tile row: decode / verify rows 1..8, B=2 included); y fp32 or bf16
[1, 1, rows, D] or the all-gathered TP partials [tp, 1, rows, D] (summed in card order: ops.all_reduce's sum; TILE, or
N39's row-major live rows, tt/fused/ar_rows); norm weights fp32 [1, 1, 32, D] with the weight replicated on every row (`replicate_rows`). The
scalars (ret, w, f) are host floats (the model's static connection factors). N cores split the hidden; one more adds
their partial sums for the RMS statistic and gives it back. More rows (prefill): `run_rows`, one core per row tile.
The kernels are in safe Rust (rust.py).
"""

from __future__ import annotations

import os

import torch
import ttnn

from models.demos.blackhole.nc95.tt.fused.rust_toolchain import refuse
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

BF16, FP32 = ttnn.bfloat16, ttnn.float32
MAX_ROWS = 16
CORES = 32  # card: 32 fastest of 12/24/32/48/96 (N6a); also the most that rust.MAX_CORES has room for
# The cores are a logical rectangle, RECT_AT its origin "x,y" (a negative value: flush with the far edge, -1 = right / bottom).
# Default -1,-1 = the bottom-right corner (RB1 q4 placement bench 12-25: the only places that pass every bar are the
# right edge ones, bottom right best, mean 12-row gain -2.16 us; the top-left corner is slow for small DRAM reads).
RECT_AT = tuple(int(v) for v in os.environ.get("NC95_RESID_RECT_AT", "-1,-1").split(","))
_NOC = {}


def replicate_rows(w_host: torch.Tensor, mesh):
    """fp32 [1, 1, 32, D] (the weight on every row) from a host vector [D]."""
    w = w_host.float().reshape(1, 1, 1, -1).expand(1, 1, 32, -1).contiguous()
    return ttnn.from_torch(w, dtype=FP32, layout=ttnn.TILE_LAYOUT, device=mesh,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), memory_config=ttnn.DRAM_MEMORY_CONFIG)


def noc_coords(mesh):
    """logical (x, y) -> the core's numbers on the NoCs, the same on both and on every card, for all cores of the grid"""
    key = id(mesh)
    if key not in _NOC:
        grid = mesh.compute_with_storage_grid_size()
        at = {(x, y): mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y)) for x in range(int(grid.x)) for y in range(int(grid.y))}
        _NOC[key] = (mesh, {c: (int(n.x), int(n.y)) for c, n in at.items()})  # keep the mesh alive with its map (no id reuse while cached)
    return _NOC[key][1]


def cores_for(mesh, n):
    grid = mesh.compute_with_storage_grid_size()
    assert n <= grid.x * grid.y
    return [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(n)]


def rect_cores(mesh, n, at=(0, 0)):
    """n cores on a logical rectangle w x h (the widest w <= grid.x dividing n with h <= grid.y), row-major, and
    the multicast rectangle (x0, y0, x1, y1 in the NoCs' numbers). Every grid Tensix inside that NoC rectangle must be one of
    the n cores (non-Tensix columns inside it are masked by firmware on BH)."""
    grid = mesh.compute_with_storage_grid_size()
    gx, gy = int(grid.x), int(grid.y)
    w = next((w for w in range(min(gx, n), 0, -1) if n % w == 0 and n // w <= gy), None)
    assert w is not None, f"resid: no rectangle of {n} cores in the {gx} x {gy} grid"
    h = n // w
    x0 = at[0] if at[0] >= 0 else gx - w
    y0 = at[1] if at[1] >= 0 else gy - h
    assert 0 <= x0 and x0 + w <= gx and 0 <= y0 and y0 + h <= gy, f"resid: {w} x {h} at {at} leaves the {gx} x {gy} grid"
    cs = [ttnn.CoreCoord(x0 + x, y0 + y) for y in range(h) for x in range(w)]
    noc = noc_coords(mesh)
    xs = [noc[(c.x, c.y)][0] for c in cs]
    ys = [noc[(c.x, c.y)][1] for c in cs]
    rect = (min(xs), min(ys), max(xs), max(ys))
    inside = {(x, y) for x in range(gx) for y in range(gy)
              if rect[0] <= noc[(x, y)][0] <= rect[2] and rect[1] <= noc[(x, y)][1] <= rect[3]}
    assert inside == {(c.x, c.y) for c in cs}, f"resid: the NoC rectangle {rect} holds other cores"
    return cs, rect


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


def run(S, *, y=None, ret=None, wr=None, reads=(), cores: int | None = None, shards=None, add=None, keep=False, extra=None, joined=None):
    """Returns (S' or None, [outputs of the reads]).
    shards (N29, decode rows only): per read None or an L1 width-sharded memory config (the DRAM-sharded matmul's
    activation layout, tt/dsmm Plan.activation_memory_config): that read's tiles are also written there; the outputs
    are then (dram, shard) pairs for those reads. reads: [(f[3] host floats, norm_w replicated fp32 [1,1,32,D])].
    y: [1|tp, 1, rows, D] in tiles, or parts in ar_rows.pages, or ZParts of one of these. A one-stream S (reads only) may be gathered partials [tp, 1, rows, D] (summed in
    card order first; N18). More than MAX_ROWS rows (prefill): the rows form (run_rows).
    add (N49, the one-stream fold of the MTP layer's ARs): S is the gathered parts ([tp, 1, rows, D] TILE, or ar_rows.pages)
    or a ZParts; v = sum_c (S_c [+ zs * z]) + add (add fp32 TILE [1, 1, rows, D]; ops.all_reduce's card-order sum, then
    ttnn.add) and the reads mix v; keep: v is also returned as S' fp32 [1, 1, rows, D] (else None).
    extra (reads only, S the gathered parts with a page for each row): a tensor of S's form; its part 0 is added to S's before
    the parts are summed: (S_0 + extra_0) + S_1. Its other parts have to be 0, they aren't read.
    joined (linears/joined.py): linears of one of the reads, in the same program. This read needs a shard, which is x."""
    from models.demos.blackhole.nc95.tt.fused.ar_rows import pages
    from models.demos.blackhole.nc95.tt.fused.resid import rust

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
    # A fold's S can come in ar_rows.pages, whose shape says neither the rows nor the hidden's size: they are add's.
    rows = int(tuple(S.shape if add is None else add.shape)[-2])
    if isinstance(y, ZParts):
        if rows > MAX_ROWS:
            y = y.resolve()
        else:
            y, z, zs = y.g, y.z, y.zs
    if rows > MAX_ROWS:
        assert (not shards or not any(shards)) and joined is None, "rows form: no shards"
        assert sh[0] == 1 and extra is None, "rows form: no S parts"
        return run_rows(S, y=y, ret=ret, wr=wr, reads=reads, cores=cores)
    NS = sh[1]
    SP = sh[0]
    s_rm = S.layout == ttnn.ROW_MAJOR_LAYOUT  # N39: gathered row-major parts: a fold's in ar_rows.pages, else (experts_idx's) a page for each row
    if s_rm:
        assert NS == 1 and SP > 1 and S.dtype == FP32 and y is None, (sh, S.dtype)  # (a fold's add is not y)
        if add is not None:
            D = int(tuple(add.shape)[-1])
            assert tuple(S.shape) == pages(SP, rows, D), (tuple(S.shape), rows, D)
            sh = (SP, 1, 32, D)
        else:
            sh = (SP, 1, 32, sh[3])
    assert NS in (1, 3) and sh[2] == 32 and rows <= MAX_ROWS, sh
    assert SP == 1 or NS == 1 and y is None, "S parts: a one-stream read"
    assert NS == 3 or y is None, "one stream: reads only"
    fold = add is not None
    assert not fold or (NS == 1 and S.dtype == FP32 and tuple(add.shape)[1:] == (1, rows, sh[3])), (sh, tuple(add.shape))
    if extra is not None:
        assert s_rm and not fold and SP == 2 and extra.layout == S.layout and extra.dtype == FP32 and tuple(extra.shape) == tuple(S.shape), (tuple(extra.shape), tuple(S.shape))
    assert not fold or s_rm or int(tuple(S.shape)[-2]) == rows, (tuple(S.shape), rows)
    D = sh[3]
    DT = D // 32
    N = cores or max(n for n in range(1, min(CORES, DT) + 1) if DT % n == 0)  # D = 768: 24
    assert DT % N == 0, (DT, N)
    write = y is not None
    nr = len(reads)
    assert write or nr > 0 and nr <= 2
    y_dtype = y.dtype if write else FP32  # a fold's add: fp32
    YP = int(tuple(y.shape)[0]) if write else 1  # gathered TP partials (ops.all_gather_parts): summed in order
    assert not write or tuple(y.shape) == ((YP, 1, rows, D) if y.layout != ttnn.ROW_MAJOR_LAYOUT else pages(YP, rows, D)), (tuple(y.shape), rows, D)
    refuse("resid.run", rust.unsupported_step(rows=rows, n=N, reads=nr, parts=SP, y_parts=YP, fp32=y_dtype == FP32))
    if z is not None:
        assert tuple(z.padded_shape) == (1, 1, 32, D) and z.dtype == FP32, (tuple(z.padded_shape), z.dtype)
    if write:
        Sn = fp.allocate(list(tuple(S.shape)), FP32, ttnn.TILE_LAYOUT, mesh)
    else:
        Sn = fp.allocate([1, 1, rows, D], FP32, ttnn.TILE_LAYOUT, mesh) if keep else None
    outs = [fp.allocate([1, 1, rows, D], BF16, ttnn.TILE_LAYOUT, mesh) for _ in range(nr)]
    shards = list(shards or []) + [None] * (nr - len(shards or []))
    sh_t, tpc, sh_cores = [None, None], 1, []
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
    if joined is not None:
        joined.take(sh_t)
    rust.step(S, y, add, z, Sn, reads, outs, sh_t, rows=rows, D=D, ret=ret, wr=wr, by=zs if z is not None else 0.0, n=N, extra=extra, joined=joined)
    for t in ([Sn] if Sn is not None else []) + outs + [t for t in sh_t if t is not None] + ([] if joined is None else joined.outs):
        t.update_tensor_topology(S.tensor_topology())
    return Sn, [o if sh_t[r] is None else (o, sh_t[r]) for r, o in enumerate(outs)]


def _range_cores(rg):
    """the cores of a CoreRange, row-major (the ROW_MAJOR shard orientation's order)"""
    a, b = rg.start, rg.end
    return [ttnn.CoreCoord(x, y) for y in range(a.y, b.y + 1) for x in range(a.x, b.x + 1)]


def norm(x, nw_rep, cores: int | None = None, shard=None, extra=None):
    """bf16(rms(bf16(x)) * w) of an fp32 [1, 1, rows, D] (Ops.rms after an Ops.bf16 round trip, then Ops.bf16): the
    one-stream read. nw_rep: `replicate_rows` of the weight. x may be the gathered TP partials [tp, 1, rows, D] (rows <=
    MAX_ROWS): x = x_0 + x_1 + ... first, ops.all_reduce's sum (N18). extra: as for `run`, the CPU's part of the experts."""
    return run(x, reads=[((1.0,), nw_rep)], cores=cores, shards=[shard], extra=extra)[1][0]


# ------------------------------------------------------------------------------------------------ prefill rows (N9)
# One core per row tile (all D columns): no cross-core statistic. Norm weights are bf16 (exact: the checkpoint's norm
# weights are bf16 values), rows replicated.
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


def run_rows(S, *, y=None, ret=None, wr=None, reads=(), cores: int | None = None):
    """The rows form of `run` (any row count; one core per row tile). Same arguments and results."""
    from models.demos.blackhole.nc95.tt import fused as F
    from models.demos.blackhole.nc95.tt.fused.resid import rust

    mesh = S.device()
    sh = tuple(S.padded_shape)
    NS, Tp, D = sh[1], sh[2], sh[3]
    assert NS in (1, 3) and Tp % 32 == 0 and D % 32 == 0
    assert NS == 3 or y is None, "one stream: reads only"
    RT, DT = Tp // 32, D // 32
    write = y is not None
    nr = len(reads)
    assert (write or nr > 0) and nr <= 2
    y_dtype = y.dtype if write else FP32
    y_rm = write and y.layout == ttnn.ROW_MAJOR_LAYOUT  # N39: gathered row-major parts (tt/fused/ar_rows)
    YP = int(tuple(y.shape)[0]) if write else 1
    if write:
        assert tuple(y.padded_shape)[1:] == (1, Tp, D), (tuple(y.padded_shape), Tp, D)
    refuse("resid.run_rows", rust.unsupported_rows(rows=int(tuple(S.shape)[2]), padded=Tp, tiles=DT, parts=YP if write else 0, fp32=y_dtype == FP32,
                                                   tile_layout=not y_rm))
    work = F.grid_cores(mesh, min(RT, cores or RT))
    nws = [_nw_bf16(r[1]) for r in reads]
    Sn = F.allocate(list(tuple(S.shape)), FP32, ttnn.TILE_LAYOUT, mesh) if write else None
    outs = [F.allocate(list(tuple(S.shape)[:1]) + [1] + list(tuple(S.shape)[2:]), BF16, ttnn.TILE_LAYOUT, mesh)
            for _ in range(nr)]
    rust.run_rows(S, y, Sn, [(f, w) for (f, _), w in zip(reads, nws)], outs, ret=ret, wr=wr, work=work, mesh=mesh)
    for t in ([Sn] if write else []) + outs:
        t.update_tensor_topology(S.tensor_topology())
    return Sn, outs
