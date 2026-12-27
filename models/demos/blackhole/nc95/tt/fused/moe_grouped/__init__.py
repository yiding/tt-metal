# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 moe_grouped (N7 #2): the prefill routed experts of a row group as a grouped GEMM over the expert-sorted rows.

    out = routed(lat, idx, rl, owner, w1, w2)      # fp32 TILE [1, 1, T, 768], this card's experts

1. dispatch: q38fn moe_grouped's device dispatch (kernels ``dispatch_{count,expert,map}.cpp`` copied verbatim from
   qwen38_flash_next/ttnn/fused/moe_grouped/kernels; generic over experts, top-k and local experts): the card's
   (token, slot) pairs sorted by local expert (token order inside an expert, each expert from a row tile on), the
   (token, slot) -> sorted row map, per GEMM core a job list (expert, first row tile, rows; longest jobs dealt first
   to the least loaded core) and the pass table (capacity passes; one pass in practice);
2. GEMM (``gemm_{reader,compute,writer}.cpp``): one core per job at a time, the expert's rows in sub-jobs of at most
   RMAX row tiles. Gate: x @ w1 (bf16 x bfp4_b, fp32 Dest, K ascending) -> bf16 (the composed path's matmul output)
   -> relu(c tanh(h / c))^2 in fp32 on the SFPU -> bf16 (round to nearest even); down: h @ w2 in one fp32 Dest
   accumulation (K ascending), times the row's routing weight (fp32, SFPU) -> fp32 sorted rows. Every expert's
   weights are read once per sub-job (plain TILE layout, the same tensors decode's sparse_matmul reads);
3. combine (``combine_*.cpp``): per token the top-k slots' weighted rows (zeros for the other card's slots) summed in
   slot order in fp32 on the SFPU -> ROW_MAJOR fp32 rows -> TILE.

The composed reference is ``MoELayer.experts_grouped`` (host bucket plan + embedding gathers + two sparse_matmuls +
relu^2 + hi/lo gathers + weighted sum). Here: no host sync on the top-k ids, no intermediate DRAM round trips for h,
and the fp32 rows are not split into bf16 halves (the composed gather keeps ~16 mantissa bits of each expert row).
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass

import ttnn

from models.demos.blackhole.nc95.tt import fused as F
from models.demos.blackhole.nc95.tt.fused.moe_grouped import rust

NAME = "moe_grouped"
TOP_K = 10
EXPERTS = 512
LATENT = 768
HIDDEN = 4096
LATENT_TILES = LATENT // 32
HIDDEN_TILES = HIDDEN // 32
BF4_TILE = 576
NB1 = int(os.environ.get("NC95_MG_NB1", "4"))
NB2 = int(os.environ.get("NC95_MG_NB2", "2"))
RMAX = int(os.environ.get("NC95_MG_RMAX", "2"))
# N9: GEMM jobs of at most RMAX row tiles (dispatch_map named arg job_tiles), so a hot expert's rows spread over the
# columns instead of running on one core; 0 = one job per expert (q38fn's deal)
SPLIT = os.environ.get("NC95_MG_SPLIT", "1") != "0"
# N9: per-core rotation of the GEMM's weight block order (core = column index), so cores in the same phase read
# different DRAM banks (every expert starts at bank 0; a w1 block touches 4 banks, a w2 block 2); bitwise either way
ROT = os.environ.get("NC95_MG_ROT", "1") != "0"
# N12 #2: weight reads on NoC1 too (gemm_cbs.h wnoc): 0 = the reader reads every weight tile (NoC0), 1 = the writer
# reads the w2 blocks (NoC1), 2 = every w1 / w2 block split by K between the reader and the writer (the writer's share
# NC95_MG_WSPLIT8 / 8 of the K rows); bitwise in every mode (same tiles, same CB layout)
WNOC = int(os.environ.get("NC95_MG_WNOC", "2"))
WSPLIT8 = int(os.environ.get("NC95_MG_WSPLIT8", "4"))
# N16: (nb1, nb2, wnoc) on the banked expert layout (tt/fused/xlayout): nb 1 blocks read whole bank runs; wnoc 0 because
# banked nb 1 wnoc 2 hangs now and then on the cards (call 7 of ctx8k, ~1 in 40 runs; under investigation).
# None = NB1 / NB2 / WNOC (tools that sweep them).
BANKED_CFG = tuple(int(v) for v in os.environ.get("NC95_MG_BANKED_CFG", "1,1,0").split(","))
PROBE = 0  # timing probe (tools/n9_moe_gemm_bench.py): 1 = no weight reads, 2 = no GEMM math, 3 = no relu^2
FIDELITY = {"hifi4": ttnn.MathFidelity.HiFi4, "hifi3": ttnn.MathFidelity.HiFi3, "hifi2": ttnn.MathFidelity.HiFi2}[
    os.environ.get("NC95_MG_FIDELITY", "hifi3")]
MAX_JOBS = 256
SCHED_WORDS = 784  # 2 + 3 * MAX_JOBS, rounded to a 64-byte page (q38fn's layout)
SCHED_PAGE_BYTES = SCHED_WORDS * 4
MAP_WORDS = 16
UNOWNED = 0xFFFFFFFF
DISPATCH_CORES = 110
CAPACITY_FACTOR = float(os.environ.get("NC95_MG_CAP", "6"))  # sorted-rows capacity ~ this x rows (tests: small -> passes)
U32 = ttnn.uint32


def _f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


# ---------------------------------------------------------------- dispatch geometry (q38fn moe_grouped.geometry)


@dataclass(frozen=True)
class Geometry:
    rows: int  # row group, whole row tiles
    tokens: int  # real tokens (<= rows)
    local_experts: int
    columns: int  # GEMM cores (one job list each)
    chunk: int
    cores: int
    cap_tiles: int
    max_passes: int

    @property
    def cap_rows(self) -> int:
        return self.cap_tiles * 32

    @property
    def list_page_bytes(self) -> int:
        return -(-self.chunk * TOP_K * 4 // 64) * 64


def geometry(tokens: int, *, local_experts: int, columns: int, cores: int = DISPATCH_CORES,
             rows: int | None = None) -> Geometry:
    """rows (N32): the row group's rows (a fixed row form; default tokens tile-padded). Only the first `tokens` rows
    are routed (a run-time argument of the dispatch): pad rows cost no expert GEMM and combine to 0."""
    rows = -(-tokens // 32) * 32 if rows is None else -(-rows // 32) * 32
    assert tokens <= rows
    chunk = 32 * -(-rows // (32 * cores))
    n = -(-rows // chunk)
    # about CAPACITY_FACTOR x rows (at least one chunk's top_k pairs), plus one pad row tile per expert
    cap_tiles = max(int(-(-CAPACITY_FACTOR * rows // 32)), TOP_K * chunk // 32) + local_experts
    m = (cap_tiles - local_experts) * 32 // (TOP_K * chunk)
    if m < 1:
        raise ValueError(f"capacity {cap_tiles} row tiles cannot hold one {chunk}-token chunk")
    return Geometry(rows, tokens, local_experts, columns, chunk, n, cap_tiles, -(-n // m))


def _hist_page_bytes(geo: Geometry) -> int:
    return geo.local_experts * 8 + 64


def _expert_page_bytes(geo: Geometry) -> int:
    return -(-(2 * geo.cores + 1) * 4 // 64) * 64


def _u32(shape, mesh):
    return F.allocate(shape, U32, ttnn.ROW_MAJOR_LAYOUT, mesh)


def _scratch_cb(bytes_: int, cores, index=0):
    return F.cb(index, U32, -(-bytes_ // 64) * 64, 1, cores)


def _dispatch_work(geo: Geometry, mesh):
    work = F.grid_cores(mesh, geo.cores)
    assert len(work) == geo.cores, "dispatch needs one core per chunk"
    return work, F.core_ranges(work, mesh)


@dataclass
class Dispatch:
    geo: Geometry
    row_map: object  # uint32 [1, 1, rows, MAP_WORDS]
    sorted_tokens: object  # uint32 [1, 1, max_passes * cap_tiles, 32]
    schedule: object  # uint32 [1, 1, max_passes * columns, SCHED_WORDS]
    passes: object  # uint32 [1, 1, max_passes, 16]


def dispatch(idx, owner, geo: Geometry) -> Dispatch:
    """``idx``: the router's top-k ids, TILE ``[1, 1, T, 10]`` uint16 / uint32 (read in place) or ROW_MAJOR uint16;
    ``owner`` uint16 ROW_MAJOR ``[1, 512]`` (nonzero: this card's experts, ascending = local 0..)."""
    mesh = idx.device()
    tiled = int(idx.layout == ttnn.TILE_LAYOUT)
    index_bytes = 4 if idx.dtype in (ttnn.uint32, ttnn.int32) else 2
    if not tiled and index_bytes != 2:
        raise ValueError(f"ROW_MAJOR routing indices must be uint16, got {idx.dtype}")
    # Rust's gemm takes jobs of up to 3 tile rows at once, and Rust's dispatch chooses the limit by the tile rows that there are (0). The C++ dispatch
    # has one limit for all, and the C++ gemm splits what is longer than RMAX itself.
    gemm_rs = "gemm" in rust.wanted()
    job_tiles, limit = (rust.JOB if gemm_rs else RMAX) if SPLIT else 0, 0 if gemm_rs else RMAX
    why = None
    if rust.wanted():
        why = rust.unsupported_dispatch(idx, geo, limit, SCHED_WORDS, TOP_K, len(F.grid_cores(mesh))) if SPLIT else "one job for each expert"
    if rust.select("dispatch", why):
        return Dispatch(geo, *rust.dispatch(idx, owner, geo, limit))
    work, cores = _dispatch_work(geo, mesh)
    timing = ("timing", 0)
    hist = _u32((1, 1, geo.cores, _hist_page_bytes(geo) // 4), mesh)
    lists = _u32((1, 1, geo.cores, geo.list_page_bytes // 4), mesh)
    # step 1: per chunk core, histogram + counting-sorted owned pairs
    route_bytes = geo.chunk * 32 * index_bytes if tiled else geo.chunk * 64
    scratch = EXPERTS * 4 + _hist_page_bytes(geo) + geo.local_experts * 4 + geo.list_page_bytes + route_bytes
    named = {"route_tiled": tiled, "index_bytes": index_bytes, "cb_scratch": 0, "top_k": TOP_K, "experts": EXPERTS,
             "local_experts": geo.local_experts, "chunk": geo.chunk, "list_page_bytes": geo.list_page_bytes,
             "timing": 0}
    args = []
    for w in work:
        t0 = w.index * geo.chunk
        n = max(0, min(geo.chunk, geo.tokens - t0))  # real tokens only (the TILE ids' pad rows are not routes)
        args.append((w.core, [idx.buffer_address(), owner.buffer_address(), hist.buffer_address(),
                              lists.buffer_address(), w.index, t0, n]))
    rd = F.reader(F.kernel_source(NAME, "dispatch_count.cpp"), cores,
                  F.accessor_args(idx) + F.accessor_args(owner) + F.accessor_args(hist) + F.accessor_args(lists),
                  args, named=named)
    F.run([idx, owner, hist, lists], F.program([rd], [_scratch_cb(scratch, cores)]))
    # step 2: per expert, cumulative pairs per chunk
    expert_pages = _u32((1, 1, geo.local_experts, _expert_page_bytes(geo) // 4), mesh)
    named = {"cb_scratch": 0, "local_experts": geo.local_experts, "cores": geo.cores}
    rd = F.reader(F.kernel_source(NAME, "dispatch_expert.cpp"), cores,
                  F.accessor_args(hist) + F.accessor_args(expert_pages),
                  [(w.core, [hist.buffer_address(), expert_pages.buffer_address(), w.index]) for w in work],
                  named=named)
    F.run([hist, expert_pages],
          F.program([rd], [_scratch_cb(2 * geo.cores * 64 + _expert_page_bytes(geo), cores)]))
    # step 3: row map, sorted tokens, schedules, pass table
    out = Dispatch(geo, _u32((1, 1, geo.rows, MAP_WORDS), mesh), _u32((1, 1, geo.max_passes * geo.cap_tiles, 32), mesh),
                   _u32((1, 1, geo.max_passes * geo.columns, SCHED_WORDS), mesh), _u32((1, 1, geo.max_passes, 16), mesh))
    pad = lambda b: -(-b // 64) * 64  # noqa: E731
    le = geo.local_experts
    met = -(-geo.rows // 32)
    scratch = sum(pad(b) for b in (
        3 * le * 64, geo.cores * 64, _hist_page_bytes(geo), geo.list_page_bytes, *(le * 4,) * 5, (met + 2) * 4,
        _expert_page_bytes(geo), geo.chunk * MAP_WORDS * 4, SCHED_PAGE_BYTES, 64, met * 128,
        geo.rows * 4 + geo.cores * 128 + 64))
    max_pieces = geo.cap_tiles + le if job_tiles else 1
    scratch += 4 * pad(max_pieces * 4) + pad((geo.columns + 1) * 4)
    named = {"cb_scratch": 0, "local_experts": le, "chunk": geo.chunk, "cores": geo.cores, "rows": geo.rows,
             "list_page_bytes": geo.list_page_bytes, "cap_tiles": geo.cap_tiles, "max_passes": geo.max_passes,
             "columns": geo.columns, "sched_words": SCHED_WORDS, "map_words": MAP_WORDS, "timing": 0,
             "job_tiles": job_tiles}
    io = (hist, expert_pages, lists, out.row_map, out.sorted_tokens, out.schedule, out.passes)
    rd = F.reader(F.kernel_source(NAME, "dispatch_map.cpp"), cores, [v for t in io for v in F.accessor_args(t)],
                  [(w.core, [t.buffer_address() for t in io] + [w.index]) for w in work], named=named)
    F.run(list(io), F.program([rd], [_scratch_cb(scratch, cores)]))
    for t in (hist, expert_pages, lists):
        ttnn.deallocate(t)
    return out


# ---------------------------------------------------------------- grouped GEMM


def gemm(lat_rm, d: Dispatch, rl, w1, w2, out_sorted, *, pass_index: int, clamp: float):
    """Pass ``pass_index``'s expert rows into ``out_sorted`` (ROW_MAJOR fp32 [cap_rows, 768], weighted)."""
    geo = d.geo
    why = rust.unsupported_gemm(lat_rm, rl, w1, w2, geo, SCHED_WORDS, clamp, FIDELITY == ttnn.MathFidelity.HiFi3) if rust.wanted() else None
    if rust.select("gemm", why):
        return rust.gemm(lat_rm, d, rl, w1, w2, out_sorted, pass_index)
    mesh = lat_rm.device()
    rot = (lambda i: i) if ROT else (lambda i: 0)  # noqa: E731
    work = F.grid_cores(mesh, geo.columns)
    crs = F.core_ranges(work, mesh)
    from models.demos.blackhole.nc95.tt.fused import xlayout as XL

    banked = isinstance(w1, XL.Banked)
    w2_ks = 1
    if banked:  # N16: the experts_idx banked units (w1 one column; w2 column x k part)
        assert isinstance(w2, XL.Banked) and (w1.layout.BW, w1.layout.KS, w1.layout.order) == (1, 1, 0)
        assert (w2.layout.BW, w2.layout.order) == (1, 0), w2.layout
        w2_ks = w2.layout.KS
        w1, w2 = w1.t, w2.t
    nb1, nb2, wnoc = BANKED_CFG if banked and BANKED_CFG else (NB1, NB2, WNOC)
    named = {"banked": int(banked), "w2_ks": w2_ks,
             "latent_tiles": LATENT_TILES, "hidden_tiles": HIDDEN_TILES, "nb1": nb1, "nb2": nb2, "rmax": RMAX,
             "probe": PROBE, "sched_page_bytes": SCHED_PAGE_BYTES, "rl_width_tiles": -(-geo.local_experts // 32),
             "w_tile_bytes": BF4_TILE, "wnoc": wnoc, "wsplit8": WSPLIT8, "inv_clamp_bits": _f32_bits(1.0 / clamp), "clamp_bits": _f32_bits(clamp)}
    ins = (lat_rm, d.schedule, d.sorted_tokens, rl, w1, w2)
    rd = F.reader(F.kernel_source(NAME, "gemm_reader.cpp"), crs, [v for t in ins for v in F.accessor_args(t)],
                  [(w.core, [t.buffer_address() for t in ins] + [pass_index * geo.columns + w.index,
                                                                  pass_index * geo.cap_tiles, rot(w.index)])
                   for w in work],
                  named=named)
    wr = F.writer(F.kernel_source(NAME, "gemm_writer.cpp"), crs,
                  F.accessor_args(out_sorted) + F.accessor_args(d.schedule) + F.accessor_args(w1) + F.accessor_args(w2),
                  [(w.core, [out_sorted.buffer_address(), d.schedule.buffer_address(),
                             pass_index * geo.columns + w.index, rot(w.index), w1.buffer_address(),
                             w2.buffer_address()]) for w in work], named=named)
    cp = F.compute(F.kernel_source(NAME, "gemm_compute.cpp"), crs, rt_args=[(w.core, [rot(w.index)]) for w in work],
                   named=named, fidelity=FIDELITY, fp32_dest=True, unpack_to_dest_fp32=(6,))
    bf, f32 = ttnn.bfloat16, ttnn.float32
    cbs = [
        F.cb(0, bf, 2048, LATENT_TILES, crs),  # cb_xrm
        F.cb(1, bf, 2048, RMAX * LATENT_TILES, crs),  # cb_x
        F.cb(2, ttnn.bfloat4_b, BF4_TILE, 2 * LATENT_TILES * nb1, crs),  # cb_w1
        F.cb(3, ttnn.bfloat4_b, BF4_TILE, 2 * HIDDEN_TILES * nb2, crs),  # cb_w2
        F.cb(4, bf, 2048, 2 * nb1, crs),  # cb_hpre
        F.cb(5, bf, 2048, RMAX * HIDDEN_TILES, crs),  # cb_h
        F.cb(6, f32, 4096, RMAX, crs),  # cb_wt
        F.cb(7, f32, 4096, 2 * nb2, crs),  # cb_out
        F.cb(8, U32, SCHED_PAGE_BYTES, 1, crs),  # cb_ctl
        F.cb(9, U32, RMAX * 128 + 32 * 64, 1, crs),  # cb_rscr
        F.cb(10, U32, SCHED_PAGE_BYTES, 1, crs),  # cb_wctl
    ]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=crs, initial_value=0) for i in (0, 1)] if wnoc == 2 else []
    F.run(list(ins) + [out_sorted], F.program([rd, cp, wr], cbs, sems))


# ---------------------------------------------------------------- combine


def combine(out_sorted, d: Dispatch, out, *, pass_index: int):
    """The rows of round `pass_index` of ``out`` (ROW_MAJOR fp32 [rows, 768]) from ``out_sorted``"""
    if rust.select("combine", rust.unsupported_combine((out_sorted, out), TOP_K, LATENT) if rust.wanted() else None):
        return rust.combine(out_sorted, d.row_map, d.passes, out, pass_index)
    mesh = out_sorted.device()
    geo = d.geo
    n = min(len(F.grid_cores(mesh)), geo.rows // 32)
    work = F.grid_cores(mesh, n)
    crs = F.core_ranges(work, mesh)
    row_bytes = LATENT * 4
    assert 4 * row_bytes == 3 * 4096
    named = {"top_k": TOP_K, "map_words": MAP_WORDS, "row_bytes": row_bytes}
    ins = (out_sorted, d.row_map, d.passes)
    rd = F.reader(F.kernel_source(NAME, "combine_reader.cpp"), crs, [v for t in ins for v in F.accessor_args(t)],
                  [(w.core, [t.buffer_address() for t in ins] + [pass_index, w.index, n]) for w in work], named=named)
    wr = F.writer(F.kernel_source(NAME, "combine_writer.cpp"), crs, F.accessor_args(out) + F.accessor_args(d.passes),
                  [(w.core, [out.buffer_address(), d.passes.buffer_address(), pass_index, w.index, n]) for w in work],
                  named=named)
    cp = F.compute(F.kernel_source(NAME, "combine_compute.cpp"), crs, named=named, fp32_dest=True,
                   unpack_to_dest_fp32=(0,))
    f32 = ttnn.float32
    cbs = [
        F.cb(0, f32, 4096, 2 * 3 * TOP_K, crs),  # cb_slots
        F.cb(1, f32, 4096, 6, crs),  # cb_cout
        F.cb(2, U32, 64, 1, crs),  # cb_cctl
        F.cb(3, U32, 64 + 32 * MAP_WORDS * 4 + row_bytes, 1, crs),  # cb_cscr
        F.cb(4, U32, 64, 1, crs),  # cb_wscr
    ]
    F.run(list(ins) + [out], F.program([rd, cp, wr], cbs))


# ---------------------------------------------------------------- the routed partial


def routed(lat, idx, rl, owner, w1, w2, *, clamp: float, columns: int | None = None, keep=None,
           real: int | None = None):
    """This card's routed expert sum. ``lat`` bf16 TILE ``[1, 1, T, 768]``; ``idx`` the router's top-k ids TILE
    ``[1, 1, T, 10]``; ``rl`` this card's routing weights fp32 TILE ``[1, 1, T, E_local]`` (zeros off the top-k);
    ``owner`` uint16 ROW_MAJOR ``[1, 512]``; ``w1`` / ``w2`` bfp4_b TILE ``[1, E_local, 768, 4096]`` /
    ``[1, E_local, 4096, 768]``. Returns fp32 TILE ``[1, 1, T, 768]``. ``keep`` (debug): a dict that receives the
    dispatch and the sorted rows instead of their deallocation. ``real`` (N32): only rows < real are routed (a fixed row
    form's real rows; the rest return 0)."""
    mesh = lat.device()
    T = int(tuple(lat.shape)[-2])
    E = int(tuple(w1.shape)[1])
    assert tuple(w1.shape)[-2:] == (LATENT, HIDDEN) and tuple(w2.shape)[-2:] == (HIDDEN, LATENT)
    assert int(tuple(rl.shape)[-1]) == E and E % 16 == 0  # the dispatch scratch keeps 64-byte alignment
    g = mesh.compute_with_storage_grid_size()
    geo = geometry(T if real is None else real, local_experts=E, columns=columns or g.x * g.y, rows=T)
    lat_rm = ttnn.to_layout(lat, ttnn.ROW_MAJOR_LAYOUT)
    d = dispatch(idx, owner, geo)
    out_sorted = F.allocate((1, 1, geo.cap_rows, LATENT), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh)
    out = F.allocate((1, 1, geo.rows, LATENT), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh)
    for k in range(geo.max_passes):
        gemm(lat_rm, d, rl, w1, w2, out_sorted, pass_index=k, clamp=clamp)
        combine(out_sorted, d, out, pass_index=k)
    ttnn.deallocate(lat_rm)
    if keep is not None:
        keep.update(dispatch=d, sorted=out_sorted)
    else:
        for t in (out_sorted, d.row_map, d.sorted_tokens, d.schedule, d.passes):
            ttnn.deallocate(t)
    o = ttnn.to_layout(out, ttnn.TILE_LAYOUT)
    ttnn.deallocate(out)
    if geo.rows != T:
        o = ttnn.slice(o, [0, 0, 0, 0], [1, 1, T, LATENT])
    return o
