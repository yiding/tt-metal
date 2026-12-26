# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 fused MoE router tail (N6a): one single-core program after the router matmul.

    scores = sigmoid(logits); keys = scores + bias; top-k of keys (sorted); mask = keys >= the k-th key
    w = scores * mask; w = w * (1 / sum_row(w)) * scale                       (MoELayer.route, dense [1, 1, T, E_all])
    ids[s], ws[s] for slot s = t*k + j: this card's local expert id (else 0) and its weight (else 0)
                                                                            (experts_indexed's slot glue)

logits fp32 [1, 1, T, E_all] (T <= 16), bias fp32 [1, 1, 32, E_all] rows replicated (`replicate_rows`), card offset
uint32 row-major [1, 1, 1, 8] per device (`card_offsets`). Returns (w, ids uint16 row-major [1, 1, 1, S], ws fp32
[1, 1, S, 1]).

N38 expert cache (`remap=Remap(...)`, the ROUTE_REMAP build of either form; the default build is unchanged): ids are
the slots of this card's table row (NOT_CACHED -> id 0, weight 0) and the writer (the merge core in the multi-core
form) also fills the host record (`record_words`, `unpack_record`): the global ids, the slots' fp32 weights and the lat
rows, for the cut's host read.

NC95_ROUTE_RUST=1 (default 0): the kernels in safe Rust for dense=False (rust.py).
"""

from __future__ import annotations

import os
import struct

import torch
import ttnn

from models.demos.blackhole.nc95.tt.fused.moe_route import rust
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = "models/demos/blackhole/nc95/tt/fused/moe_route/kernels"
READER, COMPUTE, WRITER = (f"{KDIR}/{n}.cpp" for n in ("reader", "compute", "writer"))
FP32, U32 = ttnn.float32, ttnn.uint32
MAX_ROWS = 16
# N18: the top-k scan split between the writer (expert tiles [0, EH)) and the reader ([EH, ET)), merged on the writer
# (bitwise the same top-k); SPLIT = the reader's share in tiles (0 = one scan on the writer, as before)
SPLIT = int(os.environ.get("NC95_ROUTE_SPLIT", "8"))
# N40: the multi-core form (mc_*.cpp) on CORES cores (each sigmoid + keys + a local top-k of ET / CORES expert tiles,
# one merge core for the top-k merge, the 1 / sum and the slot glue; bitwise the single-core form's ids, slot weights
# and dense weights). 1 = the single-core form above.
CORES = int(os.environ.get("NC95_ROUTE_CORES", "16"))
# N38 timing tool only (the record's cost split): the multi-core ROUTE_REMAP writer skips the lat read and repack (the
# record's lat rows stay zero). Wrong misses for the cache; CachePath allows it with the probe only (no misses).
REMAP_NO_LAT = os.environ.get("NC95_ROUTE_REMAP_NO_LAT", "0") == "1"
# RT1 measurement only: profiler zones in the multi-core kernels (kernels/route_zone.h; off = the zone-free build)
ZONES = os.environ.get("NC95_ROUTE_ZONES", "0") == "1"
MC_READER, MC_COMPUTE, MC_WRITER = (f"{KDIR}/mc_{n}.cpp" for n in ("reader", "compute", "writer"))


def f32bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def replicate_rows(w_host: torch.Tensor, mesh):
    w = w_host.float().reshape(1, 1, 1, -1).expand(1, 1, 32, -1).contiguous()
    return ttnn.from_torch(w, dtype=FP32, layout=ttnn.TILE_LAYOUT, device=mesh,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), memory_config=ttnn.DRAM_MEMORY_CONFIG)


def card_offsets(mesh, tp: int, e_local: int):
    """uint32 row-major [1, 1, 1, 8] per device: word 0 = the device's first global expert id."""
    t = torch.zeros(tp, 1, 1, 8, dtype=torch.int32)
    t[:, 0, 0, 0] = torch.arange(tp, dtype=torch.int32) * e_local
    return ttnn.from_torch(t, dtype=U32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                           mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0) if tp > 1 else None,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)


def mc_cores(et: int, cores: int | None = None) -> int:
    """The core count of the multi-core form for ET expert tiles: the largest divisor of ET <= CORES (1 = the
    single-core form)."""
    c = max(1, min(CORES if cores is None else cores, et, 32))
    while et % c:
        c -= 1
    return c


NOT_CACHED = 0xFFFF


class Remap:
    """ROUTE_REMAP inputs: table uint16 row-major [1, rows, 512] per card (`expert_cache.card_rows` stacked per cached
    layer), its row for this layer, the persistent record (`record_words` uint32 row-major) and lat (bf16 TILE
    [1, 1, T, L], the down projection, computed before the route)."""

    __slots__ = ("table", "row", "record", "lat")

    def __init__(self, table, row: int, record, lat):
        self.table, self.row, self.record, self.lat = table, int(row), record, lat


def record_words(T: int, k: int, latent: int) -> int:
    """uint32 words of the host record for T rows (ids, weights, lat rows; padded to 32 bytes)."""
    return (2 * T * k + T * latent // 2 + 7) // 8 * 8


def unpack_record(words, T: int, k: int, latent: int):
    """record words (torch int32 / uint32 view, >= record_words) -> (global ids int64 [T, k], weights fp32 [T, k],
    lat bf16 [T, latent])."""
    w = words.reshape(-1).view(torch.int32)
    S = T * k
    ids = w[:S].to(torch.int64).reshape(T, k)
    ws = w[S : 2 * S].view(torch.float32).reshape(T, k)
    lat = w[2 * S : 2 * S + T * latent // 2].view(torch.bfloat16).reshape(T, latent)
    return ids, ws, lat


def _remap_parts(remap, T: int, k: int, crs):
    """The ROUTE_REMAP writer additions: (defines, extra compile-time args, extra runtime args, CBs, io)."""
    LT = int(tuple(remap.lat.shape)[-1]) // 32
    assert int(tuple(remap.lat.shape)[-2]) == T and remap.lat.dtype == ttnn.bfloat16, tuple(remap.lat.shape)
    assert int(tuple(remap.record.shape)[-1]) >= record_words(T, k, LT * 32), (tuple(remap.record.shape), T)
    cta = []
    for t in (remap.table, remap.record, remap.lat):
        cta += fp.accessor_args(t)
    rta = [remap.table.buffer_address(), remap.row, remap.record.buffer_address(), remap.lat.buffer_address()]
    rec_bytes = (record_words(T, k, LT * 32) * 4 + 31) // 32 * 32
    cbs = [fp.cb_descriptor(i, U32, b, n, crs) for i, b, n in remap_cbs(LT, rec_bytes)]
    defs = [("ROUTE_REMAP", "1"), ("ROUTE_LT", str(LT))] + ([("ROUTE_REMAP_NO_LAT", "1")] if REMAP_NO_LAT else [])
    return defs, cta, rta, cbs, [remap.table, remap.lat, remap.record]


def remap_cbs(LT: int, rec_bytes: int):
    """(index, page bytes, pages) of the ROUTE_REMAP CBs (kernels/cbs.h cb_tab, cb_lat, cb_rec)."""
    return [(22, 1024, 1), (23, 1024, LT), (24, rec_bytes, 1)]


def run(logits, bias_rep, card_off, *, k: int, e_local: int, scale: float, dense: bool = True, cores: int | None = None,
        remap: Remap | None = None):
    """dense=False: the dense weights are not computed (the returned w is None); ids and ws are unchanged. Only the
    multi-core form skips them."""
    EA = int(tuple(logits.shape)[-1])
    if rust.select(k=k, experts=EA, rows=int(tuple(logits.shape)[-2]), dense=dense, no_lat=remap is not None and REMAP_NO_LAT,
                   zones=ZONES, cores=cores):
        return rust.run(logits, bias_rep, card_off, e_local=e_local, scale=scale, remap=remap)
    C = mc_cores(EA // 32, cores)
    if C > 1:
        return run_mc(logits, bias_rep, card_off, k=k, e_local=e_local, scale=scale, dense=dense, C=C, remap=remap)
    return run_single(logits, bias_rep, card_off, k=k, e_local=e_local, scale=scale, remap=remap)


def run_mc(logits, bias_rep, card_off, *, k: int, e_local: int, scale: float, dense: bool, C: int,
           remap: Remap | None = None):
    from models.demos.blackhole.nc95.tt.fused import resid

    mesh = logits.device()
    T = int(tuple(logits.shape)[-2])
    EA = int(tuple(logits.shape)[-1])
    assert T <= MAX_ROWS and EA % 32 == 0 and 2 * T * k * 4 <= LIST_PAGE, (T, EA, k)
    ET = EA // 32
    G = ET // C
    assert G * C == ET and G * 32 >= k, (ET, C)
    S = T * k
    WST = (S + 31) // 32
    w = fp.allocate([1, 1, T, EA], FP32, ttnn.TILE_LAYOUT, mesh) if dense else None
    ids = fp.allocate([1, 1, 1, S], ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, mesh)
    ws = fp.allocate([1, 1, S, 1], FP32, ttnn.TILE_LAYOUT, mesh)
    cs = resid.cores_for(mesh, C)
    noc = resid.noc_coords(mesh)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cs])
    defs = [("ROUTE_DENSE", "1")] if dense else []
    wt = w if dense else ws  # the writer's w accessor (not read without ROUTE_DENSE)
    zd = [("ROUTE_ZONES", "1")] if ZONES else []
    reader = fp.reader_kernel(MC_READER, crs, [G, T] + fp.accessor_args(logits) + fp.accessor_args(bias_rep),
                              [(c, [logits.buffer_address(), bias_rep.buffer_address(), i * G, int(i == 0)])
                               for i, c in enumerate(cs)], **({"defines": zd} if zd else {}))
    ids_bytes = (2 * S + 31) // 32 * 32
    w_cta = [T, G, C, e_local, k, ids_bytes, WST, ET]
    for t in (wt, ids, ws, card_off):
        w_cta += fp.accessor_args(t)
    coords = [v for c in cs for v in noc[(c.x, c.y)]]
    wdefs, r_rta, r_cbs, r_io = defs, [], [], []
    if remap is not None:  # the merge core's extra args follow the NoC coordinates (runtime args 5 + 4C ..)
        r_defs, r_cta, r_rta, r_cbs, r_io = _remap_parts(remap, T, k, crs)
        wdefs = defs + r_defs
        w_cta += r_cta
    writer = fp.writer_kernel(MC_WRITER, crs, w_cta,
                              [(c, [wt.buffer_address(), ids.buffer_address(), ws.buffer_address(),
                                    card_off.buffer_address(), i] + coords + r_rta) for i, c in enumerate(cs)],
                              defines=wdefs + zd)
    compute = fp.compute_kernel(MC_COMPUTE, crs, [T, G, ET], [(c, [f32bits(scale), int(i == 0)]) for i, c in enumerate(cs)],
                                defs + zd, fp32_dest=True, unpack_to_dest_fp32=MC_UNPACK_FP32)
    cbs = [fp.cb_descriptor(i, dt, b, n, crs) for i, dt, b, n in mc_cb_table(T, ET, G, C, WST, dense)] + r_cbs
    sems = [fp.semaphore_descriptor(i, crs) for i in (0, 1, 2)]
    io = [logits, bias_rep, card_off] + ([w] if dense else []) + [ids, ws] + r_io
    fp.run_program(io, fp.program_descriptor([reader, writer, compute], cbs, sems))
    for t in (w, ids, ws):
        if t is not None:
            t.update_tensor_topology(logits.tensor_topology())
    return w, ids, ws


LIST_PAGE = 2048  # kernels/cbs.h list_page_bytes
MC_UNPACK_FP32 = (0, 1, 2, 4, 9, 13, 14, 17, 20)


def mc_cb_table(T: int, ET: int, G: int, C: int, WST: int, dense: bool):
    """(index, dtype, page bytes, pages) of the multi-core form's CBs (kernels/cbs.h), the same on every core."""
    tb = fp.TILE_BYTES[FP32]
    t = [(i, FP32, tb, n) for i, n in ((0, G), (1, G), (2, G), (3, G), (4, 1), (6, 1), (7, 1), (8, 1), (9, 1),
                                        (11, WST), (13, G), (14, G), (17, ET), (20, 1), (21, 1))]
    t += [(10, U32, tb, 1), (12, U32, tb, 1), (18, U32, LIST_PAGE, C), (19, U32, 64, 1)]
    if dense:
        t.append((5, FP32, tb, ET))
    return sorted(t)


def run_single(logits, bias_rep, card_off, *, k: int, e_local: int, scale: float, remap: Remap | None = None):
    mesh = logits.device()
    T = int(tuple(logits.shape)[-2])
    EA = int(tuple(logits.shape)[-1])
    assert T <= MAX_ROWS and EA % 32 == 0, (T, EA)
    ET = EA // 32
    S = T * k
    WST = (S + 31) // 32
    w = fp.allocate([1, 1, T, EA], FP32, ttnn.TILE_LAYOUT, mesh)
    ids = fp.allocate([1, 1, 1, S], ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, mesh)
    ws = fp.allocate([1, 1, S, 1], FP32, ttnn.TILE_LAYOUT, mesh)
    sp = min(SPLIT, ET - 1) if SPLIT > 0 else 0
    defs = [("ROUTE_EH", str(ET - sp)), ("ROUTE_T", str(T)), ("ROUTE_K", str(k))] if sp else []
    core = ttnn.CoreCoord(0, 0)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    reader = fp.reader_kernel(READER, crs, [ET] + fp.accessor_args(logits) + fp.accessor_args(bias_rep),
                              [(core, [logits.buffer_address(), bias_rep.buffer_address()])], defines=defs)
    ids_bytes = (2 * S + 31) // 32 * 32
    w_cta = [T, ET, e_local, k, ids_bytes, WST]
    for t in (w, ids, ws, card_off):
        w_cta += fp.accessor_args(t)
    w_rta = [w.buffer_address(), ids.buffer_address(), ws.buffer_address(), card_off.buffer_address()]
    wdefs, r_cbs, r_io = defs, [], []
    if remap is not None:
        r_defs, r_cta, r_rta, r_cbs, r_io = _remap_parts(remap, T, k, crs)
        wdefs = defs + r_defs
        w_cta += r_cta
        w_rta += r_rta
    writer = fp.writer_kernel(WRITER, crs, w_cta, [(core, w_rta)], defines=wdefs)
    compute = fp.compute_kernel(COMPUTE, crs, [T, ET], [(core, [f32bits(scale)])], defs, fp32_dest=True,
                                unpack_to_dest_fp32=(0, 1, 2, 4, 9, 13, 14))
    tb = fp.TILE_BYTES[FP32]
    cbs = [fp.cb_descriptor(i, FP32, tb, n, crs) for i, n in
           ((0, ET), (1, ET), (2, ET), (3, ET), (4, 1), (5, ET), (6, 1), (7, 1), (8, 1), (9, 1), (11, WST), (13, ET), (14, ET))]
    cbs += [fp.cb_descriptor(10, U32, tb, 1, crs), fp.cb_descriptor(12, U32, tb, 1, crs)]
    if sp:
        cbs += [fp.cb_descriptor(15, FP32, tb, ET, crs), fp.cb_descriptor(16, U32, tb, 1, crs)]
    fp.run_program([logits, bias_rep, card_off, w, ids, ws] + r_io,
                   fp.program_descriptor([reader, writer, compute], cbs + r_cbs))
    for t in (w, ids, ws):
        t.update_tensor_topology(logits.tensor_topology())
    return w, ids, ws
