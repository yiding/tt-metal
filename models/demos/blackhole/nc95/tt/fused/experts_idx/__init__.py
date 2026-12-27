# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 indexed experts (N6c): MoELayer.experts_slots as one program that reads only this card's routed experts.

    h_s = bf16(lat[t(s)] @ w1[e_s]); h_s = bf16(relu(16 tanh(h_s / 16))^2)        (bitwise the composed chain's h)
    acc[t] = sum_j ws[s] * (h_s @ w2[e_s]),  s = t*k + j, valid slots only (ws != 0)

The composed indexed sparse_matmul runs every slot, off-card slots as local expert 0 with weight 0 (10 experts' weights
per call); here a slot with weight 0 reads nothing, and (N20) the slots of one expert share one weight read. Cores: A = HT / nA cores own nA hidden columns each (w1, relu^2), and
send each relu^2'd compact column (row s = slot s) to the LT cores of its k quarter; B = LT * Q cores own (output column
m, k quarter q) (w2 over KQ = HT / Q k tiles); the q > 0 cores send their weighted partial to the q = 0 core of m,
which sums the quarters in order and writes the output. The A cores are B cores 0..NA-1.

lat bf16 [1, 1, T, L] (T <= MAX_ROWS), ids uint16 row-major [1, 1, 1, S], ws fp32 [1, 1, S, 1] (moe_route), w1 bfp4
[1, E, L, H], w2 bfp4 [1, E, H, L] (interleaved tiles). Returns fp32 [1, 1, T, L] (this card's experts; the tile's
padding rows T..31 are written as zeros).
"""

from __future__ import annotations

import os
import struct

import ttnn

from models.demos.blackhole.nc95.tt.fused import resid
from models.demos.blackhole.nc95.tt.fused.experts_idx import rust as XR
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = "models/demos/blackhole/nc95/tt/fused/experts_idx/kernels"
READER, COMPUTE, WRITER = (f"{KDIR}/{n}.cpp" for n in ("reader", "compute", "writer"))
BF16, FP32, BF4, U32 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat4_b, ttnn.uint32
Q = int(os.environ.get("NC95_XIDX_Q", "4"))  # k quarters of the second product (B cores = LT * Q)
NA_COLS = int(os.environ.get("NC95_XIDX_NA", "2"))  # hidden columns per A core
# N54 S3b: 12 rows = 4 spec lanes x R 3 verify rows in one program (was 8; the kernels take T <= 16 and S <= 128
# slots, ids <= 512 B; every CB size and compile arg derives from T, so T <= 8 programs are unchanged)
MAX_ROWS = 12
# Which physical core plays which part: part i of the 96 (A core i, output column i % 24 of k quarter i / 24) on worker
# CORE_ORDER[i], row by row, 11 a row. The same 96 cores as without it. Row by row, part i's weight reads of all cores meet on
# a few NoC 0 links; this order loads the busiest link least (w1 3.52 against 3.84 us per expert, w2 2.56 against 4.05), and the
# h exchange's (NoC 1) not more than before. Searched with tools/xfwd_links.py (q38fn/nc95-prof) for the p150's DRAM places and Tensix
# columns 7 and 10 fused off, which both cards have; now tools/xidx_order_search.py --parts cpp. The Rust kernel's parts are others and
# have a table of their own (rust.py). Any order gives the same bits. Default 1 since 12-26, together with W2_SLOTS 2 and
# RECTS: 1.46 / 0.18 ms per step shorter at 4 streams / 1 stream, the same tokens, hits and misses. With W2_SLOTS 6 the order alone is
# 1.17 shorter at 4 streams and 0.14 longer at 1: change the two together. The way back to the form before, all three by the environment:
# NC95_XIDX_ORDER=0 NC95_XIDX_W2_SLOTS=6 NC95_XIDX_RECTS=0.
ORDER = int(os.environ.get("NC95_XIDX_ORDER", "1"))
CORE_ORDER = (1, 65, 93, 30, 48, 51, 22, 39, 3, 9, 15, 76, 80, 53, 44, 61, 33, 42, 27, 18, 69, 43, 2, 87,
              25, 4, 20, 50, 11, 78, 32, 95, 12, 89, 52, 73, 23, 88, 85, 19, 0, 90, 28, 83, 13, 57, 10, 21,
              77, 81, 17, 8, 55, 24, 84, 6, 26, 67, 29, 72, 34, 14, 86, 74, 79, 40, 91, 31, 82, 75, 68, 92,
              70, 16, 46, 62, 36, 64, 37, 54, 35, 94, 5, 71, 45, 49, 56, 47, 66, 60, 58, 63, 59, 7, 38, 41)
# N11 item 2: math fidelity of both expert matmuls. HiFi3 is bitwise HiFi4 here (bf4 weights fit the high srcA bits;
# the third phase covers the bf16 activations' low bits) and ~1% faster; HiFi2 / LoFi are not exact (err 1% vs 0.13%)
# and only ~1.3% faster: the kernel is not math-bound (N11 card probe).
FIDELITY = os.environ.get("NC95_XIDX_FIDELITY", "HiFi3")
W1_SLOTS = int(os.environ.get("NC95_XIDX_W1_SLOTS", "4"))  # cb_w1 depth in slots (w1 column reads ahead of compute)
# cb_w2 depth in slots (w2 reads run ahead of h). 2 since 12-26 (6 before; NC95_XIDX_W2_SLOTS=6 is the way back, with NC95_XIDX_ORDER=0): the
# 32 cores without hidden columns start with w2 while the others read w1, all of them from banks 2, 3, 6 and 7. 73.7 KB of L1 less.
W2_SLOTS = int(os.environ.get("NC95_XIDX_W2_SLOTS", "2"))
# N20: verify-row expert dedup: the valid slots of one call that route to the same expert share one w1 / w2 read (and
# one h / o tile matmul; each slot keeps its own row, so bitwise the per-slot program). 0: one read per slot.
DEDUP = int(os.environ.get("NC95_XIDX_DEDUP", "1"))
# XI1 measurement only: profiling zones in the three kernels (kernels/xidx_zone.h); off = the build unchanged
ZONES = os.environ.get("NC95_XIDX_ZONES", "0") == "1"
# XI1 step 4a (default 1 since q2 12-25: cached calls -5..-79 us, resident -9..-107 us at 1-4 streams, outputs
# identical; 0 = the old order, for A/B only): A cores i with bit 2 set read their two w1 columns in the order
# (1, 0). A w1 unit's bank is its column % 8 (xlayout), so in the old order all 64 A cores read 4 of the 8 banks at a
# time (columns 2i, then 2i + 1); this order puts 8 A cores on every bank (tools/xi1_bank_sweep). Reader and writer
# only; bitwise by construction (every column's tiles and its h destination are the same, only the time order moves).
SWEEP = int(os.environ.get("NC95_XIDX_SWEEP", "1"))
# XI1 (default 1 since q3 stage 1 12-25: -5.8 / -17.0 / -13.6 / -11.4 us per call at 1-4 streams, outputs identical;
# 0 = the old order, for A/B only): the A cores issue the latent-row reads right behind the route reads (own NoC
# transaction id) instead of after the slot grouping with their own barrier; the first w1 unit's barrier covers them.
# Reader only; the same bytes (kernels: reader.cpp).
LAT_EARLY = int(os.environ.get("NC95_XIDX_LAT_EARLY", "1"))
# The semaphores' cores as few rectangles (fp.cells_to_ranges) instead of one range per core. The dispatcher writes a
# semaphore's first value to each range by itself (it merges those of kernels and circular buffers): 96 ranges make the
# launch 35 us longer when no program before it hides that, i.e. at a trace segment's start or after a wait for the host
# (tools/sem_probe.py on q38fn/nc95-prof; q38fn's dg9). Same cores, same kernels: bitwise by construction. Default 1 since 12-26
# (0.03-0.06 ms per step on top of the two above, within the noise); NC95_XIDX_RECTS=0 is the way back.
RECTS = int(os.environ.get("NC95_XIDX_RECTS", "1"))


def f32bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def ordered(cs) -> list:
    """the cores of parts 0..95 in CORE_ORDER; unchanged unless there are 96 of them, 11 a row"""
    if len(cs) != len(CORE_ORDER) or max(int(c.x) for c in cs) != 10:
        return cs
    return [cs[w] for w in CORE_ORDER]


def run(lat, ids, ws, w1, w2, k: int, clamp: float, q_split: int | None = None, na_cols: int | None = None,
        fidelity: str | None = None, dedup: int | None = None, rows_out: bool = False, gather: bool = False,
        sweep: int | None = None, lat_early: int | None = None, rust: bool | None = None):
    """rows_out (N39): the output as row-major fp32 [1, 1, T, L] live rows (an all-reduce input, tt/fused/ar_rows).
    gather (N49 / B1 stage 2, TP2, with rows_out): the TP2 all-gather rides in this program (tt/fused/line_gather):
    returns the gathered [2, 1, T, L] row-major, byte for byte ttnn.all_gather(dim 0)'s of the rows_out output.
    rust: the kernels in Rust (rust.py) instead of what NC95_XIDX_RUST says, for checks."""
    from models.demos.blackhole.nc95.tt.fused import xlayout as XL

    banked = isinstance(w1, XL.Banked)
    if banked:  # N16: banked expert layout, w1 one-column units, w2 (column, k quarter) units
        assert isinstance(w2, XL.Banked) and (w1.layout.BW, w1.layout.KS, w1.layout.order) == (1, 1, 0)
        assert (w2.layout.BW, w2.layout.order) == (1, 0) and w2.layout.KS == (q_split or Q), (w2.layout, q_split, Q)
    mesh = lat.device()
    T = int(tuple(lat.shape)[-2])
    L = int(tuple(lat.shape)[-1])
    H = int(tuple(w1.shape)[-1])
    assert T <= MAX_ROWS and tuple(w2.shape)[-2:] == (H, L), (T, tuple(w1.shape), tuple(w2.shape))
    LT, HT = L // 32, H // 32
    Qs = q_split or Q
    nA = na_cols or NA_COLS
    assert HT % Qs == 0 and HT % nA == 0 and (HT // Qs) % nA == 0
    KQ = HT // Qs
    NA, NB = HT // nA, LT * Qs
    N = max(NA, NB)
    S = T * k
    CT = (S + 31) // 32
    WST = (S + 31) // 32
    cs = by_row = resid.cores_for(mesh, N)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cs])
    if ORDER:
        cs = ordered(cs)
    noc = resid.noc_coords(mesh)
    assert not gather or rows_out, "gather: the rows form"
    if gather:
        from models.demos.blackhole.nc95.tt.fused import line_gather as LG

        assert T <= LG.MAX_ROWS, T
        GH = LG.link_bytes(L)
        assert GH % 128 == 0, GH  # an owner's column tile (128 bytes of a row) never straddles the links
        links = LG.transport_cores(mesh, exclude=cs)
        per_link = [sum(1 for m in range(LT) if (m * 128) // GH == lk) for lk in range(LG.LINKS)]
        staging = ttnn.allocate_tensor_on_device(ttnn.Shape([LG.LINKS * T, GH // 4]), FP32, ttnn.ROW_MAJOR_LAYOUT,
                                                 mesh, LG.staging_config(links, T, GH))
        out = fp.allocate([2, 1, T, L], FP32, ttnn.ROW_MAJOR_LAYOUT, mesh)
    else:
        out = fp.allocate([1, 1, T, L], FP32, ttnn.ROW_MAJOR_LAYOUT if rows_out else ttnn.TILE_LAYOUT, mesh)
    fid_name = fidelity or FIDELITY
    if XR.select(rust, banked=banked, rows=T, k=k, L=L, H=H, quarters=Qs, columns=nA, fidelity=fid_name,
                 dedup=DEDUP if dedup is None else dedup, sweep=SWEEP if sweep is None else sweep,
                 lat_early=LAT_EARLY if lat_early is None else lat_early, ahead=(W1_SLOTS, W2_SLOTS), zones=ZONES):
        cs = XR.ordered(by_row, cs)
        io = dict(latent=lat, w1=w1.t, w2=w2.t, ids=ids, weights=ws, staging=staging if gather else out, out=out)
        if not gather:
            fp.run_program([lat, w1.t, w2.t, ids, ws, out], XR.program(io, cs, XR.LINES if rows_out else XR.TILE, clamp))
        else:
            def build_rust(rank, connections):
                d = XR.program(io, cs, XR.GATHER, clamp, rank=rank, links=links, ready_sem=LG.READY_SEM)
                snd = LG.sender_kernels(mesh, rank, links, staging, out, T=T, H=GH, producers=per_link, connections=connections)
                return fp.program_descriptor([*d.kernels, *snd], list(d.cbs), list(d.semaphores))

            LG.launch(build_rust, [lat, w1.t, w2.t, ids, ws, staging, out],
                      ("experts_idx.gather.rust", T, L, k, N, tuple((c.x, c.y) for c in cs)))
            ttnn.deallocate(staging)
        out.update_tensor_topology(lat.tensor_topology())
        return out
    ids_bytes = (2 * S + 63) // 64 * 64
    lat_face = (T + 1) // 2 * 64
    r_cta = [T, k, LT, HT, KQ, Qs, CT, WST, ids_bytes, lat_face]
    w1t, w2t = (w1.t, w2.t) if banked else (w1, w2)
    for t in (lat, w1t, w2t, ids, ws):
        r_cta += fp.accessor_args(t)
    w_cta = [T, k, LT, KQ, Qs, CT] + fp.accessor_args(out)
    c_cta = [T, k, LT, KQ, Qs, CT, f32bits(clamp), f32bits(1.0 / clamp)]
    r_rt, w_rt, c_rt = [], [], []
    for i, c in enumerate(cs):
        is_a = int(i < NA)
        n0 = i * nA if is_a else 0
        is_b = i < NB
        q, m = (i // LT, i % LT) if is_b else (0, 0)
        assert is_b, "every core is a B core (NA <= NB)"
        r_rt.append((c, [lat.buffer_address(), w1.buffer_address(), w2.buffer_address(), ids.buffer_address(),
                         ws.buffer_address(), is_a, n0, nA if is_a else 0, m, q, 0, 1]))
        owner = cs[m]
        wa = [out.buffer_address(), is_a, n0, nA if is_a else 0, m, q, 0, 1, *noc[(owner.x, owner.y)]]
        qa = n0 // KQ
        for d in range(LT):
            dc = cs[qa * LT + d]
            wa += noc[(dc.x, dc.y)]
        w_rt.append((c, wa))
        c_rt.append((c, [is_a, nA if is_a else 0, q]))
    assert NA <= NB
    zd = [("XIDX_ZONES", "1")] if ZONES else []
    xd = zd + ([("XIDX_SWEEP", "1")] if (SWEEP if sweep is None else sweep) else [])  # reader + writer defines
    le = [("XIDX_LAT_EARLY", "1")] if (LAT_EARLY if lat_early is None else lat_early) else []  # reader only
    reader = fp.reader_kernel(READER, crs, r_cta, r_rt, named=[("banked", int(banked)),
                                                              ("dedup", int(DEDUP if dedup is None else dedup))],
                              **({"defines": xd + le} if xd or le else {}))
    fid = getattr(ttnn.MathFidelity, fid_name)
    compute = fp.compute_kernel(COMPUTE, crs, c_cta, c_rt, fp32_dest=True, unpack_to_dest_fp32=(8, 9, 11), fidelity=fid,
                                **({"defines": zd} if zd else {}))
    tb = fp.TILE_BYTES
    table = ((0, BF16, LT), (1, BF4, W1_SLOTS * LT), (2, BF16, 2), (3, BF16, 2 * CT), (4, BF16, 2 * CT), (5, BF16, KQ * CT),
             (6, BF4, W2_SLOTS * KQ), (7, FP32, 2), (8, FP32, k), (9, FP32, k), (10, FP32, 1), (11, FP32, max(Qs - 1, 1)),
             (12, FP32, 1), (13, U32, 1), (14, U32, 1), (15, FP32, WST), (16, BF16, 1))
    cbs = [fp.cb_descriptor(i, dt, tb[dt], n, crs) for i, dt, n in table]
    sem_crs = fp.cells_to_ranges(cs) if RECTS else crs
    sems = [fp.semaphore_descriptor(0, sem_crs), fp.semaphore_descriptor(1, sem_crs)]
    if not gather:
        wdefs = [("XIDX_OUT_RM", "1")] if rows_out else ()
        writer = fp.writer_kernel(WRITER, crs, w_cta, w_rt, defines=list(wdefs) + xd if xd else wdefs)
        fp.run_program([lat, w1t, w2t, ids, ws, out], fp.program_descriptor([reader, writer, compute], cbs, sems))
        out.update_tensor_topology(lat.tensor_topology())
        return out
    noc_of = [noc[(t.x, t.y)] for t in links]
    every = list(cs) + links
    every = fp.cells_to_ranges(every) if RECTS else ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in every])
    defs = [("XIDX_OUT_RM", "1"), ("XIDX_GATHER", "1"), ("XIDX_GATHER_READY_SEM", str(LG.READY_SEM))] + xd

    def build(rank, connections):
        # every core gets the gather args (only the owners, q == 0, use them); owner m's link: (m * 128) // GH
        rt = [(c, wa + [rank, staging.buffer_address(), GH, *noc_of[(wa[4] * 128) // GH]]) for c, wa in w_rt]
        writer = fp.writer_kernel(WRITER, crs, w_cta, rt, defines=defs)
        snd = LG.sender_kernels(mesh, rank, links, staging, out, T=T, H=GH, producers=per_link,
                                connections=connections)
        ready = ttnn.SemaphoreDescriptor(id=LG.READY_SEM, core_ranges=every, initial_value=0)
        return fp.program_descriptor([reader, writer, compute, *snd], cbs, sems + [ready])

    LG.launch(build, [lat, w1t, w2t, ids, ws, staging, out],
              ("experts_idx.gather", T, L, k, N, banked, Qs, nA, tuple((c.x, c.y) for c in cs)))
    ttnn.deallocate(staging)  # in queue order: the next program to take these L1 bytes runs after this one
    out.update_tensor_topology(lat.tensor_topology())
    return out
