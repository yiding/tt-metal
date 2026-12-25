# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 DSA indexer selection for decode / verify rows (N5b): fused score, top-k, gather.

    scores, bound = score(qi, wts, ik_cache, pos_f, Sp)        # one program
    idx = ttnn.experimental.topk_large_indices(scores, k=2048, valid_length_tensor=bound, num_row_splits=topk_splits(R))
    kg, vg, mask = gather(idx, k_cache, v_cache)               # one program (K on one RISC, V on the other)

`score`: for every key below the live bound B = min(Sp, max(2048, ceil_Q(max row position + 1))), Q = BOUND_Q the fp32 indexer
score sum_h relu(q_h . k_s) * w_h (q k^T on the matrix engine with bf16 inputs into fp32 Dest at HiFi4, relu, weights
and the head sum on the SFPU in fp32), written bf16 (round to nearest even) row-major [1, 1, R, Sp]; keys past a
row's position are -inf. B is also written as the uint32 top-k search length. Work follows B, not the bucket Sp.

`gather`: the selected K / V rows into dense [1, R, 2048, 256] bf16 tiles and the additive mask [1, R, 1, 2048] fp32
(-inf where the top-k returned its sentinel: rows with fewer than 2048 causal keys).

Selection rule: the 2048 largest bf16-rounded scores of the row's causal keys (topk_large_indices); among keys whose
bf16 scores tie at the 2048th value, the kept subset is the op's fixed merge order (deterministic per program; not
the lowest index).
"""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.nc95.tt import fused as F

NAME = "dsa_select"
TOPK = 2048
KB = 4  # key tiles per compute batch
MIN_TILES = 4  # key tiles per active core at least
# Rounding quantum of the top-k search length B (N6b): 2048 = whole top-k chunks, so decode and verify rows see the same
# B (and the same tie order) except across a 2048 boundary; 32 = the N5b rule (B = ceil32).
BOUND_Q = int(os.environ.get("NC95_DSA_BOUND_Q", "32"))
# Fixed top-k search width (N6b, default on): the score tensor is ceil2048(Sp) wide and the top-k searches all of it
# (columns past the live bound are -inf), so a decode row and the same row in a verify get the same search length and
# the same order of tied keys (the order changes the attention's summation order). 0 = the live bound (N5b).
FIXED_W = os.environ.get("NC95_DSA_FIXED_W", "1") != "0"
ROWS_MAX = 16
# N24: top-k splits for every R <= SPLIT_ROWS (topk_splits). 24: the most that R = 4 still gets on the grid (4 x 32
# is capped by cores / rows); rows of <= 24 chunks (W <= 49152) keep the old R = 1 tree, <= 21 the old R = 3 tree.
SPLITS = int(os.environ.get("NC95_DSA_TOPK_SPLITS", "24"))
SPLIT_ROWS = 4
CB_Q, CB_K, CB_W, CB_RAW, CB_S, CB_META_C, CB_META_W, CB_SCRATCH, CB_STAGE, CB_PT = range(10)
CB_G = 0
_DEBUG = []  # tests: [("SCORE_DEBUG", "1" raw head 0 | "2" w tile 0 | "3" relu(raw0) w0)]


def score(qi, wts, ik, pos_f, Sp: int, cores: int | None = None, rt=None, pv=None, row0: int = 0, rows: int | None = None):
    """qi bf16 TILE [1, 1, R, 512]; wts fp32 TILE [1, 1, R, 4] (scaled head weights); ik bf16 TILE [1, 1, Smax, 128];
    pos_f fp32 TILE [1, 1, R, 1] (row positions); Sp: key bucket (multiple of 32, >= 2048, <= Smax).
    Returns (scores bf16 ROW_MAJOR [1, 1, R, W], search length uint32 ROW_MAJOR [1, 1, 1, 1]); W = ceil2048(Sp) and
    the search length = W with FIXED_W (columns past the live bound -inf), else W = Sp and the live bound.
    rt (N52, dsa.RT_WIDTH): (base fp32 position tile, add, smax): Sp is ignored; the kernel computes the bucket
    bucket(base row 0 + add, smax) on the device; W = ceil2048(smax) and the search length = ceil2048(max(that, 2048))
    (columns past it are not written and not searched). One program for every bucket; equal to the Sp form at its Sp.
    pv (N54): the lane's page view (tt/paged.PageView) of an index-key pool `ik`: key s is read from the pool row of the
    lane's logical row s (PAGED reader; the lane's rows bound Smax). Scores and bound are those of the flat cache.
    row0 / rows (DSL1): the call's rows are rows row0 .. row0 + rows - 1 of qi / wts (a lane's rows of the lane-major
    step tile, so no slice program); pos_f holds the call's own `rows` positions. Default: all of qi's rows. Bitwise the
    call on a slice of those rows."""
    mesh = qi.device()
    R = int(tuple(qi.shape)[-2]) if rows is None else int(rows)
    assert row0 >= 0 and row0 + R <= int(tuple(qi.shape)[-2]) and row0 + R <= int(tuple(wts.shape)[-2]), (row0, R)
    assert row0 == 0 or row0 + R <= 16, ("the reader moves rows within faces 0-1 (rows < 16)", row0, R)
    f32out = ("SCORE_F32OUT", "1") in _DEBUG
    defines = list(_DEBUG)
    if rt is not None:
        base, wadd, smax = rt
        assert FIXED_W and not f32out, "the run-time width needs the fixed search width (NC95_DSA_FIXED_W=1)"
        assert 1 <= R <= ROWS_MAX and smax % 32 == 0 and smax >= TOPK, (R, smax)
        assert tuple(qi.shape)[-1] == 512 and tuple(ik.shape)[-1] == 128 and (pv.rows if pv else int(tuple(ik.shape)[-2])) >= smax
        from models.demos.blackhole.nc95.tt.decode import MIN_BUCKET

        Sp = smax  # the cap's compile-time stand-in (the kernel's cap is the run-time bucket)
        W = -(-smax // TOPK) * TOPK
        defines.append(("SCORE_RT", "1"))
        rt_named = {"wadd": int(wadd), "smax": int(smax), "min_bucket": int(MIN_BUCKET)}
    else:
        assert 1 <= R <= ROWS_MAX and Sp % 32 == 0 and Sp >= TOPK, (R, Sp)
        assert tuple(qi.shape)[-1] == 512 and tuple(ik.shape)[-1] == 128 and (pv.rows if pv else int(tuple(ik.shape)[-2])) >= Sp
        W = -(-Sp // TOPK) * TOPK if FIXED_W and not f32out else Sp
        base, rt_named = None, {}
    out = F.allocate((1, 1, R, W), ttnn.float32 if f32out else ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh)
    bound = F.allocate((1, 1, 1, 1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh)
    work = F.grid_cores(mesh, cores)
    crs = F.core_ranges(work, mesh)
    n = len(work)
    named_r = {"rows": R, "sp_tiles": Sp // 32, "kb": KB, "topk": TOPK, "min_tiles": MIN_TILES, "bound_q": BOUND_Q,
               **rt_named}
    ct_r = F.accessor_args(qi) + F.accessor_args(ik) + F.accessor_args(wts) + F.accessor_args(pos_f)
    extra = []
    if base is not None:
        ct_r = ct_r + F.accessor_args(base)
        extra = [base.buffer_address()]
    rdefs = [("SCORE_RT", "1")] if base is not None else []
    if pv is not None:  # N54: the table args follow the reader's own (6 / 7 with SCORE_RT)
        extra = extra + pv.args()
        rdefs.append(("PAGED", "1"))
        named_r["cb_pt"] = CB_PT
    rd = F.reader(F.kernel_source(NAME, "score_reader.cpp"), crs, ct_r,
                  [(w.core, [qi.buffer_address(), ik.buffer_address(), wts.buffer_address(), pos_f.buffer_address(),
                             w.index, n] + extra + [int(row0)]) for w in work], named=named_r,
                  defines=rdefs)
    wr = F.writer(F.kernel_source(NAME, "score_writer.cpp"), crs, F.accessor_args(out) + F.accessor_args(bound),
                  [(w.core, [out.buffer_address(), bound.buffer_address(), w.index, n]) for w in work],
                  named={"rows": R, "kb": KB, "w_tiles": W // 32 if FIXED_W and not f32out else 0}, defines=defines)
    cp = _score_compute(crs, R, _DEBUG)
    bf, f32, u32 = ttnn.bfloat16, ttnn.float32, ttnn.uint32
    cbs = [
        F.cb(CB_Q, bf, 2048, 16, crs),
        F.cb(CB_K, bf, 2048, 2 * KB * 4, crs),
        F.cb(CB_W, f32, 4096, 4, crs),
        F.cb(CB_RAW, f32, 4096, KB * 4, crs),
        F.cb(CB_S, f32, 4096, 2 * KB, crs),
        F.cb(CB_META_C, u32, 64, 1, crs),
        F.cb(CB_META_W, u32, 128, 1, crs),
        F.cb(CB_SCRATCH, u32, 2048, 1, crs),
        F.cb(CB_STAGE, bf, ROWS_MAX * KB * 128 + 64, 1, crs),
    ] + ([F.cb(CB_PT, u32, pv.page_bytes, 1, crs)] if pv is not None else [])
    F.run([qi, ik, wts, pos_f] + ([base] if base is not None else []) + ([pv.table] if pv is not None else []) + [out, bound],
          F.program([rd, cp, wr], cbs))
    return out, bound


# DS3 A: the score compute keeps the head matmuls in Dest and runs relu / weight / head sum over the SFPU vectors of the
# call's rows only (score_live.h; bit for bit the full path on every row read). 0 = the full-tile path.
SCORE_LIVE = os.environ.get("NC95_DSA_SCORE_LIVE", "1") != "0"


def _score_compute(crs, R: int, debug):
    defines = list(debug)
    named = {"kb": KB}
    if SCORE_LIVE and not debug:
        defines.append(("SCORE_LIVE", "1"))
        named["rows"] = R
    return F.compute(F.kernel_source(NAME, "score_compute.cpp"), crs, named=named, fp32_dest=True, defines=defines,
                     unpack_to_dest_fp32=(CB_RAW, CB_W), full_sync=True)


# DS3: one score program for every lane of a step on the shared pool (score_lanes). 0 = one score call per lane.
SCORE_LANES = os.environ.get("NC95_DSA_SCORE_LANES", "1") != "0"
LANES_MAX = 4  # runtime-arg slots (fixed count: one program hash for 2-4 lanes, inventory A13)


def lane_cores(nts, cores: int, min_tiles: int = MIN_TILES) -> list[int]:
    """The score_lanes core split (score_reader.cpp lane_cores, the same integer steps): lane l's live key tiles nts[l]
    -> its core count. need = ceil(nt / min_tiles); n = max(1, min(need, cores * nt // total)); while the sum exceeds
    cores, one less for the lane with the most cores per tile (n > 1, lowest index on ties); while cores are left, one
    more for the lane with the most tiles per core (n < need, lowest index on ties). Lane l's cores follow lanes < l."""
    L = len(nts)
    need = [(t + min_tiles - 1) // min_tiles for t in nts]
    total = sum(nts)
    n = []
    for l in range(L):
        v = min(need[l], cores * nts[l] // total)
        n.append(1 if v == 0 else v)
    used = sum(n)
    while used > cores:
        best = L
        for l in range(L):
            if n[l] > 1 and (best == L or n[l] * nts[best] > n[best] * nts[l]):
                best = l
        n[best] -= 1
        used -= 1
    while used < cores:
        best = L
        for l in range(L):
            if n[l] < need[l] and (best == L or nts[l] * n[best] > nts[best] * n[l]):
                best = l
        if best == L:
            break
        n[best] += 1
        used += 1
    return n


def lane_assignment(nts, cores: int, min_tiles: int = MIN_TILES) -> list[tuple[int, int, int, int] | None]:
    """Per core (score_reader.cpp's LANES setup): (lane, index in the lane's group, first key tile, key tiles), or None
    for an idle core."""
    n = lane_cores(nts, cores, min_tiles)
    out = []
    for core in range(cores):
        lane, start = None, 0
        for l, k in enumerate(n):
            if lane is None and core < start + k:
                lane = l
                break
            start += k
        if lane is None:
            out.append(None)
            continue
        ci, nl, nt = core - start, n[lane], nts[lane]
        base, extra = divmod(nt, nl)
        out.append((lane, ci, ci * base + min(ci, extra), base + (1 if ci < extra else 0)))
    return out


def lane_tiles(positions, base: int, wadd: int, smax: int, min_bucket: int) -> int:
    """A lane's live key tiles as score_reader.cpp derives them (SCORE_RT): positions = its rows' positions, base = row 0
    of its RT base tile."""
    need = base + wadd
    sp = min_bucket
    while sp < need:
        sp *= 2
    sp = min(sp, smax)
    bound = -(-(max(positions) + 1) // BOUND_Q) * BOUND_Q
    bound = min(max(bound, TOPK), sp)
    return bound // 32


def score_lanes(qi, wts, ik, lanes, cores: int | None = None):
    """DS3: the scores of 2..LANES_MAX lanes in one program. lanes = [(pos_f, rt, pv, row0, rows)] with the same rows,
    rt's (add, smax) and page table for every lane, one shared index-key pool `ik`; each lane as score(qi, wts, ik,
    pos_f, rt=rt, pv=pv, row0=row0, rows=rows). Cores are split between lanes (lane_cores); a key tile's arithmetic is
    the one-lane call's, so every lane's (scores, search length) equal its score() call. Returns [(scores, bound)]."""
    mesh = qi.device()
    L = len(lanes)
    assert 2 <= L <= LANES_MAX, L
    R = int(lanes[0][4])
    _, (_, wadd, smax), pv0, _, _ = lanes[0]
    assert FIXED_W and not _DEBUG
    for pos_f, rt, pv, row0, rows in lanes:
        assert rt is not None and pv is not None and int(rows) == R and tuple(rt[1:]) == (wadd, smax), (rows, rt)
        assert pv.table.buffer_address() == pv0.table.buffer_address() and pv.page_bytes == pv0.page_bytes
        assert pv.lbs == pv0.lbs and pv.rows >= smax and row0 + R <= 16 and row0 + R <= int(tuple(qi.shape)[-2])
        assert F.accessor_args(pos_f) == F.accessor_args(lanes[0][0]) and F.accessor_args(rt[0]) == F.accessor_args(lanes[0][1][0])
    assert 1 <= R <= ROWS_MAX and smax % 32 == 0 and smax >= TOPK, (R, smax)
    assert tuple(qi.shape)[-1] == 512 and tuple(ik.shape)[-1] == 128
    from models.demos.blackhole.nc95.tt.decode import MIN_BUCKET

    W = -(-smax // TOPK) * TOPK
    outs = [F.allocate((1, 1, R, W), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh) for _ in range(L)]
    bounds = [F.allocate((1, 1, 1, 1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh) for _ in range(L)]
    work = F.grid_cores(mesh, cores)
    crs = F.core_ranges(work, mesh)
    n = len(work)
    named_r = {"rows": R, "sp_tiles": smax // 32, "kb": KB, "topk": TOPK, "min_tiles": MIN_TILES, "bound_q": BOUND_Q,
               "wadd": int(wadd), "smax": int(smax), "min_bucket": int(MIN_BUCKET), "cb_pt": CB_PT,
               "lanes_max": LANES_MAX}
    ct_r = (F.accessor_args(qi) + F.accessor_args(ik) + F.accessor_args(wts) + F.accessor_args(lanes[0][0])
            + F.accessor_args(lanes[0][1][0]))
    slots = []
    for pos_f, rt, pv, row0, _ in lanes:
        slots += [pos_f.buffer_address(), rt[0].buffer_address(), pv.lane, int(row0)]
    slots += [0] * (4 * (LANES_MAX - L))
    head = [qi.buffer_address(), ik.buffer_address(), wts.buffer_address()]
    tail = [L, pv0.table.buffer_address(), pv0.page_bytes, pv0.lbs] + slots
    rd = F.reader(F.kernel_source(NAME, "score_reader.cpp"), crs, ct_r,
                  [(w.core, head + [w.index, n] + tail) for w in work], named=named_r,
                  defines=[("SCORE_RT", "1"), ("PAGED", "1"), ("LANES", "1")])
    wslots = [v for o, b in zip(outs, bounds) for v in (o.buffer_address(), b.buffer_address())]
    wslots += [0] * (2 * (LANES_MAX - L))
    wr = F.writer(F.kernel_source(NAME, "score_writer.cpp"), crs, F.accessor_args(outs[0]) + F.accessor_args(bounds[0]),
                  [(w.core, [w.index, n] + wslots) for w in work],
                  named={"rows": R, "kb": KB, "w_tiles": W // 32}, defines=[("SCORE_RT", "1"), ("LANES", "1")])
    cp = _score_compute(crs, R, [])
    bf, f32, u32 = ttnn.bfloat16, ttnn.float32, ttnn.uint32
    cbs = [
        F.cb(CB_Q, bf, 2048, 16, crs),
        F.cb(CB_K, bf, 2048, 2 * KB * 4, crs),
        F.cb(CB_W, f32, 4096, 4, crs),
        F.cb(CB_RAW, f32, 4096, KB * 4, crs),
        F.cb(CB_S, f32, 4096, 2 * KB, crs),
        F.cb(CB_META_C, u32, 64, 1, crs),
        F.cb(CB_META_W, u32, 128, 1, crs),
        F.cb(CB_SCRATCH, u32, 8192, 1, crs),
        F.cb(CB_STAGE, bf, ROWS_MAX * KB * 128 + 64, 1, crs),
        F.cb(CB_PT, u32, pv0.page_bytes, 1, crs),
    ]
    io = [qi, ik, wts] + [x for pos_f, rt, _, _, _ in lanes for x in (pos_f, rt[0])] + [pv0.table] + outs + bounds
    F.run(io, F.program([rd, cp, wr], cbs))
    return list(zip(outs, bounds))


def gather(idx, k_cache, v_cache, cores: int | None = None):
    """idx uint32 ROW_MAJOR [1, 1, R, 2048]; k/v caches bf16 TILE [1, 1, Smax, 256]. Returns (kg, vg bf16 TILE
    [1, R, 2048, 256], mask fp32 TILE [1, R, 1, 2048])."""
    mesh = idx.device()
    R = int(tuple(idx.shape)[-2])
    hd = int(tuple(k_cache.shape)[-1])
    assert tuple(idx.shape)[-1] == TOPK and hd == 256 and int(tuple(v_cache.shape)[-1]) == 256
    kg = F.allocate((1, R, TOPK, hd), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh)
    vg = F.allocate((1, R, TOPK, hd), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh)
    mask = F.allocate((1, R, 1, TOPK), ttnn.float32, ttnn.TILE_LAYOUT, mesh)
    units = R * (TOPK // 32)
    work = F.grid_cores(mesh, min(units, cores or 10**9))
    crs = F.core_ranges(work, mesh)
    n = len(work)
    ct = F.accessor_args(idx)
    src = F.kernel_source(NAME, "gather.cpp")
    common = {"rows": R, "cb_g": CB_G}
    kr = F.writer(src, crs, ct + F.accessor_args(k_cache) + F.accessor_args(kg) + F.accessor_args(mask),
                  [(w.core, [idx.buffer_address(), k_cache.buffer_address(), kg.buffer_address(), mask.buffer_address(),
                             w.index, n, units]) for w in work], named={**common, "write_mask": 1})
    vr = F.reader(src, crs, ct + F.accessor_args(v_cache) + F.accessor_args(vg) + F.accessor_args(mask),
                  [(w.core, [idx.buffer_address(), v_cache.buffer_address(), vg.buffer_address(), mask.buffer_address(),
                             w.index, n, units]) for w in work], named={**common, "write_mask": 0, "cb_g": CB_G + 1})
    gbytes = 8 * 2048 + 4 * 16 * 64 + 128 + 4096 + 64
    cbs = [F.cb(CB_G, ttnn.uint32, gbytes, 1, crs), F.cb(CB_G + 1, ttnn.uint32, gbytes, 1, crs)]
    F.run([idx, k_cache, v_cache, kg, vg, mask], F.program([kr, vr], cbs))
    return kg, vg, mask



# gather_packed variant (N30): "split" (default since the R=1 follow-up) = the two RISCs of a core take the same units,
# V half + mask on one and K half on the other (512 B reads, 8-tile copies; twice the cores: R=1 64 cores, 8k profile
# 97.6 -> 56.0 us/call vs "copy"; R=3 110 cores, 113.1 -> 111.3); "copy" = both RISCs whole rows on different units
# (stage 1); "tilize" = the hardware tilize in a compute kernel (not a copy: denormals / -0 flushed, NaN -> inf;
# measured only). All three give the same kg / vg / mask on real caches; split and copy are copies (bitwise always).
GATHER_MODE = os.environ.get("NC95_N30_GATHER", "split")


def gather_packed(idx, kvp, cores: int | None = None, mode: str | None = None):
    """N30 gather v2: idx uint32 ROW_MAJOR [1, 1, R, 2048]; kvp the packed bf16 ROW_MAJOR cache [1, 1, Smax, 512]
    ([V | K], one 1 KB page per key). One 1 KB read per selected key (the tile-layout `gather` needs 32 reads of 64 B),
    the face-row pieces copied into the unit's 8 V and 8 K tiles on the RISC (an exact copy: the same kg / vg / mask as
    `gather`; the hardware tilize is not one: it flushes denormals and -0 and turns NaN into inf). Both data-movement
    RISCs of a core take units (split: the same units, V / K halves). Returns (kg, vg bf16 TILE [1, R, 2048, 256], mask fp32 TILE [1, R, 1, 2048]).
    `mode` (default GATHER_MODE): "copy", "split" or "tilize" (see GATHER_MODE)."""
    mode = mode or GATHER_MODE
    mesh = idx.device()
    R = int(tuple(idx.shape)[-2])
    assert tuple(idx.shape)[-1] == TOPK and kvp.layout == ttnn.ROW_MAJOR_LAYOUT and tuple(kvp.shape)[-1] == 512
    assert kvp.dtype == ttnn.bfloat16, kvp.dtype
    kg = F.allocate((1, R, TOPK, 256), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh)
    vg = F.allocate((1, R, TOPK, 256), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh)
    mask = F.allocate((1, R, 1, TOPK), ttnn.float32, ttnn.TILE_LAYOUT, mesh)
    units = R * (TOPK // 32)
    if mode == "tilize":
        return _gather_packed_tilize(idx, kvp, kg, vg, mask, units, cores, mesh)
    assert mode in ("copy", "split"), mode
    per_core = 2 if mode == "copy" else 1
    work = F.grid_cores(mesh, min(-(-units // per_core), cores or 10**9))
    crs = F.core_ranges(work, mesh)
    n = len(work)
    ct = F.accessor_args(idx) + F.accessor_args(kvp) + F.accessor_args(kg) + F.accessor_args(vg) + F.accessor_args(mask)
    src = F.kernel_source(NAME, "gather_rows.cpp")
    addrs = [idx.buffer_address(), kvp.buffer_address(), kg.buffer_address(), vg.buffer_address(), mask.buffer_address()]
    if mode == "copy":
        k0 = F.reader(src, crs, ct, [(w.core, addrs + [w.index, 2 * n, units]) for w in work],
                      named={"cb_g": CB_G, "half": 0})
        k1 = F.writer(src, crs, ct, [(w.core, addrs + [n + w.index, 2 * n, units]) for w in work],
                      named={"cb_g": CB_G + 1, "half": 0})
    else:
        rt = [(w.core, addrs + [w.index, n, units]) for w in work]
        k0 = F.reader(src, crs, ct, rt, named={"cb_g": CB_G, "half": 1})
        k1 = F.writer(src, crs, ct, rt, named={"cb_g": CB_G + 1, "half": 2})
    gbytes = 2 * 32 * 1024 + 256 + 16 * 2048 + 4096 + 64
    cbs = [F.cb(CB_G, ttnn.uint32, gbytes, 1, crs), F.cb(CB_G + 1, ttnn.uint32, gbytes, 1, crs)]
    F.run([idx, kvp, kg, vg, mask], F.program([k0, k1], cbs))
    return kg, vg, mask


def _gather_packed_tilize(idx, kvp, kg, vg, mask, units, cores, mesh):
    """The hardware-tilize gather (N30 A/B only): reader -> 32 x 512 row-major block -> tilize_block -> writer. One
    unit at a time per core, double-buffered CBs."""
    work = F.grid_cores(mesh, min(units, cores or 10**9))
    crs = F.core_ranges(work, mesh)
    n = len(work)
    cb_in, cb_out, cb_aux = 0, 16, 1
    rd = F.reader(F.kernel_source(NAME, "gather_tl_reader.cpp"), crs,
                  F.accessor_args(idx) + F.accessor_args(kvp) + F.accessor_args(mask),
                  [(w.core, [idx.buffer_address(), kvp.buffer_address(), mask.buffer_address(), w.index, n, units])
                   for w in work], named={"cb_in": cb_in, "cb_aux": cb_aux})
    wr = F.writer(F.kernel_source(NAME, "gather_tl_writer.cpp"), crs, F.accessor_args(kg) + F.accessor_args(vg),
                  [(w.core, [kg.buffer_address(), vg.buffer_address(), w.index, n, units]) for w in work],
                  named={"cb_out": cb_out})
    groups = {}
    for w in work:
        groups.setdefault(len(range(w.index, units, n)), []).append(w)
    cps = [F.compute(F.kernel_source(NAME, "gather_tl_compute.cpp"),
                     ttnn.CoreRangeSet([ttnn.CoreRange(w.core, w.core) for w in ws]), [cnt],
                     named={"cb_in": cb_in, "cb_out": cb_out}, fp32_dest=False) for cnt, ws in groups.items()]
    cbs = [F.cb(cb_in, ttnn.bfloat16, 2048, 32, crs), F.cb(cb_out, ttnn.bfloat16, 2048, 32, crs),
           F.cb(cb_aux, ttnn.uint32, 128 + 4096 + 64, 1, crs)]
    F.run([idx, kvp, kg, vg, mask], F.program([rd, wr, *cps], cbs))
    return kg, vg, mask


def topk_splits(R: int) -> int:
    """num_row_splits of an R-row call. The op splits each row over min(request, 64, cores / R, W / 2048 chunks)
    cores and returns tied scores in the order of that split tree, so a row's selection order (the attention's
    summation order) depends on the effective split count (n24_topk_splits: the order groups are exactly the
    effective counts). N24: one request for every R <= SPLIT_ROWS (verify rows at depth <= 3; B=2 lanes call per
    lane), so a committed position's top-k order does not depend on the verify row count (was 32 at R = 1, 21 at
    R = 3, 16 at R = 4: depth 3 left decode above 16 chunks, W > 32768, depth 2 above 21). Needs SPLIT_ROWS x SPLITS
    cores. 0 = the old per-R rule."""
    if SPLITS and R <= SPLIT_ROWS:
        return SPLITS
    return 32 if R == 1 else max(2, 64 // R)


def topk(scores, bound):
    R = int(tuple(scores.shape)[-2])
    return ttnn.experimental.topk_large_indices(scores, k=TOPK, valid_length_tensor=bound, num_row_splits=topk_splits(R))
