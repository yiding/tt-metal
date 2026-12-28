# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 KV row write (N11 item 4): the decode / verify DSA cache write of T consecutive rows at a device-side position
as ONE program for all cache tensors (replaces T x (slice + to_memory_config + paged_update_cache) per tensor).
One data-movement core per two column tiles of a lane's tensors: read the input tile and the cache tile(s) the rows land in,
move the face rows, write back. Exact (a copy).

pairs: [(x bf16 [1, 1, T, W] TILE DRAM, cache bf16 [1, 1, S, W] TILE DRAM), ...]; pos: int32 [1] device tensor holding
the position of row 0 (rows are consecutive). Returns the last cache.
N13 lanes: rows=R, row0=r0 writes input rows r0..r0+R-1 (x holds every lane's rows) at the position.
N30: a TILE cache with fewer rows than a position takes only the rows below its length (the small K / V caches of the
first 2048 keys); a pair (x [1, 1, T, 256], kvp bf16 ROW_MAJOR [1, 1, S, 512], col0) writes x into the bytes
col0..col0+511 of the packed cache's rows (V: col0 0, K: 512).
N54 paged pools: a pair (x, cache, col0 or None, pv) names the lane's page view (tt/paged.PageView) of a pool cache: the
rows go through the lane's table row (the small tile caches of the same program have none).
"""

from __future__ import annotations

import ttnn

from models.demos.blackhole.nc95.tt.fused import small_rust
from models.demos.blackhole.nc95.tt.fused.kv_write import rust
from models.demos.blackhole.nc95.tt.fused.rust_toolchain import refuse
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = "models/demos/blackhole/nc95/tt/fused/kv_write/kernels"


def run(pairs, pos):
    """B=1: all rows of x at the position."""
    return run_lanes([(pairs, pos, 0)], int(tuple(pairs[0][0].shape)[-2]))


def run_lanes(lanes, rows):
    """lanes: up to four (pairs, pos, row0) (N13: lane l's `rows` rows are input rows row0.. of its pairs' x, written at its
    own position into its own caches), all in one program for any number of rows. Returns the last cache."""
    form = rust.form(lanes, rows)
    refuse("kv_write", form if isinstance(form, str) else None)
    return fp.run_program(*rust.program(form))


def chunk_rows(k, v, kvp, pos: int, T: int, cores: int | None = None, lo: int = 0, pv=None):
    """N30 prefill: rows 0..T-1 of k / v bf16 TILE [1, 1, Tp, 256] (rows >= T padding, not written) -> pages
    pos..pos+T-1 of the packed cache kvp bf16 ROW_MAJOR [1, 1, S, 512] ([V | K]). A RISC copy (exact), one unit per
    row tile; pos, T and lo are runtime args (one program per Tp).
    N34: rows < lo (a continuation's front rows: history already in the cache) are not written.
    N54: pv = the lane's page view of a pool kvp: pos.. are the lane's logical rows, written through its table row."""
    from models.demos.blackhole.nc95.tt import fused as F

    mesh = k.device()
    for t in (k, v):
        assert t.dtype == ttnn.bfloat16 and t.layout == ttnn.TILE_LAYOUT and tuple(t.padded_shape)[-1] == 256, (t.dtype, t.padded_shape)
    assert kvp.dtype == ttnn.bfloat16 and kvp.layout == ttnn.ROW_MAJOR_LAYOUT and tuple(kvp.shape)[-1] == 512, kvp.shape
    Tp = int(tuple(k.padded_shape)[-2])
    # The whole form has to fit, though only rows lo to T - 1 are written: tile_rows, for the same rows of the index keys, writes it all
    assert 0 <= lo < T <= Tp and pos + Tp <= (pv.rows if pv is not None else int(tuple(kvp.shape)[-2])), (pos, T, lo, Tp, kvp.shape)
    units = Tp // 32
    return rust.chunk_rows(k, v, kvp, pos, T, lo, pv, len(F.grid_cores(mesh, min(-(-units // 2), cores or 10**9))))


KEEP_FRONT = f"{KDIR}/keep_front.cpp"


def keep_front(x, cache, pos: int, front: int, pv=None):
    """N34: rows 0..front-1 of row tile 0 of x (bf16 TILE [1, 1, T, W], DRAM interleaved) <- cache rows
    pos..pos+front-1 (bf16 TILE [1, 1, S, W], pos tile-aligned), in place in x: a continuation pass's front rows are
    history, so the whole-tile cache fill of x at pos that follows rewrites those cache rows with their own values. One
    data-movement core per column tile, a RISC copy (exact); pos and front are runtime args (one program per W)."""
    from models.demos.blackhole.nc95.tt import fused as F

    W = int(tuple(x.padded_shape)[-1])
    for t in (x, cache):
        assert t.dtype == ttnn.bfloat16 and t.layout == ttnn.TILE_LAYOUT, (t.dtype, t.layout)
        assert t.memory_config().buffer_type == ttnn.BufferType.DRAM and not t.is_sharded(), t.memory_config()
    assert int(tuple(cache.padded_shape)[-1]) == W and W % 32 == 0, (x.shape, cache.shape)
    rows = pv.rows if pv is not None else int(tuple(cache.padded_shape)[-2])
    assert pos % 32 == 0 and 0 < front < 32 and pos + 32 <= rows, (pos, front)
    if small_rust.select("keep_front"):
        return rust.keep_front(x, cache, pos, front, pv)
    mesh = x.device()
    work = F.grid_cores(mesh, W // 32)
    crs = F.core_ranges(work, mesh)
    ct = F.accessor_args(x) + F.accessor_args(cache)
    pa, defs = (pv.args(), [("PAGED", "1")]) if pv is not None else ([], [])  # N54: cache = the lane's pool view
    k0 = F.reader(KEEP_FRONT, crs, ct, [(w.core, [x.buffer_address(), cache.buffer_address(), w.index, W // 32, pos // 32,
                                                  front] + pa) for w in work], defs)
    cbs = [F.cb(0, ttnn.bfloat16, 2048, 2, crs)] + ([F.cb(1, ttnn.uint32, pv.page_bytes, 1, crs)] if pa else [])
    return F.run([x] + ([pv.table] if pa else []) + [cache], F.program([k0], cbs))


TILE_ROWS = f"{KDIR}/tile_rows.cpp"
TILE_ROWS_CORES = 16


def tile_rows(x, cache, pos: int, rows: int, pv=None):
    """N35: rows 0..rows-1 of x (bf16 TILE [1, 1, T, W], DRAM interleaved; rows a multiple of 32, <= T's padded rows)
    -> cache rows pos..pos+rows-1 (bf16 TILE [1, 1, S, W], pos tile-aligned, pos + rows <= S), whole tiles. The same
    tiles as fill_cache(cache, slice(x, rows 0..rows-1), 0, update_idx=pos) writes, without the slice: that pair's
    programs depend on rows (= S - pos for the small K / V caches), one per continuation start, never warmed (fronts,
    post2 g_gate262 2026-12-22). A RISC copy (exact) on TILE_ROWS_CORES cores; pos and rows are runtime args, so the
    program depends on the widths only."""
    from models.demos.blackhole.nc95.tt import fused as F

    W = int(tuple(x.padded_shape)[-1])
    for t in (x, cache):
        assert t.dtype == ttnn.bfloat16 and t.layout == ttnn.TILE_LAYOUT, (t.dtype, t.layout)
        assert t.memory_config().buffer_type == ttnn.BufferType.DRAM and not t.is_sharded(), t.memory_config()
    assert int(tuple(cache.padded_shape)[-1]) == W and W % 32 == 0, (x.shape, cache.shape)
    S, Tp = (pv.rows if pv is not None else int(tuple(cache.padded_shape)[-2])), int(tuple(x.padded_shape)[-2])
    if not (pos % 32 == 0 and rows % 32 == 0 and 0 < rows <= Tp and pos + rows <= S):
        raise ValueError(f"kv_write.tile_rows: pos {pos}, rows {rows}, x rows {Tp}, cache rows {S}")
    if small_rust.select("tile_rows"):
        return rust.tile_rows(x, cache, pos, rows, pv, TILE_ROWS_CORES)
    mesh = x.device()
    work = F.grid_cores(mesh, TILE_ROWS_CORES)
    crs = F.core_ranges(work, mesh)
    n = len(work)
    ct = F.accessor_args(x) + F.accessor_args(cache)
    pa, defs = (pv.args(), [("PAGED", "1")]) if pv is not None else ([], [])  # N54: cache = the lane's pool view
    k0 = F.reader(TILE_ROWS, crs, ct, [(w.core, [x.buffer_address(), cache.buffer_address(), w.index, n, W // 32,
                                                 pos // 32, rows // 32] + pa) for w in work], defs)
    cbs = [F.cb(0, ttnn.bfloat16, 2048, 2, crs)] + ([F.cb(1, ttnn.uint32, pv.page_bytes, 1, crs)] if pa else [])
    return F.run([x] + ([pv.table] if pa else []) + [cache], F.program([k0], cbs))
