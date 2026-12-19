# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 KV row write (N11 item 4): the decode / verify DSA cache write of T consecutive rows at a device-side position
as ONE program for all cache tensors (replaces T x (slice + to_memory_config + paged_update_cache) per tensor).
One data-movement core per (tensor, column tile): read the input tile and the cache tile(s) the rows land in, move the
face rows, write back. Exact (a copy).

pairs: [(x bf16 [1, 1, T, W] TILE DRAM, cache bf16 [1, 1, S, W] TILE DRAM), ...]; pos: int32 [1] device tensor holding
the position of row 0 (rows are consecutive). Returns the last cache.
N13 lanes: rows=R, row0=r0 writes input rows r0..r0+R-1 (x holds every lane's rows) at the position.
"""

from __future__ import annotations

import ttnn

from models.demos.blackhole.nc95.tt.fused import resid
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = "models/demos/blackhole/nc95/tt/fused/kv_write/kernels"
ROWS = f"{KDIR}/rows.cpp"
MAX_ROWS = 32


def run(pairs, pos):
    """B=1: all rows of x at the position."""
    return run_lanes([(pairs, pos, 0)], int(tuple(pairs[0][0].shape)[-2]))


def run_lanes(lanes, rows):
    """lanes: [(pairs, pos, row0)] (N13: lane l's `rows` rows are input rows row0.. of its pairs' x, written at its
    own position into its own caches), all in one program."""
    x0 = lanes[0][0][0][0]
    mesh = x0.device()
    TX = int(tuple(x0.shape)[-2])
    T = rows
    work = []
    for pairs, pos, row0 in lanes:
        assert 1 <= T <= MAX_ROWS and row0 + T <= min(TX, 32), (T, row0, TX)
        for x, cache in pairs:
            W = int(tuple(x.shape)[-1])
            assert int(tuple(x.shape)[-2]) == TX and W % 32 == 0 and int(tuple(cache.shape)[-1]) == W, (x.shape, cache.shape)
            for t in (x, cache):
                assert t.dtype == ttnn.bfloat16 and t.layout == ttnn.TILE_LAYOUT, (t.dtype, t.layout)
                assert t.memory_config().buffer_type == ttnn.BufferType.DRAM and not t.is_sharded(), t.memory_config()
            for j in range(W // 32):
                work.append((x, cache, pos, j, W // 32, row0))
    cs = resid.cores_for(mesh, len(work))
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cs])
    rt = [(c, [x.buffer_address(), cache.buffer_address(), pos.buffer_address(), j, wt, row0])
          for c, (x, cache, pos, j, wt, row0) in zip(cs, work)]
    k = fp.reader_kernel(ROWS, crs, [T], rt)
    cbs = [fp.cb_descriptor(0, ttnn.bfloat16, 2048, 3, crs), fp.cb_descriptor(1, ttnn.uint32, 64, 1, crs)]
    xs = []
    for x, _ in lanes[0][0]:
        xs.append(x)
    io = xs + [pos for _, pos, _ in lanes] + [c for pairs, _, _ in lanes for _, c in pairs]
    return fp.run_program(io, fp.program_descriptor([k], cbs))
