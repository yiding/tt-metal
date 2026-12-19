# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 KV row write (N11 item 4): the decode / verify DSA cache write of T consecutive rows at a device-side position
as ONE program for all cache tensors (replaces T x (slice + to_memory_config + paged_update_cache) per tensor).
One data-movement core per (tensor, column tile): read the input tile and the cache tile(s) the rows land in, move the
face rows, write back. Exact (a copy).

pairs: [(x bf16 [1, 1, T, W] TILE DRAM, cache bf16 [1, 1, S, W] TILE DRAM), ...]; pos: int32 [1] device tensor holding
the position of row 0 (rows are consecutive). Returns the last cache.
"""

from __future__ import annotations

import ttnn

from models.demos.blackhole.nc95.tt.fused import resid
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = "models/demos/blackhole/nc95/tt/fused/kv_write/kernels"
ROWS = f"{KDIR}/rows.cpp"
MAX_ROWS = 32


def run(pairs, pos):
    x0 = pairs[0][0]
    mesh = x0.device()
    T = int(tuple(x0.shape)[-2])
    assert 1 <= T <= MAX_ROWS, T
    work = []
    for x, cache in pairs:
        W = int(tuple(x.shape)[-1])
        assert int(tuple(x.shape)[-2]) == T and W % 32 == 0 and int(tuple(cache.shape)[-1]) == W, (x.shape, cache.shape)
        for t in (x, cache):
            assert t.dtype == ttnn.bfloat16 and t.layout == ttnn.TILE_LAYOUT, (t.dtype, t.layout)
            assert t.memory_config().buffer_type == ttnn.BufferType.DRAM and not t.is_sharded(), t.memory_config()
        for j in range(W // 32):
            work.append((x, cache, j, W // 32))
    cs = resid.cores_for(mesh, len(work))
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cs])
    rt = [(c, [x.buffer_address(), cache.buffer_address(), pos.buffer_address(), j, wt])
          for c, (x, cache, j, wt) in zip(cs, work)]
    k = fp.reader_kernel(ROWS, crs, [T], rt)
    cbs = [fp.cb_descriptor(0, ttnn.bfloat16, 2048, 3, crs), fp.cb_descriptor(1, ttnn.uint32, 64, 1, crs)]
    io = [x for x, _ in pairs] + [pos] + [c for _, c in pairs]
    return fp.run_program(io, fp.program_descriptor([k], cbs))
