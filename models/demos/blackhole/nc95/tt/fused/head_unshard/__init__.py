# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 head unshard (N31): the column-chunked LM head's L1 width-sharded chunk outputs written into their column
slices of one interleaved DRAM logits tensor, one program per group of chunks, on the chunks' output cores (each core
copies its own shard; both data-movement RISCs split its tiles). Only rows < T are written (faces 0/1, and 2/3 past
16 rows): every reader of the head logits (head_argmax, head_sample, the host reads, ttnn row-wise ops) reads rows < T;
rows >= T of the tile row are left as allocated.

    run(ys, starts, lg)   ys: chunk outputs fp32 [1, 1, T, n_c] L1 WIDTH_SHARDED (ROW_MAJOR shard grid, one tile row),
                          starts: each chunk's first global tile column in lg, lg: fp32 [1, 1, T, Vc] DRAM interleaved
"""

from __future__ import annotations

import ttnn

from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

TILE = 32


def shard_layout(y):
    """(cores in shard order, tiles per core shard, valid tiles) of a width-sharded one-tile-row output"""
    spec = y.memory_config().shard_spec
    cores = ttnn.corerange_to_cores(spec.grid, None, spec.orientation == ttnn.ShardOrientation.ROW_MAJOR)
    per = int(spec.shape[1]) // TILE
    return cores, per, -(-int(tuple(y.shape)[-1]) // TILE)


def run(ys, starts, lg):
    from models.demos.blackhole.nc95.tt.fused.head_unshard import rust  # it needs shard_layout

    T = int(tuple(lg.shape)[-2])
    assert lg.dtype == ttnn.float32 and T <= TILE and len(ys) == len(starts) and ys, (lg.dtype, T)
    places = [([(c.x, c.y) for c in cores], per) for cores, per, _ in map(shard_layout, ys)]
    assert all(p == places[0] for p in places), "chunk outputs on other cores"
    fp.run_program([*ys, lg], rust.program(ys, starts, lg))
    return lg
