# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 head unshard (N31): the column-chunked LM head's L1 width-sharded chunk outputs written into their column
slices of one interleaved DRAM logits tensor, one program per group of chunks, on the chunks' output cores (each core
copies its own shard; both data-movement RISCs split its tiles). Only rows < T are written (faces 0/1, and 2/3 past
16 rows): every reader of the head logits (head_argmax, head_sample, the host reads, ttnn row-wise ops) reads rows < T;
rows >= T of the tile row are left as allocated.

    run(ys, starts, lg)   ys: chunk outputs fp32 [1, 1, T, n_c] L1 WIDTH_SHARDED (ROW_MAJOR shard grid, one tile row),
                          starts: each chunk's first global tile column in lg, lg: fp32 [1, 1, T, Vc] DRAM interleaved

With `unshard` in NC95_SAMPLER_RUST the kernel is kernels/unshard.rs (rust.py), with the same rows.
"""

from __future__ import annotations

import ttnn

from models.demos.blackhole.nc95.tt.fused import sampler_rust
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = "models/demos/blackhole/nc95/tt/fused/head_unshard/kernels"
KERNEL = f"{KDIR}/unshard.cpp"
TILE = 32


def shard_layout(y):
    """(cores in shard order, tiles per core shard, valid tiles) of a width-sharded one-tile-row output"""
    spec = y.memory_config().shard_spec
    cores = ttnn.corerange_to_cores(spec.grid, None, spec.orientation == ttnn.ShardOrientation.ROW_MAJOR)
    per = int(spec.shape[1]) // TILE
    return cores, per, -(-int(tuple(y.shape)[-1]) // TILE)


def split_args(per: int, valid: int, ncores: int, start: int):
    """per core index: [(first local tile, tiles, global tile) for RISC 0, for RISC 1]"""
    out = []
    for j in range(ncores):
        n = max(0, min(per, valid - j * per))
        h = (n + 1) // 2
        g = start + j * per
        out.append([(0, h, g), (h, n - h, g + h)])
    return out


def run(ys, starts, lg):
    T = int(tuple(lg.shape)[-2])
    assert lg.dtype == ttnn.float32 and T <= TILE and len(ys) == len(starts) and ys, (lg.dtype, T)
    if sampler_rust.select("unshard"):
        from models.demos.blackhole.nc95.tt.fused.head_unshard import rust

        fp.run_program([*ys, lg], rust.program(ys, starts, lg))
        return lg
    cores, per, _ = shard_layout(ys[0])
    words = {(c.x, c.y): [[lg.buffer_address()], [lg.buffer_address()]] for c in cores}
    for y, s in zip(ys, starts):
        assert y.dtype == ttnn.float32 and int(tuple(y.shape)[-2]) == T, (y.dtype, tuple(y.shape))
        cy, py, valid = shard_layout(y)
        assert [(c.x, c.y) for c in cy] == [(c.x, c.y) for c in cores] and py == per, "chunk outputs on other cores"
        for c, parts in zip(cores, split_args(per, valid, len(cores), s)):
            for r in range(2):
                words[(c.x, c.y)][r] += [y.buffer_address(), *parts[r]]
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    ct = [T, len(ys)] + fp.accessor_args(lg)
    k0 = fp.writer_kernel(KERNEL, crs, ct, [(c, words[(c.x, c.y)][0]) for c in cores])
    k1 = fp.reader_kernel(KERNEL, crs, ct, [(c, words[(c.x, c.y)][1]) for c in cores])
    fp.run_program([*ys, lg], fp.program_descriptor([k0, k1]))
    return lg
