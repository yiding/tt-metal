# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""row_pick's programs in safe Rust: pick.rs, one for each width and format, for any row, and chosen.rs, one for each number of
cores and of lanes, for any width and any rows."""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.nc95.tt.fused import small_rust

KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "pick.rs")
CHOSEN = os.path.join(os.path.dirname(KERNEL), "chosen.rs")
LANES, TILES = 4, 4  # chosen.rs: the most lanes, and tiles of a row on a core


def program(x, out, row: int, work):
    constants = dict(BYTES={ttnn.bfloat16: 2, ttnn.float32: 4}[x.dtype])
    args = lambda: [((w.core.x, w.core.y), {"core": w.index}) for w in work]  # noqa: E731
    return small_rust.program(KERNEL, constants, dict(x=x, out=out), dict(cores=len(work), row=int(row)), len(work), args, x.device())


def chosen(x, ones, out, shard, most: int):
    """most: how many cores there are for it, in rows of 8, the order of the head's shards: so each core writes its own shard. A narrow
    tensor takes the first of them."""
    lanes, rows = len(ones), int(tuple(x.shape)[-2])
    columns = int(tuple(x.shape)[-1]) // 32
    tiles = -(-columns // most)
    assert tiles <= TILES, (columns, most)
    cores = -(-columns // tiles)
    tensors = dict(x=x, ones=[*ones, *[None] * (LANES - lanes)], out=out, shard=[shard])
    args = lambda: [((i % 8, i // 8), {"core": i}) for i in range(cores)]  # noqa: E731
    return small_rust.program(CHOSEN, {}, tensors, dict(tiles=tiles, lanes=lanes, rows=rows, sharded=shard is not None), cores, args, x.device())
