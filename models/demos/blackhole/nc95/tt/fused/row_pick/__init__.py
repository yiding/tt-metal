# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 row pick (N32): row r of a TILE tensor [1, 1, T, W] as [1, 1, 1, W], with r a run-time argument, so one program
serves every r of a fixed row form (ttnn.slice hashes its start: one program per prompt length). Exact copy, no
arithmetic (bf16 or fp32).

`chosen`: the drafter's pick after a verify. Here tensors on the device say which row, one for each lane, and all lanes
are one program."""

from __future__ import annotations

import ttnn

from models.demos.blackhole.nc95.tt import fused as F
from models.demos.blackhole.nc95.tt.fused.row_pick import rust

MAX_CORES = 32
CORES = 48  # `chosen` without a plan


def run(x, r: int):
    mesh = x.device()
    T, W = (int(v) for v in tuple(x.shape)[-2:])
    assert tuple(x.shape)[:-2] == (1, 1) and x.layout == ttnn.TILE_LAYOUT and W % 32 == 0 and 0 <= r < T, (x.shape, r)
    out = F.allocate([1, 1, 1, W], x.dtype, ttnn.TILE_LAYOUT, mesh)
    wt = W // 32
    work = F.grid_cores(mesh, min(MAX_CORES, wt))
    F.run([x, out], rust.program(x, out, r, work))
    out.update_tensor_topology(x.tensor_topology())
    return out


def chosen(x, ones, out, plan=None):
    """Row l of out (bf16 [1, 1, lanes, W]) = the row of x (bf16 [1, 1, rows <= 16, W]) where ones[l] (fp32 [1, 1, rows, 1])
    is 1. The other rows of out's tiles are 0, and so is row l if ones[l] has no 1. A copy: what the rows that aren't
    chosen hold can't reach out (NaN, inf). plan (dsmm.Plan of the matmuls that read out next): the same rows go to its
    activation shard too, which is returned (the caller frees it); None without a plan. ones, x and out keep their
    places, so a trace replays it."""
    mesh = x.device()
    (rows, W), lanes = (int(v) for v in tuple(x.shape)[-2:]), len(ones)
    assert x.dtype == out.dtype == ttnn.bfloat16 and x.layout == ttnn.TILE_LAYOUT and W % 32 == 0, (x.dtype, out.dtype, W)
    assert 1 <= lanes <= rust.LANES and rows <= 16, (lanes, rows)
    assert tuple(out.shape) == (1, 1, lanes, W) and tuple(x.shape)[:-2] == (1, 1), (tuple(x.shape), tuple(out.shape))
    assert all(o.dtype == ttnn.float32 and tuple(o.shape) == (1, 1, rows, 1) for o in ones), [tuple(o.shape) for o in ones]
    shard = None
    if plan is not None:
        assert plan.k == W, (plan, W)
        shard = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, lanes, W]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                               plan.activation_memory_config())
        shard.update_tensor_topology(x.tensor_topology())
    F.run([x, *ones, out, *([] if shard is None else [shard])], rust.chosen(x, ones, out, shard, plan.cores if plan else CORES))
    return shard
