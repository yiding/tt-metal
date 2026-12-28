# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 greedy-head argmax (N6c item 3): the per-card [max logit, global argmax] pair of NC95Device.head_top1 as one
program (replaces max, eq, where, min and concat). Data-movement cores scan rows < T of their logit tile range
(ordered integer keys, first maximum), then core 0 merges the per-core rows in core order and writes the pair tile. Exact:
the maximum is one of the inputs and the index is the first one equal to it (-0 == +0), as the composed ops.

lg fp32 [1, 1, T, Vc] TILE (T <= 16), vocab_ar fp32 [1, 1, 1, Vc] (global index; only element 0 is read).
Returns fp32 [1, 1, T, 2]: column 0 the maximum, column 1 the global index.
"""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.nc95.tt.fused.head_argmax import rust
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

FP32 = ttnn.float32
CORES = int(os.environ.get("NC95_ARGMAX_CORES", "110"))  # all: not slower than fewer for any number of rows
MAX_ROWS = 16


def run(lg, vocab_ar, cores: int | None = None):
    mesh = lg.device()
    T = int(tuple(lg.shape)[-2])
    V = int(tuple(lg.shape)[-1])
    assert lg.dtype == FP32 and T <= MAX_ROWS and V % 32 == 0, (lg.dtype, T, V)
    G = V // 32
    grid = mesh.compute_with_storage_grid_size()
    N = min(cores or CORES, G, grid.x * grid.y)
    out = fp.allocate([1, 1, T, 2], FP32, ttnn.TILE_LAYOUT, mesh)
    fp.run_program([lg, vocab_ar, out], rust.program(lg, vocab_ar, out, N))
    out.update_tensor_topology(lg.tensor_topology())
    return out
