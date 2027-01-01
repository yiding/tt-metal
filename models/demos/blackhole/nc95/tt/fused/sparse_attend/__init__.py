# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The attention of a decode step's rows, each over its own 2048 selected keys, in one program (kernels/attend.rs, safe Rust) for all streams:

    o = attend(q, idx, kvp, hq)                 # one stream
    o = attend_lanes(q, idxs, kvp, hq, calls)   # several, whose rows follow each other in q

o = softmax(q K^T / 16) V for the 8 heads of a card, with fp32 scores, an exact exponential and one rounding to bf16 at the end: the error against
float64 is that rounding's, 0.17 %. A row's bits follow from its query, its keys and their order; not from the other rows, the streams or the cores.
Prompts (dsa.prefill_select) use ttnn's sparse_sdpa.
"""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.nc95.tt import fused as F
from models.demos.blackhole.nc95.tt.fused.sparse_attend import rust

HD = 256
ROWS_MAX = 6  # of a call: of one tensor of ids
TOPK = 2048

# DSL1 (lanes step, paged pool): one attention program takes the step's lane-major rows, instead of a slice of q for each lane.
LANE_ROWS = os.environ.get("NC95_DSA_LANE_ROWS", "1") != "0"
MAX_CALLS = rust.CALLS
# DSL2: up to lanes_per_call(R) lanes share a tensor of ids (dsa_select's pool_rows makes one for each call, of at most ROWS_MAX rows). All calls of
# a step are one attention program.
LANE_PAIRS = os.environ.get("NC95_DSA_LANE_PAIRS", "1") != "0"


def lanes_per_call(R: int) -> int:
    return max(1, ROWS_MAX // R) if LANE_PAIRS else 1


def call_plan(B: int, R: int):
    """[(row0, rows, [lanes])]: consecutive lanes, lanes_per_call(R) per call."""
    g = lanes_per_call(R)
    return [(l0 * R, R * len(range(l0, min(B, l0 + g))), list(range(l0, min(B, l0 + g)))) for l0 in range(0, B, g)]


def _check_calls(calls, T: int):
    r = 0
    for row0, rows in calls:
        assert row0 == r and 1 <= rows <= ROWS_MAX, (calls, T)
        r += rows
    assert r == T <= 16 and 1 <= len(calls) <= MAX_CALLS, (calls, T)


def attend(q, idx, kvp, hq: int):
    """q bf16 TILE [1, 1, R, hq * 256]; idx uint32 RM [1, 1, R, 2048]: rows of kvp, and sentinels behind a row's last key; kvp bf16 RM
    [1, 1, Smax, 512] = [V | K]. Returns bf16 TILE [1, 1, R, hq * 256]; the tile's other rows are 0."""
    return attend_lanes(q, [idx], kvp, hq, [(0, int(tuple(q.shape)[-2]))])


def attend_lanes(q, idxs, kvp, hq: int, calls):
    """The rows of several calls: calls = [(row0, rows)], one after the other in q, and idxs[c] the ids of call c. All read the pool kvp."""
    mesh = q.device()
    sh = tuple(q.padded_shape)
    T = int(tuple(q.shape)[-2])
    assert q.dtype == ttnn.bfloat16 and q.layout == ttnn.TILE_LAYOUT and sh == (1, 1, 32, hq * HD), sh
    _check_calls(calls, T)
    assert [tuple(i.shape) for i in idxs] == [(1, 1, rows, TOPK) for _, rows in calls], ([tuple(i.shape) for i in idxs], calls)
    out = F.allocate((1, 1, T, hq * HD), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh)
    F.run([q, *idxs, kvp, out], rust.attend(q, idxs, kvp, out, [rows for _, rows in calls], hq))
    out.update_tensor_topology(q.tensor_topology())
    return out
