# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 N43: decode / verify sparse attention as one core op call per DSA layer (q38fn's decode form).

    o = attend(q, idx, kvp, hq)    # q_rows -> ttnn.transformer.sparse_sdpa (key splits) -> o_rows

`q_rows`: q bf16 TILE [1, 1, R, hq * 256] -> RM [1, 32, R, 512] = [0 | q_h] (heads >= hq zero); exact RISC copy.
`sparse_sdpa`: 32 query heads (the key-split programs need a multiple of 32), qk_start_dim 256 (q is zero over the
packed row's V half: those products are exact zeros), the R live rows, SPLITS key splits for every R (one summation
tree for a position whatever the pass's row count: the N24 rule), k_chunk 32, scale 1/16, HiFi4 fp32 DEST.
`o_rows`: the RM output [1, 32, R, 256] heads < hq -> bf16 TILE [1, 1, R, hq * 256] (tile rows >= R zero).

Not bitwise the composed chain (dsa.attend_selected): sparse_sdpa's softmax uses the approximate exp and bf16 score /
running-state tiles (~2% relative output error vs fp64 on the simulator, the chain ~0.25%; tools/n43_sdpa_probe).
This is the op nc95's prefill select path and q38fn's decode already run.
"""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.nc95.tt import fused as F
from models.demos.blackhole.nc95.tt.fused import small_rust

NAME = "sparse_attend"
HD = 256
HEADS = 32  # sparse_sdpa query heads (key-split programs: a multiple of 32)
# Key splits for every row count (N24 rule). ROWS_MAX x SPLITS must fit the grid (110 cores): 6 x 16 = 96.
SPLITS = int(os.environ.get("NC95_DSA_FUSED_SPLITS", "16"))
ROWS_MAX = 6
TOPK = 2048
_CK = {}


def _sdpa_ck(mesh):
    if "ck" not in _CK:
        _CK["ck"] = ttnn.init_device_compute_kernel_config(mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                           math_approx_mode=False, fp32_dest_acc_en=True,
                                                           packer_l1_acc=False)
    return _CK["ck"]


def splits_for(R: int, cores: int) -> int:
    """The key split count: SPLITS for every R (asserted to fit the grid: a capped count would change the tree)."""
    assert 1 <= R <= ROWS_MAX and R * SPLITS <= cores, (R, SPLITS, cores)
    return SPLITS


def _cores(n):
    return [ttnn.CoreCoord(i, 0) for i in range(n)]


def q_rows(q, hq: int):
    mesh = q.device()
    sh = tuple(q.padded_shape)
    R = int(tuple(q.shape)[-2])
    assert q.dtype == ttnn.bfloat16 and q.layout == ttnn.TILE_LAYOUT and sh[:3] == (1, 1, 32) and sh[3] == hq * HD, sh
    assert 1 <= R <= 16 and HEADS % hq == 0
    out = F.allocate((1, HEADS, R, 2 * HD), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh)
    if small_rust.select("attend"):
        from models.demos.blackhole.nc95.tt.fused.sparse_attend import rust

        F.run([q, out], rust.q_rows(q, [out], [R], hq))
        return out
    cores = _cores(hq)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])])
    named = {"rows": R, "heads": HEADS, "hq": hq, "nt": hq * 8, "cb": 0}
    wr = F.writer(F.kernel_source(NAME, "q_rows.cpp"), crs, F.accessor_args(q) + F.accessor_args(out),
                  [(c, [q.buffer_address(), out.buffer_address(), h]) for h, c in enumerate(cores)], named=named)
    nbytes = 8 * 2048 + 1024 + R * 1024 + 64
    F.run([q, out], F.program([wr], [F.cb(0, ttnn.bfloat16, nbytes, 1, crs)]))
    return out


def o_rows(o, hq: int):
    mesh = o.device()
    sh = tuple(o.padded_shape)
    R = sh[2]
    assert o.dtype == ttnn.bfloat16 and o.layout == ttnn.ROW_MAJOR_LAYOUT and sh[1] >= hq and sh[3] == HD, sh
    assert 1 <= R <= 16
    out = F.allocate((1, 1, R, hq * HD), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh)
    if small_rust.select("attend"):
        from models.demos.blackhole.nc95.tt.fused.sparse_attend import rust

        F.run([o, out], rust.o_rows([o], out, [R], hq))
        return out
    cores = _cores(hq)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])])
    wr = F.writer(F.kernel_source(NAME, "o_rows.cpp"), crs, F.accessor_args(o) + F.accessor_args(out),
                  [(c, [o.buffer_address(), out.buffer_address(), h]) for h, c in enumerate(cores)],
                  named={"rows": R, "cb": 0})
    nbytes = 8 * 2048 + R * 512 + 64
    F.run([o, out], F.program([wr], [F.cb(0, ttnn.bfloat16, nbytes, 1, crs)]))
    return out


def attend(q, idx, kvp, hq: int):
    """q bf16 TILE [1, 1, R, hq * 256]; idx uint32 RM [1, 1, R, 2048] (topk_large_indices: sentinel tail); kvp bf16 RM
    [1, 1, Smax, 512] = [V | K]. Returns bf16 TILE [1, 1, R, hq * 256]."""
    mesh = q.device()
    R = int(tuple(q.shape)[-2])
    assert tuple(idx.shape) == (1, 1, R, TOPK), (tuple(idx.shape), R)
    g = mesh.compute_with_storage_grid_size()
    qr = q_rows(q, hq)
    o = ttnn.transformer.sparse_sdpa(qr, kvp, idx, HD, kv_format=ttnn.transformer.SparseKVFormat.BF16,
                                     scale=HD**-0.5, k_chunk_size=32, compute_kernel_config=_sdpa_ck(mesh),
                                     num_key_splits=splits_for(R, int(g.x) * int(g.y)), qk_start_dim=HD)
    ttnn.deallocate(qr)
    out = o_rows(o, hq)
    ttnn.deallocate(o)
    out.update_tensor_topology(q.tensor_topology())
    return out


# DSL1 (lanes step, paged pool): the step's lane-major rows go to the attention calls by row offset, one q pack and one
# o unpack program for every call of the step, instead of per-lane slices of q, a q pack / o unpack per lane and the
# concat. Per call the same bytes as q_rows / o_rows on a slice (bitwise; tests: tools/dsl_lanes_check).
LANE_ROWS = os.environ.get("NC95_DSA_LANE_ROWS", "1") != "0"
# Runtime-arg slots for calls: always MAX_CALLS (unused slots zero), so every program of one compile has the same
# per-core arg count (generic_op's program hash does not see arg counts: inventory A13).
MAX_CALLS = 4
# DSL2: lanes share sparse_sdpa calls of up to lanes_per_call(R) lanes (q38fn DQ2-A, 86280c03): every row keeps SPLITS
# key splits (the B=1 tree), so a call holds at most ROWS_MAX rows (ROWS_MAX x SPLITS fits the grid). The ids of a
# shared call are the lanes' pool rows (one pool), translated straight into the call's id tensor.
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


def _call_args(tensors, calls):
    args = [v for t, (row0, rows) in zip(tensors, calls) for v in (t.buffer_address(), row0, rows)]
    return args + [0] * (3 * (MAX_CALLS - len(calls)))


def q_rows_lanes(q, hq: int, calls):
    """q bf16 TILE [1, 1, T, hq * 256] (lane-major step rows); calls = [(row0, rows)] covering rows 0..T-1 in order.
    Returns one sparse_sdpa query per call: bf16 ROW_MAJOR [1, HEADS, rows, 2 * HD] (q_rows of that row range)."""
    mesh = q.device()
    sh = tuple(q.padded_shape)
    T = int(tuple(q.shape)[-2])
    assert q.dtype == ttnn.bfloat16 and q.layout == ttnn.TILE_LAYOUT and sh[:3] == (1, 1, 32) and sh[3] == hq * HD, sh
    assert HEADS % hq == 0
    _check_calls(calls, T)
    outs = [F.allocate((1, HEADS, rows, 2 * HD), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh) for _, rows in calls]
    if small_rust.select("attend"):
        from models.demos.blackhole.nc95.tt.fused.sparse_attend import rust

        F.run([q] + outs, rust.q_rows(q, outs, [rows for _, rows in calls], hq))
        return outs
    cores = _cores(hq)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])])
    mr = max(rows for _, rows in calls)
    per_call = _call_args(outs, calls)
    wr = F.writer(F.kernel_source(NAME, "q_rows_lanes.cpp"), crs, F.accessor_args(q),
                  [(c, [q.buffer_address(), h, len(calls)] + per_call) for h, c in enumerate(cores)],
                  named={"heads": HEADS, "hq": hq, "max_rows": mr, "cb": 0})
    nbytes = 8 * 2048 + 1024 + mr * 1024 + 64
    F.run([q] + outs, F.program([wr], [F.cb(0, ttnn.bfloat16, nbytes, 1, crs)]))
    return outs


def o_rows_lanes(os_, hq: int, calls):
    """os_ = the calls' sparse_sdpa outputs bf16 ROW_MAJOR [1, >= hq, rows, HD]; calls = [(row0, rows)] in order.
    Returns bf16 TILE [1, 1, T, hq * HD] (T = the rows of all calls; tile rows >= T zero)."""
    mesh = os_[0].device()
    T = sum(rows for _, rows in calls)
    _check_calls(calls, T)
    for o, (_, rows) in zip(os_, calls):
        sh = tuple(o.padded_shape)
        assert o.dtype == ttnn.bfloat16 and o.layout == ttnn.ROW_MAJOR_LAYOUT and sh[1] >= hq and sh[2] == rows and sh[3] == HD, sh
        assert o.memory_config().buffer_type == ttnn.BufferType.DRAM and not o.is_sharded(), o.memory_config()
    out = F.allocate((1, 1, T, hq * HD), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh)
    if small_rust.select("attend"):
        from models.demos.blackhole.nc95.tt.fused.sparse_attend import rust

        F.run(list(os_) + [out], rust.o_rows(os_, out, [rows for _, rows in calls], hq))
        return out
    cores = _cores(hq)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])])
    per_call = _call_args(os_, calls)
    wr = F.writer(F.kernel_source(NAME, "o_rows_lanes.cpp"), crs, F.accessor_args(out),
                  [(c, [out.buffer_address(), h, len(calls)] + per_call) for h, c in enumerate(cores)],
                  named={"total_rows": T, "cb": 0})
    nbytes = 8 * 2048 + T * 512 + 64
    F.run(list(os_) + [out], F.program([wr], [F.cb(0, ttnn.bfloat16, nbytes, 1, crs)]))
    return out


def attend_lanes(q, idxs, kvp, hq: int, calls):
    """The attention of a lanes step: q bf16 TILE [1, 1, T, hq * 256] lane-major; calls = [(row0, rows)]; idxs[c] uint32
    RM [1, 1, rows_c, 2048] = call c's pool-row ids (one shared pool kvp). One q pack, one sparse_sdpa per call (SPLITS
    key splits for every row: the B=1 tree), one o unpack. Returns bf16 TILE [1, 1, T, hq * 256]; each row equals the
    B=1 `attend` of its lane."""
    mesh = q.device()
    g = mesh.compute_with_storage_grid_size()
    qrs = q_rows_lanes(q, hq, calls)
    os_ = []
    for qr, idx, (_, rows) in zip(qrs, idxs, calls):
        assert tuple(idx.shape) == (1, 1, rows, TOPK), (tuple(idx.shape), rows)
        os_.append(ttnn.transformer.sparse_sdpa(qr, kvp, idx, HD, kv_format=ttnn.transformer.SparseKVFormat.BF16,
                                                scale=HD**-0.5, k_chunk_size=32, compute_kernel_config=_sdpa_ck(mesh),
                                                num_key_splits=splits_for(rows, int(g.x) * int(g.y)), qk_start_dim=HD))
        ttnn.deallocate(qr)
    out = o_rows_lanes(os_, hq, calls)
    for o in os_:
        ttnn.deallocate(o)
    out.update_tensor_topology(q.tensor_topology())
    return out
