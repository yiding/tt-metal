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
