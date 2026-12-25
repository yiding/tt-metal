# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N30 1b: the DSA attention's PV matmul on more cores.

ttnn's default program for p @ V runs on 8 cores (one per output column tile), so each core loops every head row tile
over the whole key dimension:
    select path  p fp32 [1, R, Hq, 2048] x vg bf16 [1, R, 2048, 256]   (R row batches, one 32-row tile each)
    dense path   p fp32 [1, Hq, c, Sp]   x V bf16  [1, 1, Sp, 256]     (V broadcast: heads fold into M)
Only the dense path (key buckets <= 2048: short-context decode / verify rows) gets a config; the select path keeps the
default (see config()). `pv` gives every output tile its own core (per_core_M = per_core_N = 1) and never splits K, so each output tile is the
same K loop in the same order (fp32 Dest, fp32 partials) -- bitwise the default (tools/n30_pv_config_check.py).
`NC95_PV_CORES=0` = the default program.
"""

from __future__ import annotations

import os

import ttnn

PV_CORES = os.environ.get("NC95_PV_CORES", "1") != "0"
IN0_BLOCK_W = int(os.environ.get("NC95_PV_IN0_BLOCK_W", "2"))


def _dims(p, v):
    ps, vs = tuple(p.padded_shape), tuple(v.padded_shape)
    B = 1
    for d in ps[:-2]:
        B *= int(d)
    Bv = 1
    for d in vs[:-2]:
        Bv *= int(d)
    Mt, Kt, Nt = ps[-2] // 32, ps[-1] // 32, vs[-1] // 32
    return B, Bv, Mt, Kt, Nt


def config(p, v):
    """The program config for p @ v, or None (the default program)."""
    if not PV_CORES:
        return None
    B, Bv, Mt, Kt, Nt = _dims(p, v)
    grid = p.device().compute_with_storage_grid_size()
    kb = IN0_BLOCK_W if Kt % IN0_BLOCK_W == 0 else 1
    if Bv == 1 and B > 1:
        # broadcast V: the batches fold into M (B * Mt row tiles); a 2D grid of Nt columns x the row tiles
        rows = B * Mt
        if Nt > grid.x or rows > grid.y:
            return None
        return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=(Nt, rows), in0_block_w=kb, out_subblock_h=1, out_subblock_w=1,
            out_block_h=1, out_block_w=1, per_core_M=1, per_core_N=1, transpose_mcast=False, fused_activation=None)
    # batched V (the select path's per-row gathered keys): MatmulMultiCoreReuseProgramConfig needs per_core_N = N and
    # the multicast configs need a broadcast V, so no config splits it further without splitting K: the default stays
    return None


def describe(p, v):
    c = config(p, v)
    return None if c is None else str(c)


def pv(p, v, ck, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """p @ v in fp32 (the attention's PV), on one core per output tile when the shapes allow."""
    return ttnn.matmul(p, v, dtype=ttnn.float32, memory_config=memory_config, compute_kernel_config=ck,
                       program_config=config(p, v))
