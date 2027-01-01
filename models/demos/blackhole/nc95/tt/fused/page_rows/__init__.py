# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 N54: selected key ids -> pool rows through a lane's table row, in place (port of q38fn's translate_rows,
PER_ROW_TABLE: one table row per call here, the callers attend per lane). Data movement only: the ids keep their order,
sentinels stay, so the attention on the pool (sparse_attend in a step, sparse_sdpa in a prompt) equals the flat
calls bit for bit.

    translate(idx, pv)  # idx uint32 ROW_MAJOR [1, 1, R, K] (DRAM interleaved), pv = tt/paged.PageView
"""

from __future__ import annotations

import ttnn

from models.demos.blackhole.nc95.tt import fused as F
from models.demos.blackhole.nc95.tt.fused.page_rows import rust
from models.demos.blackhole.nc95.tt.fused.rust_toolchain import refuse


def translate(idx, pv, cores: int | None = None, out=None, out_row0: int = 0):
    """In place; returns idx. DSL2: out (uint32 ROW_MAJOR [1, 1, >= out_row0 + R, K], DRAM interleaved): the translated
    rows go to rows out_row0.. of out instead (idx unchanged); returns out. cores: fewer than all, for tests."""
    assert idx.dtype == ttnn.uint32 and idx.layout == ttnn.ROW_MAJOR_LAYOUT, (idx.dtype, idx.layout)
    assert idx.memory_config().buffer_type == ttnn.BufferType.DRAM and not idx.is_sharded(), idx.memory_config()
    R, K = int(tuple(idx.shape)[-2]), int(tuple(idx.shape)[-1])
    refuse("page_rows", rust.unsupported(k=K, width=pv.width))
    dst = idx if out is None else out
    if out is not None:
        assert out.dtype == ttnn.uint32 and out.layout == ttnn.ROW_MAJOR_LAYOUT and int(tuple(out.shape)[-1]) == K
        assert out.memory_config().buffer_type == ttnn.BufferType.DRAM and not out.is_sharded(), out.memory_config()
        assert 0 <= out_row0 and out_row0 + R <= int(tuple(out.shape)[-2]), (out_row0, R, tuple(out.shape))
    topo = idx.tensor_topology()
    F.run([pv.table, idx] + ([] if out is None else [out]), rust.program(idx, pv, dst, out_row0, cores))
    dst.update_tensor_topology(topo)  # generic_op may re-tag the output from an input (q38fn W14b bug 1)
    return dst
