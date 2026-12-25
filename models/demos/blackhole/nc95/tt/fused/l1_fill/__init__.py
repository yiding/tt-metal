# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""l1_fill (checks only, never on a serving path): every core's CB region start filled with a 32-bit pattern, so a
check can give the next program known L1 leftovers (non-finite bf16 by default: 0x7FC0 NaN | 0x7F80 +inf)."""

import ttnn

from models.demos.blackhole.nc95.tt import fused as F

FILL = F.kernel_source("l1_fill", "fill.cpp")


def fill(mesh, bytes_: int = 1 << 20, pattern: int = 0x7FC07F80, cores: int | None = None):
    """fill `bytes_` (multiple of 4 KB) of CB space on the first `cores` cores (all by default); returns nothing"""
    assert bytes_ % 4096 == 0, bytes_
    work = F.grid_cores(mesh, cores)
    crs = F.core_ranges(work, mesh)
    k = F.reader(FILL, crs, [], [(w.core, [bytes_, pattern]) for w in work])
    cbs = [F.cb(0, ttnn.uint32, 4096, bytes_ // 4096, crs)]
    dummy = [F.allocate([1, 1, 32, 32], ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh) for _ in range(2)]  # generic_op io
    F.run(dummy, F.program([k], cbs))
    for t in dummy:
        ttnn.deallocate(t)
