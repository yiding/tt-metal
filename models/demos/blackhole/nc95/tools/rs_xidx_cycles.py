# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Simulator cycles of one experts_idx call: N cached calls with nothing else in between. The simulator prints its clock
at exit ("[cycles] seconds"), so (clock at --calls 21 - clock at --calls 1) / 20 is one call. Its DRAM answers at once:
this shows the processors' work and waits on each other, not the reads.  rs_xidx_cycles.py ROWS GROUPS RUST CALLS"""

import random
import sys

import torch

from models.demos.blackhole.nc95.tools.xi1_sweep_check import H, K, L, case_ids

rows, groups, rust, calls = map(int, sys.argv[1:5])
from models.demos.blackhole.nc95.tt import runtime as R  # noqa: E402

mesh = R.open_mesh(1)
import ttnn  # noqa: E402

from models.demos.blackhole.nc95.tt.fused import experts_idx  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import xlayout as XL  # noqa: E402

kw = dict(device=mesh, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
w1 = ttnn.rand([1, 64, L, H], dtype=ttnn.bfloat4_b, seed=1, **kw)
w2 = ttnn.rand([1, 64, H, L], dtype=ttnn.bfloat4_b, seed=2, **kw)
w1, w2 = XL.Banked(*XL.relayout(w1, 1, 1, 0)), XL.Banked(*XL.relayout(w2, 1, experts_idx.Q, 0))
ids, ws = case_ids(rows, groups, "miss", 64, random.Random(0))
lat = ttnn.from_torch(torch.randn(1, 1, rows, L), dtype=ttnn.bfloat16, **kw)
ids = ttnn.from_torch(ids.view(1, 1, 1, -1), dtype=ttnn.uint16, device=mesh, layout=ttnn.ROW_MAJOR_LAYOUT)
ws = ttnn.from_torch(ws.view(1, 1, -1, 1), dtype=ttnn.float32, **kw)
for _ in range(calls):
    o = experts_idx.run(lat, ids, ws, w1, w2, K, 16.0, rows_out=True, rust=bool(rust))
    ttnn.synchronize_device(mesh)
    ttnn.deallocate(o)
R.close_mesh(mesh)
