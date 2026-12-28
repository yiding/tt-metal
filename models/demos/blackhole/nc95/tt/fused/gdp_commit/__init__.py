# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 GDP commit (N11 item 6): GDPLayer.commit of every fused GDP state of a speculative step as ONE program
(state S <- snapshot a, conv window <- history rows a+1..a+3), replacing 4-6 slice / copy programs per layer.
Two cores per state. Exact (a copy).

states: the fused GDP states (dicts with S [1, H, dk, dv] fp32, snap [R, H, dk, dv] fp32, win [1, 1, 3, C] bf16,
hist [1, 1, R+3, C] bf16, all TILE DRAM); a: the accepted row (0 <= a < R), or (N13 lanes) a list with one accepted
row per state (each lane's states commit their own row in the same program).

N22 device row: with abuf (uint32 [1, 32] device buffer, tt/fused/spec_ctl) the program reads each state's row from
abuf word `a` (a = the lane index, int or list) and copies nothing when that row is R - 1 (all rows accepted: the
verify left that state), so the commit runs inside a trace without the host knowing the row.
"""

from __future__ import annotations

import ttnn

from models.demos.blackhole.nc95.tt.fused.gdp_commit import rust
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp


def _tiles(t):
    sh = tuple(t.padded_shape)
    n = 1
    for d in sh:
        n *= d
    return n // 1024


def run(states, a, abuf=None):
    aa = list(a) if isinstance(a, (list, tuple)) else [a] * len(states)
    assert len(aa) == len(states)
    for st, a in zip(states, aa):
        assert st.get("fused"), "gdp_commit: fused GDP states only"
        S, snap, win, hist = st["S"], st["snap"], st["win"], st["hist"]
        R = int(tuple(snap.shape)[0])
        assert (0 <= a < 32 if abuf is not None else 0 <= a < R) and int(tuple(hist.shape)[-2]) == R + 3 and R + 3 <= 16, (a, R, hist.shape)
        for t, dt in ((S, ttnn.float32), (snap, ttnn.float32), (win, ttnn.bfloat16), (hist, ttnn.bfloat16)):
            assert t.dtype == dt and t.layout == ttnn.TILE_LAYOUT, (t.dtype, t.layout)
            assert t.memory_config().buffer_type == ttnn.BufferType.DRAM and not t.is_sharded(), t.memory_config()
        assert _tiles(snap) == R * _tiles(S)
        assert int(tuple(win.padded_shape)[-2]) == 32 and int(tuple(hist.padded_shape)[-2]) == 32
    io = [] if abuf is None else [abuf]
    for st in states:
        io += [st["snap"], st["hist"]]
    for st in states:
        io += [st["S"], st["win"]]
    return fp.run_program(io, rust.program(states, aa, abuf))
