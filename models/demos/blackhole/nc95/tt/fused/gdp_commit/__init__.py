# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 GDP commit (N11 item 6): GDPLayer.commit of every fused GDP state of a speculative step as ONE program
(state S <- snapshot a, conv window <- history rows a+1..a+3), replacing 4-6 slice / copy programs per layer.
Chunks of S tiles and of window column tiles are spread one per core. Exact (a copy).

states: the fused GDP states (dicts with S [1, H, dk, dv] fp32, snap [R, H, dk, dv] fp32, win [1, 1, 3, C] bf16,
hist [1, 1, R+3, C] bf16, all TILE DRAM); a: the accepted row (0 <= a < R), or (N13 lanes) a list with one accepted
row per state (each lane's states commit their own row in the same program).

N22 device row: with abuf (uint32 [1, 32] device buffer, tt/fused/spec_ctl) the program reads each state's row from
abuf word `a` (a = the lane index, int or list) and copies nothing when that row is R - 1 (all rows accepted: the
verify left that state), so the commit runs inside a trace without the host knowing the row.
"""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.nc95.tt.fused import resid, small_rust
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = "models/demos/blackhole/nc95/tt/fused/gdp_commit/kernels"
COPY = f"{KDIR}/copy.cpp"
WIN_SPLIT = int(os.environ.get("NC95_COMMIT_WIN_SPLIT", "2"))  # window chunks per layer (S is one chunk per layer)


def _tiles(t, elem):
    sh = tuple(t.padded_shape)
    n = 1
    for d in sh:
        n *= d
    return n // 1024


def run(states, a, abuf=None):
    mesh = states[0]["S"].device()
    tiles = []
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
        nS = _tiles(S, 4)
        assert _tiles(snap, 4) == R * nS
        tiles.append(nS)
        assert int(tuple(win.padded_shape)[-2]) == 32 and int(tuple(hist.padded_shape)[-2]) == 32
    io = [] if abuf is None else [abuf]
    for st in states:
        io += [st["snap"], st["hist"]]
    for st in states:
        io += [st["S"], st["win"]]
    if small_rust.select("commit", f"{len(states)} states" if len(states) > 36 else None):
        from models.demos.blackhole.nc95.tt.fused.gdp_commit import rust

        return fp.run_program(io, rust.program(states, aa, abuf))
    work = []
    for st, a, nS in zip(states, aa, tiles):
        S, win = st["S"], st["win"]
        work.append((0, st["snap"].buffer_address(), S.buffer_address(), 0, nS, nS, a))
        per, extra = divmod(int(tuple(win.padded_shape)[-1]) // 32, WIN_SPLIT)
        f = 0
        for i in range(WIN_SPLIT):
            n = per + (1 if i < extra else 0)
            work.append((1, st["hist"].buffer_address(), win.buffer_address(), f, n, nS, a))
            f += n
    grid = mesh.compute_with_storage_grid_size()
    assert len(work) <= grid.x * grid.y, (len(work), grid)
    cs = resid.cores_for(mesh, len(work))
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cs])
    ab = 0 if abuf is None else abuf.buffer_address()
    rt = [(c, [kind, src, dst, first, count, a, nS, ab, R]) for c, (kind, src, dst, first, count, nS, a) in zip(cs, work)]
    k = fp.reader_kernel(COPY, crs, [], rt)
    cbs = [fp.cb_descriptor(0, ttnn.float32, 4096, 4, crs)]
    return fp.run_program(io, fp.program_descriptor([k], cbs))
