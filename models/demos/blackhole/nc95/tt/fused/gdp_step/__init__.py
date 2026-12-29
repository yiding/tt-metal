# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 fused GDP decode / verify step (N5a): one program per GDP layer call with 1..8 rows.

Inputs (per card, H heads, C = H*(128 + 3*128 + 3*64) conv channels):
  P      bf16 [1, 1, rows, C + 64H]   the qkv | z projection (ops.linear output)
  db     bf16 [1, 1, rows, 32*dbt]    decay (H) | beta (3H) logits
  win    bf16 [1, 1, 3, C]            conv window (rows 0..2 = the last three conv inputs), updated in place
  taps   bf16 [1, 1, 32, 128H]        depthwise conv taps in the cores' order (own_taps): two tiles for each core, which reads no others
  gc     fp32 [1, 1, 32, 64]          tile 0: dt_bias at the decay columns (rows replicated), tile 1: -exp(A_log)
  o_norm fp32 [1, 1, 1, 64H]
  S      fp32 [1, H, 128, 64]         state S^T (dk rows, dv columns), updated in place
Outputs: out bf16 [1, 1, rows, 64H] (the gated RMS norm, wo's input); with `snap` / `hist` (a verify): snap fp32
[R >= rows, H, 128, 64] (state after each row) and hist bf16 [1, 1, R + 3, C] (rows 0..rows+2 = window | rows).
One value head per two cores (N19), one dv tile each; each half makes half of the head's q and k and gives them to the other (N47). The
kernel is in safe Rust (rust.py, kernels/step.rs; stages.rs has the math).
"""

from __future__ import annotations

import torch

import ttnn

from models.demos.blackhole.nc95.tt.fused.gdp_step import rust
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

BF16 = ttnn.bfloat16
MAX_ROWS = 8


def cores_for(heads: int, grid=None):
    """core of program slot h (a lane's 24 slots: head by head, both halves): 8 wide while that fits the grid's rows (N13; up to 3 lanes of 12
    heads, 72 cores on 9 rows). Four lanes are four rectangles, slots column by column: lanes 0 to 2 as 8 x 3 from row 1 on, lane 3 in columns 8 to
    10. tt-metal sends the kernels (67 KB) once per rectangle, and row by row over the full width lane 1 to 3 have three each. Any other number
    lies over the full width. grid: the compute grid (x, y); None = the 8-wide layout unchecked."""
    w = 8
    if grid is not None:
        gx, gy = int(grid.x), int(grid.y)
        assert heads <= gx * gy, f"gdp_step: {heads} cores > the {gx} x {gy} grid"
        if -(-heads // 8) > gy:
            if heads == 96 and gx >= 11 and gy >= 10:
                return [ttnn.CoreCoord(h // 3, 1 + 3 * lane + h % 3) for lane in range(3) for h in range(24)] + [ttnn.CoreCoord(8 + h // 8, 1 + h % 8) for h in range(24)]
            w = gx
    return [ttnn.CoreCoord(h % w, h // w) for h in range(heads)]


def own_columns(heads: int, head: int, half: int) -> list[int]:
    """the 11 columns of tiles that a core convolves, in the kernel's order (`column` in step.rs)"""
    qk = [head * 4 + i // 2 if (g := 2 * half + i % 2) == 0 else heads * 4 + head * 12 + (g - 1) * 4 + i // 2 for i in range(8)]
    return qk + [heads * 16 + head * 6 + i * 2 + half for i in range(3)]


def own_taps(taps, heads: int):
    """The taps [.., 4, C] (torch) as run wants them, [.., 32, 128 * heads]: row 4 i + t of a core's two tiles, one below the other, is tap t of its tile i, and
    the rest is 0. In four tensors a core's 44 rows were 88 reads from DRAM, more time than all its other inputs took."""
    x = taps.reshape(*taps.shape[:-1], -1, 32)  # [.., 4, column, 32]
    out = torch.zeros(*taps.shape[:-2], 32, heads * 4, 32, dtype=taps.dtype)
    for h in range(heads):
        for d in range(2):
            for row, (c, t) in enumerate((c, t) for c in own_columns(heads, h, d) for t in range(4)):
                out[..., row % 32, (h * 2 + d) * 2 + row // 32, :] = x[..., t, c, :]
    return out.reshape(*out.shape[:-2], -1)


def _lanes(x):
    return list(x) if isinstance(x, (list, tuple)) else [x]


def run(P, db, win, taps, gc, o_norm, S, *, heads: int, rows: int, snap=None, hist=None, out=None, shard=None,
        fold=None):
    """One fused GDP step over `rows` rows; returns out. `snap` and `hist` together make it a verify.

    N13 lanes mode: win, S (and snap, hist) given as lists of B per-lane states; P / db then hold B x rows rows
    (lane-major: lane l = rows l*rows..), lane l's heads run on their own cores (B x heads cores) against lane l's
    state and write output rows l*rows.. . Per lane the arithmetic is the B=1 program's on the same rows (bitwise).

    shard (N29): an L1 width-sharded memory config (wo's DRAM-sharded activation layout): the output tiles are also
    written there; returns (out, shard tensor).

    fold (N29, verify only): (abuf, words): the commit of the previous verify folded into this one. Lane l's accepted
    row is abuf word words[l] (tt/fused/spec_ctl); when it is < rows - 1 the state is read from snapshot a and the
    window from history rows a+1..a+3 (what gdp_commit would have written first; the history is the previous verify's,
    same rows). Exact."""
    mesh = P.device()
    wins, Ss = _lanes(win), _lanes(S)
    B = len(wins)
    assert 1 <= rows <= MAX_ROWS and len(Ss) == B
    assert B == 1 or B * rows <= 16, (B, rows)  # lanes' rows inside the top faces
    verify = snap is not None
    assert (hist is not None) == verify
    snaps, hists = (_lanes(snap), _lanes(hist)) if verify else (Ss, wins)
    if fold is not None:
        assert verify and len(fold[1]) == B, (verify, fold)
        for sn, hi in zip(snaps, hists):
            assert int(tuple(sn.shape)[0]) == rows and int(tuple(hi.shape)[-2]) == rows + 3, (sn.shape, hi.shape, rows)
    assert len(snaps) == B and len(hists) == B
    H, dv = heads, 64
    assert int(tuple(P.shape)[-2]) == B * rows, (P.shape, B, rows)
    if out is None:
        out = fp.allocate([1, 1, B * rows, H * dv], BF16, ttnn.TILE_LAYOUT, mesh)
    sht = None
    if shard is not None:
        from models.demos.blackhole.nc95.tt.fused import resid as _r

        spec = shard.shard_spec
        sw = int(spec.shape[1])
        assert shard.memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED and int(spec.shape[0]) == 32 and sw % 32 == 0
        scs = [c for rg in spec.grid.ranges() for c in _r._range_cores(rg)]
        assert len(scs) * sw == H * 64, (len(scs), sw, H)
        sht = fp.allocate([1, 1, B * rows, H * 64], BF16, ttnn.TILE_LAYOUT, mesh, shard)
    cores = cores_for(B * H * 2, mesh.compute_with_storage_grid_size())
    desc = rust.program(P, db, wins, taps, gc, o_norm, Ss, heads=H, rows=rows, snaps=snaps, hists=hists, out=out, shard=sht, fold=fold,
                        verify=verify, cores=cores, mesh=mesh)
    io = [P, db, *wins, taps, gc, o_norm, *Ss] + ([*snaps, *hists] if verify else []) + ([fold[0]] if fold is not None else []) + [out] + ([sht] if sht is not None else [])
    fp.run_program(io, desc)
    out.update_tensor_topology(P.tensor_topology())
    if sht is not None:
        sht.update_tensor_topology(P.tensor_topology())
        return out, sht
    return out
