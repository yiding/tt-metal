# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""M-invariant matmul programs for prefill (N32 M-dependence fix).

With fp32 Dest and packer L1 accumulation (every nc95 compute config) a matmul's fp32 K association is set by
in0_block_w: Dest sums in0_block_w K tiles, the packer adds each block to the L1 partial. ttnn's automatic program
config for all-DRAM interleaved operands (matmul_program_config.cpp, create_simple_matmul_program_config) picks the
program from the output shape: 1D (in0_block_w = 2 if Kt is even, else 1) when height / width > 8 (integer ratio)
or a dim is <= 32, else 2D (in0_block_w = Kt / grid_x if Kt % grid_x == 0, else 1, then shrunk to fit L1). So the
same row gets different bits at different row counts M whenever the ratio crosses 8: a narrow-N linear (iwq, gate,
down) is 2D at 2048 rows and 1D at 8192, a wide one (sw1, wqkv) 1D at a 160-row form and 2D at 256, and the dense
DSA attention's score (N = Sp) and PV (K = Sp) matmuls change with the key width.

Fix (model side, no core change):
- prefill linears: the pinned in0_block_w of a (K, N) is the automatic one at PIN_M = 8192 rows (the prefill chunk),
  so 8192-row segments keep their bits and programs; at another M where the automatic in0_block_w differs we pass an
  explicit config of the automatic kind at that M with the pinned in0_block_w (1D vs 2D at equal in0_block_w is
  bitwise: no program splits K across cores);
- dense attention scores (q k^T, indexer q ik^T; K = head dim): always 1D mcast_in0, in0_block_w 2;
- dense attention PV (K = Sp): always 2D with in0_block_w 1, so the masked keys past the real ones (p = 0) add +0
  after every real key and any key padding gives the same bits.

`*_spec` are pure (no device): tests/test_mmcfg_no_device.py asserts in0_block_w does not depend on M.
`NC95_MM_PIN=0` = the automatic configs (the pre-fix programs).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

PIN = os.environ.get("NC95_MM_PIN", "1") != "0"
PIN_M = 8192  # the prefill chunk: linears keep the automatic program at this many rows
TILE = 32
NARROW_RATIO = 8
MAX_OUT_TILES = 64  # explicit configs: output block cap (fp32 interm + bf16/fp32 out stay well inside L1)


def _ceil(a: int, b: int) -> int:
    return -(-a // b)


def _pad(n: int) -> int:
    return _ceil(n, TILE) * TILE


def auto_kind(m: int, n: int) -> str:
    """ttnn's automatic program kind for all-DRAM interleaved [m, K] x [K, n] (padded dims): "1d_in0" (narrow, wide),
    "1d_in1" (narrow, tall) or "2d" (is_narrow_shape with all_dram: integer ratio > 8 or a dim <= 32)."""
    m, n = _pad(m), _pad(n)
    ratio = max(m, n) // min(m, n)
    if ratio > NARROW_RATIO or m <= TILE or n <= TILE:
        return "1d_in0" if n > m else "1d_in1"
    return "2d"


def kind_w(kind: str, kt: int, gx: int) -> int:
    """in0_block_w the automatic config gives a program kind (2D before its L1 shrink, which only shrinks w > 1)."""
    if kind == "2d":
        return kt // gx if kt % gx == 0 else 1
    return 2 if kt % 2 == 0 else 1


@dataclass(frozen=True)
class Spec:
    kind: str  # "1d_in0" | "1d_in1" | "2d"
    in0_block_w: int
    grid: tuple = (0, 0)
    per_core_M: int = 0
    per_core_N: int = 0
    out_block_h: int = 0
    out_block_w: int = 0
    out_subblock_h: int = 1
    out_subblock_w: int = 1
    auto: bool = False  # True: no config passed (the automatic one has this kind and in0_block_w)


def _divisor_le(n: int, cap: int) -> int:
    for d in range(min(n, cap), 0, -1):
        if n % d == 0:
            return d
    return 1


def _blocks(pm: int, pn: int):
    """Output block (divisors of the per-core block, <= MAX_OUT_TILES tiles) and a <= 4-tile subblock (fp32 Dest)."""
    bw = _divisor_le(pn, MAX_OUT_TILES)
    bh = _divisor_le(pm, max(1, MAX_OUT_TILES // bw))
    best = (1, 1)
    for h in range(1, 5):
        for w in range(1, 5):
            if h * w <= 4 and bh % h == 0 and bw % w == 0 and h * w > best[0] * best[1]:
                best = (h, w)
    return bh, bw, best[0], best[1]


def _explicit(kind: str, m: int, kt: int, nt: int, w: int, grid) -> Spec:
    gx, gy = grid
    mt = _ceil(m, TILE)
    if kind == "1d_in1":
        pm, pn = _ceil(_ceil(m, gx * gy), TILE), nt
    elif kind == "1d_in0":
        pm, pn = mt, _ceil(_ceil(nt * TILE, gx * gy), TILE)
    else:
        pm, pn = _ceil(mt, gy), _ceil(nt, gx)
    bh, bw, sh, sw = _blocks(pm, pn)
    return Spec(kind, w, (gx, gy), pm, pn, bh, bw, sh, sw)


def linear_spec(m: int, k: int, n: int, grid) -> Spec:
    """Prefill linear [m, k] x [k, n]: in0_block_w is the automatic one at PIN_M rows; the program kind stays the
    automatic one at m (an explicit config of that kind with the pinned in0_block_w where the automatic w differs)."""
    gx, _ = grid
    kt, nt = _ceil(k, TILE), _ceil(n, TILE)
    w = kind_w(auto_kind(PIN_M, n), kt, gx)
    kind = auto_kind(m, n)
    if kind_w(kind, kt, gx) == w:
        return Spec(kind, w, auto=True)
    return _explicit(kind, m, kt, nt, w, grid)


def score_spec(c: int, hd: int, sp: int, grid) -> Spec:
    """Dense attention scores [B, c, hd] x [hd, sp] (in1 broadcast): 1D mcast_in0, in0_block_w 2 (hd tiles even)."""
    kt, nt = _ceil(hd, TILE), _ceil(sp, TILE)
    w = 2 if kt % 2 == 0 else 1
    return _explicit("1d_in0", c, kt, nt, w, grid)


def pv_spec(b: int, c: int, sp: int, hd: int, grid) -> Spec:
    """Dense attention PV [B, c, sp] x [sp, hd] (V broadcast): 2D, in0_block_w 1. The batches fold into M (attn_mm's
    layout): each grid row takes ceil(B / grid_y) whole batches (one at TP2: 8 heads), one core per output column tile.
    The config does not depend on sp."""
    gx, gy = grid
    mt, nt = _ceil(c, TILE), _ceil(hd, TILE)
    assert nt <= gx, ("pv_spec: more column tiles than the grid", nt, grid)
    per = _ceil(b, gy)  # batches per grid row
    pm = per * mt
    bh, bw, sh, sw = _blocks(pm, 1)
    return Spec("2d", 1, (nt, _ceil(b, per)), pm, 1, bh, bw, sh, sw)


# ------------------------------------------------------------------------------------------------ device side
def to_config(s: Spec):
    if s.auto:
        return None
    import ttnn

    common = dict(compute_with_storage_grid_size=ttnn.CoreCoord(*s.grid), in0_block_w=s.in0_block_w,
                  out_subblock_h=s.out_subblock_h, out_subblock_w=s.out_subblock_w, out_block_h=s.out_block_h,
                  out_block_w=s.out_block_w, per_core_M=s.per_core_M, per_core_N=s.per_core_N, fused_activation=None)
    if s.kind == "2d":
        return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(transpose_mcast=False, **common)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(fuse_batch=False, mcast_in0=s.kind == "1d_in0", **common)


def _grid(t):
    g = t.device().compute_with_storage_grid_size()
    return (int(g.x), int(g.y))


def linear_config(x, w):
    """Program config for a prefill linear x [.., m, k] @ w [k, n] (None: the automatic one is already pinned)."""
    if not PIN:
        return None
    xs, ws = tuple(x.padded_shape), tuple(w.padded_shape)
    m = 1
    for d in xs[:-1]:
        m *= int(d)
    return to_config(linear_spec(m, int(xs[-1]), int(ws[-1]), _grid(x)))


def score_config(q, keys_len: int):
    """q [1, B, c, hd] @ keys^T (keys [1, 1, keys_len, hd], transpose_b)."""
    if not PIN:
        return None
    qs = tuple(q.padded_shape)
    return to_config(score_spec(int(qs[-2]), int(qs[-1]), keys_len, _grid(q)))


def pv_config(p, v):
    """p [1, B, c, sp] @ v [1, 1, sp, hd]."""
    if not PIN:
        return None
    ps, vs = tuple(p.padded_shape), tuple(v.padded_shape)
    return to_config(pv_spec(int(ps[1]), int(ps[-2]), int(ps[-1]), int(vs[-1]), _grid(p)))
