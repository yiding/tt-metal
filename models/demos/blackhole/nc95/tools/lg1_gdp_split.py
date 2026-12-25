# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""LG1 check (simulator or card): is the fused GDP prefill's result independent of where a continuation starts?
Random stub weights / state as tools/n34_gdp_front_check.py; N tokens from (S0, W0):

  cold    one call over the N tokens
  split a two calls, [0, a) then [a, N) from the first call's state (a tile-aligned continuation, front 0)

Reports per a: out rows [a, N) and the final state S: bitwise or max |diff| (relative to scale). The nc95 replay
(post3b) shows continuations bitwise exactly when the start is a multiple of 64.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/lg1_gdp_split.py \
        --n 256 --splits 32 64 96 128 160 192

(the N34 docstring this file started from follows)
N34 check (simulator or card): the fused GDP prefill with `front` rows (a continuation from a position off the
tile grid). Random stub weights, a random state S0 / window W0 and f + n tokens (P / db rows):

  cold   one call over the f + n tokens from (S0, W0)                                   (the cold prefill)
  split  a call over the first f tokens, then a call over the n tokens from its state   (a continuation that could
                                                                                          restart the tile grid)
  front  the same first call, then ONE call of F rows: rows < f garbage (NaN / inf: they must never be read),
         rows f..f+n-1 the n tokens, the rest pad (real = f + n, front = f)             (the N34 continuation)

front vs split: the same tokens on the same state, only the chunk position of the rows differs (identity rows ahead
in the chunk); not bitwise (chunk algebra), compared by max |diff| against split vs cold (the inherent split
difference); the next conv window must be bitwise equal (a copy of inputs); front rows' out finite.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n34_gdp_front_check.py \\
        --cases 1:20:64 3:40:64 5:59:64 30:34:64 31:33:64 17:100:128 --span 64
"""

import argparse
import json
import sys
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--splits", nargs="*", type=int, default=[32, 64, 96, 128, 160, 192])
    ap.add_argument("--span", type=int, default=2048)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import gdp_prefill

    H, dk, dv, nh = a.heads, 128, 64, 3
    C = H * (dk + nh * dk + nh * dv)
    g = torch.Generator().manual_seed(a.seed)
    rnd = lambda *s, scale=1.0: torch.randn(*s, generator=g) * scale  # noqa: E731

    def dev(x, dtype):
        return ttnn.from_torch(x.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def host(x):
        return ttnn.to_torch(x).float()

    taps_h = rnd(4, C, scale=0.4).bfloat16()
    dt = rnd(H, scale=0.5).bfloat16().float()
    negA = -torch.exp(rnd(H, scale=0.5))
    onw = (1 + rnd(H * dv, scale=0.1)).bfloat16().float()
    gc = torch.zeros(1, 1, 32, 64)
    gc[0, 0, :, :H] = dt
    gc[0, 0, :, 32 : 32 + H] = negA
    taps = [dev(taps_h[j].reshape(1, 1, 1, C), ttnn.bfloat16) for j in range(4)]
    gc_d = dev(gc, ttnn.float32)
    onw_d = dev(onw.reshape(1, 1, 1, H * dv), ttnn.float32)
    N = a.n
    S0 = rnd(1, H, dk, dv, scale=0.05)
    W0 = rnd(1, 1, 3, C).bfloat16()
    Pt = rnd(N, C + H * dv).bfloat16()
    dbt = torch.zeros(N, 64)
    dbt[:, : H + nh * H] = rnd(N, H + nh * H)
    dbt = dbt.bfloat16()
    res = {"heads": H, "span": a.span, "n": N, "runs": []}

    def call(S, win, P_h, db_h):
        rows = P_h.shape[0]
        Pd = dev(P_h.reshape(1, 1, rows, -1), ttnn.bfloat16)
        dbd = dev(db_h.reshape(1, 1, rows, 64), ttnn.bfloat16)
        out = gdp_prefill.run(Pd, dbd, win, taps, gc_d, onw_d, S, heads=H, span=a.span)
        return host(out).reshape(rows, H * dv)

    def state():
        return dev(S0, ttnn.float32), dev(W0, ttnn.bfloat16)

    try:
        S, W = state()
        c_out = call(S, W, Pt, dbt)
        c_S = host(S)
        for sp in a.splits:
            t0 = time.time()
            S, W = state()
            o1 = call(S, W, Pt[:sp], dbt[:sp])
            S1 = host(S)
            o2 = call(S, W, Pt[sp:], dbt[sp:])
            s_S = host(S)
            md = lambda x, y: float((x - y).abs().max())  # noqa: E731
            r = {"split": sp, "mod64": sp % 64, "s": round(time.time() - t0, 1),
                 "first_out_bitwise": bool(torch.equal(o1, c_out[:sp])),
                 "out_bitwise": bool(torch.equal(o2, c_out[sp:])), "S_bitwise": bool(torch.equal(s_S, c_S)),
                 "out_maxdiff": md(o2, c_out[sp:]), "out_rel": md(o2, c_out[sp:]) / float(c_out[sp:].abs().max()),
                 "S_maxdiff": md(s_S, c_S), "S_rel": md(s_S, c_S) / float(c_S.abs().max()),
                 "first_diff_row": (None if torch.equal(o2, c_out[sp:]) else
                                    sp + int((o2 != c_out[sp:]).any(-1).nonzero()[0]))}
            print(json.dumps(r), flush=True)
            res["runs"].append(r)
    finally:
        R.close_mesh(mesh)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
