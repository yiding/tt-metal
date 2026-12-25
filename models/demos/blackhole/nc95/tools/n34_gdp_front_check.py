# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N34 check (simulator or card): the fused GDP prefill with `front` rows (a continuation from a position off the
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
    ap.add_argument("--cases", nargs="*", default=["5:40:64"], help="f:n:F (front rows : real tokens : form rows)")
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
    junk = torch.tensor([float("nan"), float("inf"), float("-inf"), 3.0e38])
    res = {"heads": H, "span": a.span, "runs": []}
    ok_all = True
    try:
        for case in a.cases:
            f, n, F = (int(x) for x in case.split(":"))
            assert 0 < f < 32 and f + n <= F
            S0 = rnd(1, H, dk, dv, scale=0.05)
            W0 = rnd(1, 1, 3, C).bfloat16()
            Pt = rnd(f + n, C + H * dv).bfloat16()
            dbt = torch.zeros(f + n, 64)
            dbt[:, : H + nh * H] = rnd(f + n, H + nh * H)
            dbt = dbt.bfloat16()

            def call(S, win, P_h, db_h, **kw):
                rows = P_h.shape[0]
                Pd = dev(P_h.reshape(1, 1, rows, -1), ttnn.bfloat16)
                dbd = dev(db_h.reshape(1, 1, rows, 64), ttnn.bfloat16)
                out = gdp_prefill.run(Pd, dbd, win, taps, gc_d, onw_d, S, heads=H, span=a.span, **kw)
                return host(out).reshape(rows, H * dv)

            def state():
                return dev(S0, ttnn.float32), dev(W0, ttnn.bfloat16)

            t0 = time.time()
            S, W = state()
            c_out = call(S, W, Pt, dbt)
            c_S, c_W = host(S), host(W)
            S, W = state()
            call(S, W, Pt[:f], dbt[:f])
            s_out = call(S, W, Pt[f:], dbt[f:])
            s_S, s_W = host(S), host(W)
            S, W = state()
            call(S, W, Pt[:f], dbt[:f])
            Pf = torch.empty(F, C + H * dv).bfloat16()
            dbf = torch.zeros(F, 64).bfloat16()
            # front rows: garbage (NaN / inf) in the conv columns (q | k | v) and the gate logits, which the kernels
            # must never read; their z (the gated norm's gate) is a finite pad-token projection, so out = 0 there
            Pf[:f] = junk[torch.arange(f * Pf.shape[1]) % 4].reshape(f, -1).bfloat16()
            Pf[:f, C:] = rnd(f, H * dv).bfloat16()
            dbf[:f] = junk[torch.arange(f * 64) % 4].reshape(f, 64).bfloat16()
            Pf[f : f + n], dbf[f : f + n] = Pt[f:], dbt[f:]
            Pf[f + n :] = rnd(F - f - n, C + H * dv).bfloat16()  # pad rows (finite: pad-token projections)
            f_out = call(S, W, Pf, dbf, real=f + n, front=f)
            f_S, f_W = host(S), host(W)
            dt_s = time.time() - t0
            md = lambda x, y: float((x - y).abs().max())  # noqa: E731
            r = {"f": f, "n": n, "F": F, "s": round(dt_s, 1),
                 "front_out_finite": bool(torch.isfinite(f_out).all()),
                 "front_rows_out_maxabs": float(f_out[:f].abs().max()),
                 "win_front_eq_split": bool(torch.equal(f_W, s_W)), "win_split_eq_cold": bool(torch.equal(s_W, c_W)),
                 "out_front_vs_split": md(f_out[f : f + n], s_out), "out_split_vs_cold": md(s_out, c_out[f:]),
                 "out_front_vs_cold": md(f_out[f : f + n], c_out[f:]), "S_front_vs_cold": md(f_S, c_S),
                 "S_front_vs_split": md(f_S, s_S), "S_split_vs_cold": md(s_S, c_S),
                 "out_scale": float(s_out.abs().max()), "S_scale": float(s_S.abs().max())}
            # the front arm must be as close to split as split is to cold (x4 slack), or bitwise
            tol_o = max(4 * r["out_split_vs_cold"], 1e-6 * r["out_scale"])
            tol_s = max(4 * r["S_split_vs_cold"], 1e-6 * r["S_scale"])
            r["ok"] = (r["front_out_finite"] and r["front_rows_out_maxabs"] == 0.0 and r["win_front_eq_split"]
                       and r["out_front_vs_split"] <= tol_o and r["S_front_vs_split"] <= tol_s)
            ok_all &= r["ok"]
            print(json.dumps(r), flush=True)
            res["runs"].append(r)
    finally:
        R.close_mesh(mesh)
    res["ok"] = ok_all
    print("ALL OK" if ok_all else "FAIL", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
