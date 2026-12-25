# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N32 check (simulator or card): the fused GDP prefill (tt/fused/gdp_prefill.run) of n real tokens padded to a fixed
row form of F rows (`real=n`) against the unpadded call on the same n tokens: the out rows < n, the final state S and
the next conv window must be bitwise equal; the pad rows' out must be finite (0). The pad rows of P / db hold NaN /
inf garbage (they must never be read). Random stub weights, random starting state / window.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n32_gdp_form_check.py \
        --cases 40:64 33:96 64:128 --span 64
"""

import argparse
import json
import sys
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="*", default=["40:64"], help="n:F (real tokens : form rows)")
    ap.add_argument("--span", type=int, default=2048)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clean-pad", action="store_true", help="pad rows finite (random) instead of non-finite garbage")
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
    res = {"heads": H, "span": a.span, "runs": []}
    ok_all = True
    try:
        for case in a.cases:
            n, F = (int(x) for x in case.split(":"))
            S_h = rnd(1, H, dk, dv, scale=0.05)
            win_h = rnd(1, 1, 3, C).bfloat16()
            P_h = rnd(F, C + H * dv).bfloat16()
            db_h = torch.zeros(F, 64)
            db_h[:, : H + nh * H] = rnd(F, H + nh * H)
            db_h = db_h.bfloat16()
            if not a.clean_pad:
                junk = torch.tensor([float("nan"), float("inf"), float("-inf"), 3.0e38])
                P_h[n:] = junk[torch.arange((F - n) * P_h.shape[1]) % 4].reshape(F - n, -1).bfloat16()
                db_h[n:] = junk[torch.arange((F - n) * 64) % 4].reshape(F - n, 64).bfloat16()
            # else: the pad rows keep finite random values (as the projections of pad tokens are)

            def arm(rows, real):
                S = dev(S_h, ttnn.float32)
                win = dev(win_h, ttnn.bfloat16)
                Pd = dev(P_h[:rows].reshape(1, 1, rows, -1), ttnn.bfloat16)
                dbd = dev(db_h[:rows].reshape(1, 1, rows, 64), ttnn.bfloat16)
                t0 = time.time()
                out = gdp_prefill.run(Pd, dbd, win, taps, gc_d, onw_d, S, heads=H, span=a.span, real=real)
                ttnn.synchronize_device(mesh)
                return host(out).reshape(rows, H * dv), host(S), host(win), time.time() - t0

            b_out, b_S, b_win, b_s = arm(n, None)
            f_out, f_S, f_win, f_s = arm(F, n)
            r = {"n": n, "F": F, "base_s": round(b_s, 1), "form_s": round(f_s, 1),
                 "out_bitwise": bool(torch.equal(b_out, f_out[:n])), "S_bitwise": bool(torch.equal(b_S, f_S)),
                 "win_bitwise": bool(torch.equal(b_win, f_win)), "pad_out_finite": bool(torch.isfinite(f_out[n:]).all()),
                 "pad_out_maxabs": float(f_out[n:].abs().max()) if F > n else 0.0,
                 "out_maxdiff": float((b_out - f_out[:n]).abs().max()), "S_maxdiff": float((b_S - f_S).abs().max())}
            r["ok"] = r["out_bitwise"] and r["S_bitwise"] and r["win_bitwise"] and r["pad_out_finite"]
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
