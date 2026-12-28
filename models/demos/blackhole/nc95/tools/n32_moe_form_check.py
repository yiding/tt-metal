# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N32 check (simulator or card): moe_grouped.routed on a fixed row form of F rows with n real rows (`real=n`) against
the unpadded call on the n rows: real rows bitwise, pad rows exactly 0. The pad rows route to owned experts (expert 0
and others) with nonzero weights, so a pad row that leaked into the dispatch would change the expert buckets / passes
and show up as nonzero pad output. Few local experts keep the simulator affordable.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n32_moe_form_check.py \
        --cases 40:64 33:96
"""

import argparse
import json
import sys
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="*", default=["40:64"], help="n:F")
    ap.add_argument("--experts", type=int, default=32, help="a multiple of 32")
    ap.add_argument("--owned", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    import ttnn
    from models.demos.blackhole.nc95.tt.fused import experts_idx as XI, moe_grouped as MG, xlayout as XL

    E, K = a.experts, MG.TOP_K
    mesh = R.open_mesh(1)
    res = {"runs": []}
    ok_all = True
    try:
        dev = lambda x, dt, lay: ttnn.from_torch(x, dtype=dt, layout=lay, device=mesh)  # noqa: E731
        g = torch.Generator().manual_seed(a.seed)
        w1 = torch.randn(1, E, MG.LATENT, MG.HIDDEN, generator=g) * 0.05
        w2 = torch.randn(1, E, MG.HIDDEN, MG.LATENT, generator=g) * 0.05
        d_w1 = XL.Banked(*XL.relayout(dev(w1, ttnn.bfloat4_b, ttnn.TILE_LAYOUT), 1, 1, 0))
        d_w2 = XL.Banked(*XL.relayout(dev(w2, ttnn.bfloat4_b, ttnn.TILE_LAYOUT), 1, XI.Q, 0))
        owner = torch.zeros(1, 512, dtype=torch.int32)
        owner[0, :E] = 1
        d_owner = dev(owner, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT)
        for case in a.cases:
            n, F = (int(x) for x in case.split(":"))
            lat = (torch.randn(F, MG.LATENT, generator=g) * 2.0).bfloat16()
            idx = torch.zeros(F, K, dtype=torch.int64)
            for t in range(F):
                own = [0] + (1 + torch.randperm(E - 1, generator=g)[: a.owned - 1]).tolist()
                rest = (E + torch.randperm(512 - E, generator=g)[: K - len(own)]).tolist()
                idx[t] = torch.tensor(own + rest)[torch.randperm(K, generator=g)]
            rl = torch.zeros(F, E)
            for t in range(F):
                for j in range(K):
                    e = int(idx[t, j])
                    if e < E:
                        rl[t, e] = float(torch.rand(1, generator=g)) * 0.5 + 0.05

            def arm(rows, real):
                d_lat = dev(lat[:rows].reshape(1, 1, rows, -1).contiguous(), ttnn.bfloat16, ttnn.TILE_LAYOUT)
                d_idx = dev(idx[:rows].reshape(1, 1, rows, K).to(torch.int32).contiguous(), ttnn.uint16, ttnn.TILE_LAYOUT)
                d_rl = dev(rl[:rows].reshape(1, 1, rows, E).contiguous(), ttnn.float32, ttnn.TILE_LAYOUT)
                t0 = time.time()
                o = MG.routed(d_lat, d_idx, d_rl, d_owner, d_w1, d_w2, clamp=16.0, real=real)
                return ttnn.to_torch(o).float().view(rows, -1), time.time() - t0

            b, bs = arm(n, None)
            f, fs = arm(F, n)
            r = {"n": n, "F": F, "base_s": round(bs, 1), "form_s": round(fs, 1),
                 "real_bitwise": bool(torch.equal(b, f[:n])), "pad_zero": bool((f[n:] == 0).all()),
                 "maxdiff": float((b - f[:n]).abs().max())}
            r["ok"] = r["real_bitwise"] and r["pad_zero"]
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
