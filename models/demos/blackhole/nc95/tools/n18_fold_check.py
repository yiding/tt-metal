# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N18 op check (one device; sim or card): the folded programs against the composed ops they replace, bitwise.
  - norm:  resid.norm of gathered parts [tp, 1, T, 768] vs resid.norm(ttnn.add(slice_0, slice_1))  (MoE latent)
  - write: resid.run(S, y=ZParts(g, z, 1/tp)) vs y = the parts with ttnn.add(g_c, ttnn.multiply(z, 1/tp))  (MoE tail)

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_DISABLE_SFPLOADMACRO=1 \\
        python models/demos/blackhole/nc95/tools/n18_fold_check.py --rows 1 3 6 --out x.json
"""

import argparse
import json
import sys

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3, 6])
    ap.add_argument("--parts", nargs="*", default=["norm", "write"])
    ap.add_argument("--tp", type=int, default=2, help="emulated card parts")
    ap.add_argument("--seed", type=int, default=18)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import resid

    g = torch.Generator().manual_seed(a.seed)
    L, D = 768, 3072
    DR = ttnn.DRAM_MEMORY_CONFIG
    res = {"args": vars(a), "runs": []}
    ok = True

    def dev(x, dtype=ttnn.float32):
        return ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DR)

    def host(t):
        return ttnn.to_torch(t).float()

    def eq(x, y):
        return bool(torch.equal(x, y))

    try:
        nw = resid.replicate_rows(1 + 0.1 * torch.randn(L, generator=g), mesh)
        for T in a.rows:
            r = {"rows": T}
            if "norm" in a.parts:
                parts = torch.randn(a.tp, 1, T, L, generator=g) * torch.exp(torch.randn(a.tp, 1, T, L, generator=g))
                gt = dev(parts)
                ref_in = dev(parts[0:1])
                for c in range(1, a.tp):
                    ref_in = ttnn.add(ref_in, dev(parts[c:c + 1]))
                ref = host(resid.norm(ref_in, nw))
                new = host(resid.norm(gt, nw))
                r["norm"] = eq(ref, new)
                ok &= r["norm"]
            if "write" in a.parts:
                S = torch.randn(1, 3, T, D, generator=g)
                p = torch.randn(a.tp, 1, T, D, generator=g) * torch.exp(torch.randn(a.tp, 1, T, D, generator=g))
                z = torch.randn(1, 1, T, D, generator=g) * 3
                ret, wr = (0.9, 1.0, 0.7), (0.3, 0.0, 1.1)
                nwd = resid.replicate_rows(1 + 0.1 * torch.randn(D, generator=g), mesh)
                f = (0.2, 0.5, 0.3)
                zt = dev(z)
                h = ttnn.multiply(zt, 1.0 / a.tp)
                yp = ttnn.concat([ttnn.add(dev(p[c:c + 1]), h) for c in range(a.tp)], dim=0)
                Sa, (oa,) = resid.run(dev(S), y=yp, ret=ret, wr=wr, reads=[(f, nwd)])
                Sb, (ob,) = resid.run(dev(S), y=resid.ZParts(dev(p), zt, 1.0 / a.tp), ret=ret, wr=wr, reads=[(f, nwd)])
                r["write"] = [eq(host(Sa), host(Sb)), eq(host(oa), host(ob))]
                # the 1/tp product itself: ttnn.multiply vs the exact torch product
                r["mul_exact"] = eq(host(h), (z / a.tp))
                ok &= all(r["write"])
            print(r, flush=True)
            res["runs"].append(r)
    finally:
        R.close_mesh(mesh)
    res["ok"] = bool(ok)
    print("ALL OK" if ok else "MISMATCH", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
