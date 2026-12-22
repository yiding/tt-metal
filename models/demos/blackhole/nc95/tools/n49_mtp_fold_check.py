# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N49 (H2) op check (one device; sim or card): the one-stream fold of the MTP layer's ARs (resid.run add=) against
the composed ops it replaces, bitwise, with the gathered parts as TILE and as N39 row-major live rows:
  - attn: res, f = resid.run(g, add=x, keep=True, reads=[ffn norm])  vs  res = ttnn.add(ttnn.add(g_0, g_1), x);
          f = resid.norm(res)                                                  (_mtp_x_fused's attention AR + add)
  - moe:  out = resid.run(ZParts(g, z, 1/tp), add=res, reads=[norm])  vs  y_c = ttnn.add(g_c, ttnn.multiply(z, 1/tp));
          out = resid.norm(ttnn.add(ttnn.add(y_0, y_1), res))               (the MoE tail's AR + add)

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_DISABLE_SFPLOADMACRO=1 \\
        python models/demos/blackhole/nc95/tools/n49_mtp_fold_check.py --rows 1 3 6 --out x.json
"""

import argparse
import json
import sys

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3, 6])
    ap.add_argument("--forms", nargs="*", default=["tile", "rows"])
    ap.add_argument("--tp", type=int, default=2, help="emulated card parts")
    ap.add_argument("--seed", type=int, default=49)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import resid

    g = torch.Generator().manual_seed(a.seed)
    D = 3072
    DR = ttnn.DRAM_MEMORY_CONFIG
    res = {"args": vars(a), "runs": []}
    ok = True

    def dev(x, layout=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(x, dtype=ttnn.float32, layout=layout, device=mesh, memory_config=DR)

    def host(t):
        return ttnn.to_torch(t).float()

    def eq(x, y):
        return bool(torch.equal(x, y))

    def spread(shape):
        return torch.randn(*shape, generator=g) * torch.exp(torch.randn(*shape, generator=g))

    try:
        nw_f = resid.replicate_rows(1 + 0.1 * torch.randn(D, generator=g), mesh)
        nw_o = resid.replicate_rows(1 + 0.1 * torch.randn(D, generator=g), mesh)
        for T in a.rows:
            for form in a.forms:
                lay = ttnn.ROW_MAJOR_LAYOUT if form == "rows" else ttnn.TILE_LAYOUT
                r = {"rows": T, "form": form}
                x = spread((1, 1, T, D))
                p = spread((a.tp, 1, T, D))
                q = spread((a.tp, 1, T, D))
                z = torch.randn(1, 1, T, D, generator=g) * 3
                xt, zt = dev(x), dev(z)
                # composed (today's _mtp_x_fused with parts=False ARs)
                att = dev(p[0:1])
                for c in range(1, a.tp):
                    att = ttnn.add(att, dev(p[c:c + 1]))
                res_a = ttnn.add(att, xt)
                f_a = resid.norm(res_a, nw_f)
                h = ttnn.multiply(zt, 1.0 / a.tp)
                y = ttnn.add(dev(q[0:1]), h)
                for c in range(1, a.tp):
                    y = ttnn.add(y, ttnn.add(dev(q[c:c + 1]), h))
                o_a = resid.norm(ttnn.add(y, res_a), nw_o)
                # folded
                res_b, (f_b,) = resid.run(dev(p, lay), add=xt, keep=True, reads=[((1.0,), nw_f)])
                none_b, (o_b,) = resid.run(resid.ZParts(dev(q, lay), zt, 1.0 / a.tp), add=res_b, reads=[((1.0,), nw_o)])
                r["res"] = eq(host(res_a), host(res_b))
                r["f"] = eq(host(f_a), host(f_b))
                r["out"] = eq(host(o_a), host(o_b))
                r["no_keep"] = none_b is None
                # the folded MoE on the composed res too (isolates the second fold)
                _, (o_c,) = resid.run(resid.ZParts(dev(q, lay), zt, 1.0 / a.tp), add=res_a, reads=[((1.0,), nw_o)])
                r["out_iso"] = eq(host(o_a), host(o_c))
                ok &= all(r[k] for k in ("res", "f", "out", "no_keep", "out_iso"))
                print(r, flush=True)
                res["runs"].append(r)
    finally:
        R.close_mesh(mesh)
    res["ok"] = bool(ok)
    print("ALL OK" if ok else "MISMATCH", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0 if ok else 1  # N35 exit-code rule: a queue stops on the rc


if __name__ == "__main__":
    sys.exit(main())
