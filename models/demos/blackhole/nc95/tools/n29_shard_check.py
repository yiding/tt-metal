# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N29 check: producer-written activation shards (simulator or card, one device).

resid: tt/fused/resid.run with shards= (and resid.norm(shard=)) vs the same call without: the DRAM outputs must be
bitwise the old ones and the shard bitwise to_memory_config(DRAM output, the plan's activation config); then a DS
linear from the producer shard vs from shard_x of the DRAM output (bitwise).

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n29_shard_check.py
"""

import argparse
import json
import sys

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3, 6])
    ap.add_argument("--forms", nargs="*", default=["w2", "w1", "r2", "r1", "n1"],
                    help="w2/w1: write + 2/1 reads, r2/r1: reads only, n1: resid.norm, relu2/ln: those fused kernels")
    ap.add_argument("--masks", nargs="*", default=["11", "10", "01"], help="which reads get a shard")
    ap.add_argument("--linear", action="store_true", help="also a DS linear (3072 x 768 bf8) from the shard")
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt import dsmm
    from models.demos.blackhole.nc95.tt.fused import resid

    D = 3072
    g = torch.Generator().manual_seed(29)
    cfg = dsmm.act_config(D, 8)
    res, ok_all = [], True

    def dev(x, dtype=ttnn.float32):
        return ttnn.from_torch(x.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def host(x):
        return ttnn.to_torch(x).float()

    def eq(x, y):
        return bool(torch.equal(host(x), host(y)))

    lin = None
    if a.linear:
        wh = torch.randn(1, 1, D, 768, generator=g) * 0.02
        reg = dsmm.Registry()
        W = {"w": dev(wh, ttnn.bfloat8_b)}
        reg.relayout(W, ["w"])
        lin = (W["w"], reg.plan(W["w"]))
        ck = ttnn.init_device_compute_kernel_config(mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                    math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
    try:
        for rows in a.rows:
            S_h = torch.randn(1, 3, rows, D, generator=g) * torch.tensor([1.0, 3.0, 0.3]).view(1, 3, 1, 1)
            S1_h = torch.randn(1, 1, rows, D, generator=g)
            y_h = torch.randn(1, 1, rows, D, generator=g) * 2
            nw = [resid.replicate_rows(1 + 0.1 * torch.randn(D, generator=g), mesh) for _ in range(2)]
            S, S1, y = dev(S_h), dev(S1_h), dev(y_h)
            for form in a.forms:
                for m in a.masks:
                    nr = int(form[1]) if form[1].isdigit() else 1
                    if form in ("relu2", "ln"):
                        if m != "10" or (form == "relu2" and rows != 1):
                            continue
                        if form == "relu2":
                            from models.demos.blackhole.nc95.tt.fused import relu2

                            xin = dev(S1_h * 8, ttnn.bfloat16)  # numbers on both sides of the clamp
                            base = [relu2.run(xin, 16.0)]
                            o = relu2.run(xin, 16.0, shard=cfg)
                        else:
                            from models.demos.blackhole.nc95.tt.fused import ln

                            base = [ln.run(S1, nw[0], nw[1], 1e-6)]
                            o = ln.run(S1, nw[0], nw[1], 1e-6, shard=cfg)
                        got, Sn_b, Sn_g = [o], None, None
                    elif form == "n1":
                        if m != "10":
                            continue
                        base = [resid.norm(S1, nw[0])]
                        o = resid.norm(S1, nw[0], shard=cfg)
                        got, Sn_b, Sn_g = [o], None, None
                    else:
                        if nr == 1 and m != "10":
                            continue
                        write = form.startswith("w")
                        reads = [([0.2, 0.5, 0.9], nw[0]), ([0.6, 0.1, 0.33], nw[1])][:nr]
                        kw = dict(y=y, ret=[0.9, 1.1, 0.7], wr=[0.3, 0.5, 1.2]) if write else {}
                        Sn_b, base = resid.run(S, reads=reads, **kw)
                        shards = [cfg if m[r] == "1" else None for r in range(nr)]
                        Sn_g, got = resid.run(S, reads=reads, shards=shards, **kw)
                    r = {"rows": rows, "form": form, "mask": m, "ok": True, "checks": []}
                    if Sn_b is not None:
                        r["checks"].append(("S'", eq(Sn_b, Sn_g)))
                    for i, (b, o) in enumerate(zip(base, got)):
                        if isinstance(o, tuple):
                            od, osh = o
                            r["checks"].append((f"read{i} dram", eq(b, od)))
                            ref = ttnn.to_memory_config(b, cfg)
                            r["checks"].append((f"read{i} shard", eq(ref, osh)))
                            if lin is not None:
                                w, plan = lin
                                y_old = dsmm.linear(b, w, plan, dtype=ttnn.bfloat16, ck=ck)
                                y_new = dsmm.linear(od, w, plan, dtype=ttnn.bfloat16, ck=ck, xs=osh)
                                r["checks"].append((f"read{i} linear", eq(y_old, y_new)))
                        else:
                            r["checks"].append((f"read{i} dram", eq(b, o)))
                    r["ok"] = all(c[1] for c in r["checks"])
                    ok_all &= r["ok"]
                    res.append(r)
                    print(json.dumps(r), flush=True)
    finally:
        R.close_mesh(mesh)
    print("ALL OK" if ok_all else "FAIL", sum(r["ok"] for r in res), "/", len(res), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
