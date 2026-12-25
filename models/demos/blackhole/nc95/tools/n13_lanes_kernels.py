# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N13 kernel check: the B=2 lanes modes of tt/fused/gdp_step, kv_write and gdp_commit against the B=1 programs run
once per lane on that lane's rows (random data, one device; bitwise expected everywhere).

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_DISABLE_SFPLOADMACRO=1 \
        python models/demos/blackhole/nc95/tools/n13_lanes_kernels.py --out lanes_kernels.json
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3, 4])
    ap.add_argument("--lanes", type=int, default=2)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--keys", type=int, default=256)
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--widths", type=int, nargs="*", default=[256, 256, 128],
                    help="kv_write pair widths per lane (N54 S3b: 256 256 128 256 256 = 36 column tiles, the DSA lane's "
                         "count, so 4 lanes run as two programs)")
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import gdp_commit, gdp_step, kv_write

    B, H, dk, dv, nh = a.lanes, a.heads, 128, 64, 3
    C = H * (dk + nh * dk + nh * dv)
    g = torch.Generator().manual_seed(13)
    rnd = lambda *s, scale=1.0: torch.randn(*s, generator=g) * scale  # noqa: E731
    DR = ttnn.DRAM_MEMORY_CONFIG

    def dev(x, dtype=ttnn.bfloat16):
        return ttnn.from_torch(x.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DR)

    def host(x):
        return ttnn.to_torch(x).float()

    def same(x, y):
        return bool(torch.equal(x, y))

    res, ok = {"gdp_step": [], "kv_write": [], "gdp_commit": []}, True
    try:
        taps_h = rnd(4, C, scale=0.4).bfloat16()
        dt = rnd(H, scale=0.5).bfloat16().float()
        negA = -torch.exp(rnd(H, scale=0.5))
        onw = (1 + rnd(H * dv, scale=0.1)).bfloat16().float()
        gc = torch.zeros(1, 1, 32, 64)
        gc[0, 0, :, :H] = dt
        gc[0, 0, :, 32 : 32 + H] = negA
        taps = [dev(taps_h[j].reshape(1, 1, 1, C)) for j in range(4)]
        gc_d = dev(gc, ttnn.float32)
        onw_d = dev(onw.reshape(1, 1, 1, H * dv), ttnn.float32)
        for R_ in a.rows if "gdp_step" not in a.skip else []:
            verify = R_ > 1
            S_h = [rnd(1, H, dk, dv, scale=0.05) for _ in range(B)]
            win_h = [rnd(1, 1, 3, C).bfloat16() for _ in range(B)]
            P_h = rnd(1, 1, B * R_, C + H * dv).bfloat16()
            db_h = torch.zeros(1, 1, B * R_, 64)
            db_h[..., : H + nh * H] = rnd(1, 1, B * R_, H + nh * H)
            db_h = db_h.bfloat16()

            def arm(lanes_mode):
                Ss = [dev(s, ttnn.float32) for s in S_h]
                ws = [dev(w) for w in win_h]
                sn = [dev(torch.zeros(R_, H, dk, dv), ttnn.float32) for _ in range(B)] if verify else None
                hi = [dev(torch.zeros(1, 1, R_ + 3, C)) for _ in range(B)] if verify else None
                t0 = time.time()
                if lanes_mode:
                    o = host(gdp_step.run(dev(P_h), dev(db_h), ws, taps, gc_d, onw_d, Ss, heads=H, rows=R_, snap=sn, hist=hi))
                else:
                    outs = []
                    for l in range(B):
                        Pl, dbl = P_h[:, :, l * R_ : (l + 1) * R_], db_h[:, :, l * R_ : (l + 1) * R_]
                        outs.append(host(gdp_step.run(dev(Pl), dev(dbl), ws[l], taps, gc_d, onw_d, Ss[l], heads=H, rows=R_,
                                                      snap=sn[l] if verify else None, hist=hi[l] if verify else None)))
                    o = torch.cat(outs, dim=2)
                s = time.time() - t0
                st = {"out": o, "S": [host(x) for x in Ss], "win": [host(x) for x in ws]}
                if verify:
                    st["snap"] = [host(x) for x in sn]
                    st["hist"] = [host(x) for x in hi]
                return st, s

            ref, s1 = arm(False)
            got, s2 = arm(True)
            r = {"rows": R_, "lanes": B, "s_b1": round(s1, 1), "s_lanes": round(s2, 1),
                 "out": same(ref["out"], got["out"]),
                 "out_finite_nonzero": bool(torch.isfinite(got["out"]).all()) and float(got["out"].abs().mean()) > 0}
            for k in ("S", "win", "snap", "hist"):
                if k in ref:
                    r[k] = all(same(x, y) for x, y in zip(ref[k], got[k]))
            r["ok"] = all(v for k, v in r.items() if isinstance(v, bool))
            if not r["ok"]:
                r["out_maxdiff"] = float((ref["out"] - got["out"]).abs().max())
            ok &= r["ok"]
            res["gdp_step"].append(r)
            print("gdp_step", r, flush=True)

        widths = tuple(a.widths)
        for R_ in a.rows if "kv_write" not in a.skip else []:
            pos = [29, 100 + R_][:B] + [7] * max(0, B - 2)
            xs = [rnd(1, 1, B * R_, w) for w in widths]
            c0 = [[rnd(1, 1, a.keys, w) for w in widths] for _ in range(B)]
            pd = [ttnn.from_torch(torch.tensor([p], dtype=torch.int32), dtype=ttnn.int32, device=mesh) for p in pos]
            ca = [[dev(c) for c in cl] for cl in c0]
            cb = [[dev(c) for c in cl] for cl in c0]
            xd = [dev(x) for x in xs]
            for l in range(B):  # B=1 program per lane on that lane's rows
                kv_write.run([(dev(x[:, :, l * R_ : (l + 1) * R_]), c) for x, c in zip(xs, ca[l])], pd[l])
            kv_write.run_lanes([(list(zip(xd, cb[l])), pd[l], l * R_) for l in range(B)], R_)
            r = {"rows": R_, "pos": pos, "ok": all(same(host(x), host(y)) for l in range(B) for x, y in zip(ca[l], cb[l]))}
            ok &= r["ok"]
            res["kv_write"].append(r)
            print("kv_write", r, flush=True)

        if "gdp_commit" not in a.skip:
            Rk, Hc, Cc = 4, 12, 8448
            states = []
            for _ in range(2 * B):
                states.append({"fused": True, "S": rnd(1, Hc, dk, dv), "snap": rnd(Rk, Hc, dk, dv),
                               "win": rnd(1, 1, 3, Cc).bfloat16(), "hist": rnd(1, 1, Rk + 3, Cc).bfloat16()})

            def devst(s):
                return {"fused": True, "S": dev(s["S"], ttnn.float32), "snap": dev(s["snap"], ttnn.float32),
                        "win": dev(s["win"]), "hist": dev(s["hist"])}

            for aa in ([0, 2], [1, 3], [2, 0]):
                lane_a = [aa[l % len(aa)] for l in range(B)]
                sa, sb = [devst(s) for s in states], [devst(s) for s in states]
                per = [lane_a[i // 2] for i in range(2 * B)]  # two layers per lane, lane-major
                for l in range(B):
                    gdp_commit.run(sa[2 * l : 2 * l + 2], lane_a[l])
                gdp_commit.run(sb, per)
                r = {"a": lane_a, "ok": all(same(host(x[k]), host(y[k])) for x, y in zip(sa, sb) for k in ("S", "win"))}
                ok &= r["ok"]
                res["gdp_commit"].append(r)
                print("gdp_commit", r, flush=True)
    finally:
        R.close_mesh(mesh)
    res["all_ok"] = ok
    print("ALL_OK", ok, flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
