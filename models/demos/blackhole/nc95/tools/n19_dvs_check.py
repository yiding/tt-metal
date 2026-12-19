# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N19 check: tt/fused/gdp_step with the dv split (gdp_step.DVS = 2) vs one core per head (DVS = 1) on the same random
inputs, chained calls (state carried), B = 1 and N13 lanes (B = 2): out, S, window, snapshots and history compared
bitwise. One device; simulator or card.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n19_dvs_check.py \
        --heads 2 --rows 1 3 --lanes 1 2
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3])
    ap.add_argument("--lanes", type=int, nargs="*", default=[1, 2])
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--steps", type=int, default=2, help="chained calls per (lanes, rows)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import gdp_step

    H, dk, dv, nh = a.heads, 128, 64, 3
    C = H * (dk + nh * dk + nh * dv)
    g = torch.Generator().manual_seed(a.seed)
    rnd = lambda *s, scale=1.0: torch.randn(*s, generator=g) * scale  # noqa: E731

    def dev(x, dtype):
        return ttnn.from_torch(x.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    host = lambda t: ttnn.to_torch(t).float()  # noqa: E731
    taps = [dev(rnd(1, 1, 1, C, scale=0.4), ttnn.bfloat16) for _ in range(4)]
    gc = torch.zeros(1, 1, 32, 64)
    gc[0, 0, :, :H] = rnd(H, scale=0.5).bfloat16().float()
    gc[0, 0, :, 32: 32 + H] = -torch.exp(rnd(H, scale=0.5))
    gc_d = dev(gc, ttnn.float32)
    onw_d = dev((1 + rnd(1, 1, 1, H * dv, scale=0.1)).bfloat16().float(), ttnn.float32)
    res = {"heads": H, "cases": []}
    t0 = time.time()
    try:
        for B in a.lanes:
            for rows in a.rows:
                if B > 1 and B * rows > 16:
                    continue
                verify = rows > 1
                S0 = [rnd(1, H, dk, dv, scale=0.05) for _ in range(B)]
                W0 = [rnd(1, 1, 3, C).bfloat16() for _ in range(B)]
                ins = []
                for _ in range(a.steps):
                    P = rnd(1, 1, B * rows, C + H * dv).bfloat16()
                    db = torch.zeros(1, 1, B * rows, 64)
                    db[..., : H + nh * H] = rnd(B * rows, H + nh * H)
                    ins.append((P, db.bfloat16()))
                outs = {}
                for dvs in (1, 2):
                    gdp_step.DVS = dvs
                    Ss = [dev(s, ttnn.float32) for s in S0]
                    Ws = [dev(w, ttnn.bfloat16) for w in W0]
                    seq = []
                    for P, db in ins:
                        snaps = [dev(torch.zeros(rows, H, dk, dv), ttnn.float32) for _ in range(B)] if verify else None
                        hists = [dev(torch.zeros(1, 1, rows + 3, C), ttnn.bfloat16) for _ in range(B)] if verify else None
                        lane = (lambda x: x) if B > 1 else (lambda x: x[0] if x is not None else None)
                        o = gdp_step.run(dev(P, ttnn.bfloat16), dev(db, ttnn.bfloat16), lane(Ws), taps, gc_d, onw_d,
                                         lane(Ss), heads=H, rows=rows, snap=lane(snaps), hist=lane(hists))
                        step = {"out": host(o), "S": [host(s) for s in Ss], "win": [host(w) for w in Ws]}
                        if verify:
                            step["snap"] = [host(s) for s in snaps]
                            step["hist"] = [host(h) for h in hists]
                        seq.append(step)
                    outs[dvs] = seq
                case = {"lanes": B, "rows": rows, "bitwise": True, "diff": [],  # non-vacuous: magnitudes of DVS 1
                        "out_absmax": float(outs[1][-1]["out"].abs().max()),
                        "S_change": float((outs[1][-1]["S"][0] - S0[0]).abs().max())}
                for k, (x, y) in enumerate(zip(outs[1], outs[2])):
                    for name in x:
                        xs, ys = (x[name], y[name]) if isinstance(x[name], list) else ([x[name]], [y[name]])
                        for li, (u, v) in enumerate(zip(xs, ys)):
                            same = torch.equal(u, v) or (torch.isnan(u).equal(torch.isnan(v)) and torch.equal(
                                torch.nan_to_num(u), torch.nan_to_num(v)))
                            if not same:
                                case["bitwise"] = False
                                case["diff"].append({"step": k, "name": name, "lane": li,
                                                     "max_abs": float((u - v).abs().max())})
                print("CASE", json.dumps(case), flush=True)
                res["cases"].append(case)
    finally:
        gdp_step.DVS = 2
        R.close_mesh(mesh)
    res["all_bitwise"] = all(c["bitwise"] for c in res["cases"])
    res["wall_s"] = time.time() - t0
    print(json.dumps({"all_bitwise": res["all_bitwise"], "wall_s": round(res["wall_s"], 1)}), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
