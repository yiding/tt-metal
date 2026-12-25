# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N29 check: the GDP commit folded into the next verify (tt/fused/gdp_step fold=) vs verify, gdp_commit, verify
(simulator or card, one device). Per accepted row a (and lanes: one row per lane), the second verify's output, state,
snapshots, history and window must be bitwise the base arm's.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n29_fold_check.py
"""

import argparse
import json
import sys

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=4, help="verify rows R")
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--cases", nargs="*", default=["0", "1", "3", "1,3", "0,2"],
                    help="accepted rows: 'a' (B=1) or 'a0,a1' (lanes)")
    ap.add_argument("--seed", type=int, default=29)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import gdp_commit, gdp_step

    H, dk, dv, nh, rows = a.heads, 128, 64, 3, a.rows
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

    def inputs(B):
        P = rnd(B * rows, C + H * dv).bfloat16()
        db = torch.zeros(B * rows, 64)
        db[:, : H + nh * H] = rnd(B * rows, H + nh * H)
        return dev(P.reshape(1, 1, B * rows, -1), ttnn.bfloat16), dev(db.bfloat16().reshape(1, 1, B * rows, 64), ttnn.bfloat16)

    def abuf_of(acc):
        v = torch.full((1, 1, 1, 32), rows - 1, dtype=torch.int32)
        for l, x in enumerate(acc):
            v[0, 0, 0, l] = x
        return ttnn.from_torch(v, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    res, ok_all = [], True
    try:
        for case in a.cases:
            acc = [int(x) for x in case.split(",")]
            B = len(acc)
            S0 = [rnd(1, H, dk, dv, scale=0.05) for _ in range(B)]
            W0 = [rnd(1, 1, 3, C).bfloat16() for _ in range(B)]
            (P1, db1), (P2, db2) = inputs(B), inputs(B)
            arms = {}
            for arm in ("base", "fold"):
                st = [{"fused": True, "S": dev(S0[l], ttnn.float32), "win": dev(W0[l], ttnn.bfloat16),
                       "snap": dev(torch.zeros(rows, H, dk, dv), ttnn.float32),
                       "hist": dev(torch.zeros(1, 1, rows + 3, C), ttnn.bfloat16)} for l in range(B)]
                ab = abuf_of(acc)
                lane = (lambda k: [s[k] for s in st]) if B > 1 else (lambda k: st[0][k])
                gdp_step.run(P1, db1, lane("win"), taps, gc_d, onw_d, lane("S"), heads=H, rows=rows, snap=lane("snap"),
                             hist=lane("hist"))
                fold = None
                if arm == "base":
                    for l in range(B):
                        gdp_commit.run([st[l]], [l], abuf=ab)
                else:
                    fold = (ab, list(range(B)))
                out = gdp_step.run(P2, db2, lane("win"), taps, gc_d, onw_d, lane("S"), heads=H, rows=rows,
                                   snap=lane("snap"), hist=lane("hist"), fold=fold)
                arms[arm] = {"out": host(out)[..., : B * rows, :],
                             **{f"{k}{l}": host(st[l][k]) for l in range(B) for k in ("S", "snap")},
                             **{f"hist{l}": host(st[l]["hist"])[..., : rows + 3, :] for l in range(B)},
                             **{f"win{l}": host(st[l]["win"])[..., :3, :] for l in range(B)}}
            r = {"acc": acc, "checks": {k: bool(torch.equal(arms["base"][k], arms["fold"][k])) for k in arms["base"]}}
            r["ok"] = all(r["checks"].values())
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
