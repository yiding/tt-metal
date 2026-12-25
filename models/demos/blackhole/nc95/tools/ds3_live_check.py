# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DS3 A live-row score check (simulator or a card): dsa_select.score with the live-row compute (NC95_DSA_SCORE_LIVE,
score_live.h) against the full-tile compute, bitwise on the whole score tensor (every column, the -inf fill included)
and the search length, per card, on the flat (pool-off) cache: the compiled-width form (Sp) and the run-time width
form (rt), rows R = 1 .. 16 (every live vector count of faces 0 and 1), at positions across the key buckets.

Data: random index keys / queries / positive weights, with exact zeros (1/16 of the keys zero, 1/64 negative zero, one
head of every other query row zero) so +-0 raw products go through relu, the weight product and the head sum.
Control: the live compute with one weight of the last row (R-1) changed differs from the full compute (the comparison
can fail, and the last live row is computed).

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python .../ds3_live_check.py --out r.json [--smax 8192]
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as RT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--smax", type=int, default=8192)
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 3, 4, 5, 8, 13, 16])
    ap.add_argument("--positions", type=int, nargs="+", default=[40, 2100, 5000, 8100],
                    help="first row positions (rows run on from it, capped at smax - 1)")
    ap.add_argument("--forms", nargs="+", default=["sp", "rt"], choices=["sp", "rt"])
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--seed", type=int, default=25)
    a = ap.parse_args()
    out = {"args": vars(a), "load_start": load_avg(), "cases": []}
    mesh = RT.open_mesh(a.tp)
    import ttnn

    from models.demos.blackhole.nc95.tt.decode import MIN_BUCKET, bucket
    from models.demos.blackhole.nc95.tt.fused import dsa_select as DS

    rep = ttnn.ReplicateTensorToMesh(mesh)
    g = torch.Generator().manual_seed(a.seed)
    live0 = DS.SCORE_LIVE
    ok_all = True
    t0 = time.time()

    def up(x, dt=ttnn.bfloat16, lay=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(x.contiguous(), dtype=dt, layout=lay, device=mesh, mesh_mapper=rep,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def cards(sc, bd):
        return [(ttnn.to_torch(x).contiguous().view(torch.int16), ttnn.to_torch(y).reshape(-1).to(torch.int64))
                for x, y in zip(ttnn.get_device_tensors(sc), ttnn.get_device_tensors(bd))]

    def same(x, y):
        return all(torch.equal(p[0], q[0]) and torch.equal(p[1], q[1]) for p, q in zip(x, y))

    try:
        S = a.smax
        ikh = torch.randn(1, 1, S, 128, generator=g)
        ikh[0, 0, torch.randperm(S, generator=g)[: S // 16]] = 0.0
        ikh[0, 0, torch.randperm(S, generator=g)[: S // 64]] = -0.0
        ik = up(ikh.bfloat16())
        for R in a.rows:
            qh = torch.randn(1, 1, R, 512, generator=g)
            qh[0, 0, ::2, 256:384] = 0.0
            wh = torch.rand(1, 1, R, 4, generator=g) * 0.1
            qi, wts = up(qh), up(wh, ttnn.float32)
            w_mut = wh.clone()
            w_mut[0, 0, R - 1, 1] += 0.05  # head 1: never a zeroed query head
            wts_mut = up(w_mut, ttnn.float32)
            for p0 in a.positions:
                pos = torch.arange(p0, p0 + R, dtype=torch.float32).clamp(max=S - 1).view(1, 1, R, 1)
                pos_f = up(pos, ttnn.float32)
                for form in a.forms:
                    ts = time.time()
                    if form == "sp":
                        Sp = max(DS.TOPK, bucket(int(pos.max()) + 1, S))
                        kw = {"rt": None}
                    else:
                        Sp, kw = S, {"rt": (pos_f, R, S)}
                    res = {}
                    for arm, live, w in (("live", True, wts), ("full", False, wts), ("mut", True, wts_mut)):
                        DS.SCORE_LIVE = live
                        sc, bd = DS.score(qi, w, ik, pos_f, Sp, **kw)
                        res[arm] = cards(sc, bd)
                        ttnn.deallocate(sc)
                        ttnn.deallocate(bd)
                    DS.SCORE_LIVE = live0
                    c = {"rows": R, "p0": p0, "form": form, "Sp": Sp, "bound": [int(x[1][0]) for x in res["live"]],
                         "equal": same(res["live"], res["full"]), "control_differs": not same(res["mut"], res["full"]),
                         "s": round(time.time() - ts, 1)}
                    c["ok"] = c["equal"] and c["control_differs"]
                    ok_all &= c["ok"]
                    out["cases"].append(c)
                    print(json.dumps(c), flush=True)
                ttnn.deallocate(pos_f)
            for t in (qi, wts, wts_mut):
                ttnn.deallocate(t)
        out["min_bucket"] = MIN_BUCKET
    finally:
        DS.SCORE_LIVE = live0
        RT.close_mesh(mesh)
    out.update(ok=ok_all, wall_s=round(time.time() - t0, 1), load_end=load_avg())
    json.dump(out, open(a.out, "w"), indent=1)
    print("DS3 live check:", "PASS" if ok_all else "FAIL", flush=True)
    raise SystemExit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
