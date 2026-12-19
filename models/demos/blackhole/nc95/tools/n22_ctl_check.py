# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N22 check: tt/fused/spec_ctl (device accept / pick) against the host rule (NC95Device.pick_top1 + the leading-match
count), and gdp_commit with the device row (abuf) against the host-row commit, on random and edge-case inputs (ties
across cards, -0 / +0 maxima, all / no drafts accepted). One device; simulator or card.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_DISABLE_SFPLOADMACRO=1 \\
        python models/demos/blackhole/nc95/tools/n22_ctl_check.py --cases 6
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=6, help="random accept cases per (lanes, depth)")
    ap.add_argument("--depths", type=int, nargs="*", default=[2, 3])
    ap.add_argument("--lanes", type=int, nargs="*", default=[1, 2])
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--commit-heads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import gdp_commit
    from models.demos.blackhole.nc95.tt.fused.spec_ctl import Ctl
    from models.demos.blackhole.nc95.tt.model import NC95Device

    g = torch.Generator().manual_seed(a.seed)
    D = ttnn.DRAM_MEMORY_CONFIG

    def dev(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(x.contiguous(), dtype=dtype, layout=layout, device=mesh, memory_config=D)

    def put(t, x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT):
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(x.contiguous(), dtype=dtype, layout=layout), t)

    host = lambda t: ttnn.to_torch(t)  # noqa: E731
    res = {"accept": [], "commit": []}
    bad = 0
    t0 = time.time()
    V = 262144
    for B in a.lanes:
        for k in a.depths:
            Rr = k + 1
            p_i = [dev(torch.zeros(1, dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT) for _ in range(B)]
            oh = [dev(torch.zeros(1, 1, B * Rr if B > 1 else Rr, 1)) for _ in range(B)]
            cf = [dev(torch.zeros(1, 1, 1, 1)) for _ in range(B)]
            ci = [dev(torch.zeros(1, dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT) for _ in range(B)]
            ctl = Ctl(mesh, B, Rr, k, p_i, oh, cf, ci)
            for case in range(a.cases):
                # pair rows: values from a small set so ties across cards and +-0 occur
                vals = torch.tensor([0.0, -0.0, 1.5, 1.5, -2.0, 3.25])
                pair = torch.zeros(a.tp, 1, B * Rr, 2)
                pair[..., 0] = vals[torch.randint(0, len(vals), (a.tp, 1, B * Rr), generator=g)]
                pair[..., 1] = torch.randint(0, V, (a.tp, 1, B * Rr), generator=g).float()
                tgt = NC95Device.pick_top1(pair).view(B, Rr)
                # drafts: match a random prefix length per lane (case 0: all accepted, case 1: none)
                drafts, acc_ref = [], []
                for l in range(B):
                    want = k if case == 0 else 0 if case == 1 else int(torch.randint(0, k + 1, (1,), generator=g))
                    d = tgt[l, :k].tolist()
                    if want < k:
                        d[want] = (d[want] + 1) % V
                        for j in range(want + 1, k):
                            d[j] = int(torch.randint(0, V, (1,), generator=g))
                    drafts.append(d)
                    ah = 0
                    while ah < k and d[ah] == int(tgt[l, ah]):
                        ah += 1
                    acc_ref.append(ah)
                ps = [int(torch.randint(0, 262000, (1,), generator=g)) for _ in range(B)]
                for l in range(B):
                    put(p_i[l], torch.tensor([ps[l]], dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
                ctl.set_drafts(drafts)
                pd = dev(pair)
                ctl.accept(pd)
                rec = ctl.read()
                ok = ctl.tgt(rec) == tgt.tolist() and ctl.acc(rec) == acc_ref
                ab = host(ctl.abuf).reshape(-1)[:B].tolist()
                ok &= ab == acc_ref
                for l in range(B):
                    o = host(oh[l]).float().reshape(-1)
                    ref = torch.zeros_like(o)
                    ref[l * Rr + acc_ref[l]] = 1.0
                    ok &= torch.equal(o, ref)
                    ok &= float(host(cf[l]).reshape(-1)[0]) == float(ps[l] + acc_ref[l] + 1)
                    ok &= int(host(ci[l]).reshape(-1)[0]) == ps[l] + acc_ref[l] + 1
                # picks: draft (no bump) then k-1 chain picks (bump)
                picks = []
                for n in range(k):
                    pp = torch.zeros(a.tp, 1, B, 2)
                    pp[..., 0] = vals[torch.randint(0, len(vals), (a.tp, 1, B), generator=g)]
                    pp[..., 1] = torch.randint(0, V, (a.tp, 1, B), generator=g).float()
                    picks.append(NC95Device.pick_top1(pp).tolist())
                    ctl.pick(dev(pp), bump=n > 0)
                rec = ctl.read()
                ok &= ctl.picked(rec, k) == [[picks[n][l] for n in range(k)] for l in range(B)]
                dl = host(ctl.drafts).reshape(-1)
                ok &= all(int(dl[l * k + n]) == picks[n][l] for l in range(B) for n in range(k)) and int(dl[31]) == k
                for l in range(B):
                    ok &= int(host(ci[l]).reshape(-1)[0]) == ps[l] + acc_ref[l] + k
                    ok &= float(host(cf[l]).reshape(-1)[0]) == float(ps[l] + acc_ref[l] + k)
                bad += not ok
                res["accept"].append({"B": B, "k": k, "case": case, "acc": acc_ref, "ok": bool(ok)})
                print("accept", B, k, case, acc_ref, "OK" if ok else "MISMATCH", flush=True)
    # gdp_commit: device row vs host row
    H, dk, dv, C = a.commit_heads, 128, 64, 640
    for k in a.depths:
        Rr = k + 1
        for B in a.lanes:
            mk = lambda: {"fused": True, "S": dev(torch.randn(1, H, dk, dv, generator=g)),  # noqa: E731
                          "snap": dev(torch.randn(Rr, H, dk, dv, generator=g)),
                          "win": dev(torch.randn(1, 1, 3, C, generator=g), ttnn.bfloat16),
                          "hist": dev(torch.randn(1, 1, Rr + 3, C, generator=g), ttnn.bfloat16)}
            sts = [[mk(), mk()] for _ in range(B)]
            p_i = [dev(torch.zeros(1, dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT) for _ in range(B)]
            ctl = Ctl(mesh, B, Rr, k, p_i, [dev(torch.zeros(1, 1, B * Rr, 1)) for _ in range(B)],
                      [dev(torch.zeros(1, 1, 1, 1)) for _ in range(B)],
                      [dev(torch.zeros(1, dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT) for _ in range(B)])
            for rows in ([list(range(Rr))] if B == 1 else [[0, Rr - 1], [Rr - 1, 1], [1, 0]]):
                for ar in (rows if B == 1 else [rows]):
                    acc = [ar] if B == 1 else ar
                    # expected: host-row commit on a copy (a == R - 1: unchanged)
                    exp = []
                    for l in range(B):
                        for s in sts[l]:
                            S, W = host(s["S"]).clone(), host(s["win"]).clone()
                            if acc[l] < Rr - 1:
                                S = host(s["snap"])[acc[l]: acc[l] + 1].clone()
                                W = host(s["hist"])[:, :, acc[l] + 1: acc[l] + 4].clone()
                            exp.append((S, W))
                    put(ctl.abuf, torch.tensor(acc + [0] * (32 - B), dtype=torch.int32).view(1, 1, 1, 32), ttnn.uint32,
                        ttnn.ROW_MAJOR_LAYOUT)
                    for l in range(B):
                        gdp_commit.run(sts[l], [l] * len(sts[l]), abuf=ctl.abuf)
                    got = [(host(s["S"]), host(s["win"])) for l in range(B) for s in sts[l]]
                    ok = all(torch.equal(e[0], x[0]) and torch.equal(e[1], x[1]) for e, x in zip(exp, got))
                    bad += not ok
                    res["commit"].append({"B": B, "k": k, "acc": acc, "ok": bool(ok)})
                    print("commit", B, k, acc, "OK" if ok else "MISMATCH", flush=True)
    res["bad"] = bad
    res["wall_s"] = time.time() - t0
    print("bad", bad, "wall", round(res["wall_s"], 1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    R.close_mesh(mesh) if hasattr(R, "close_mesh") else None


if __name__ == "__main__":
    main()
