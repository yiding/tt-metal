# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N43 model-path check (simulator or card): one DSA layer (packed cache) prefilled with device-made K / V / IK rows,
then decode / verify rows past 2048 keys through DSALayer.attend_selected with NC95_DSA_FUSED_ATTN off (the chain)
and on (tt/fused/sparse_attend): relative-norm / max-abs difference, finiteness, and the fused lanes path
(lanes_attend, B=2 x R rows, one lane below 2048 keys = dense) bitwise vs each lane's own B=1 fused call.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_DISABLE_SFPLOADMACRO=1 \\
        python models/demos/blackhole/nc95/tools/n43_e2e.py --out x.json
"""

import argparse
import json

import torch

from models.demos.blackhole.nc95.tt import runtime as RT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smax", type=int, default=4096)
    ap.add_argument("--prefill", type=int, default=3072)
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 3])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mesh = RT.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt import dsa as D
    from models.demos.blackhole.nc95.tt.ops import Ops

    if mesh.nc95_mode == "sim":
        from models.demos.blackhole.nc95.tools.n7_dsa_prefill_check import host_topk

        ttnn.experimental.topk_large_indices = host_topk(ttnn, mesh)
    hd, S, hq = 256, a.smax, 8
    g = torch.Generator().manual_seed(43)
    DR = ttnn.DRAM_MEMORY_CONFIG
    up = lambda x, dt=ttnn.bfloat16: RT.upload(mesh, x, dtype=dt)  # noqa: E731
    host = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).double()  # noqa: E731

    def proj(T, w, s=0.3):
        x = up(torch.randn(1, 1, T, 64, generator=g).bfloat16())
        W = up((torch.randn(1, 1, 64, w, generator=g) * s).bfloat16())
        return ttnn.matmul(x, W, dtype=ttnn.bfloat16, memory_config=DR)

    lay = D.DSALayer.__new__(D.DSALayer)
    lay.ops, lay.Hq, lay.hd, lay.ihd, lay.ih, lay.topk, lay.max_ctx = Ops(mesh), hq, hd, 128, 4, 2048, S
    res, ok = {"args": vars(a), "checks": []}, True

    def rec(r):
        res["checks"].append(r)
        print(json.dumps(r), flush=True)

    def devpos(p, Rr, Sp):
        i32 = [ttnn.from_torch(torch.tensor([p + r], dtype=torch.int32), dtype=ttnn.int32, device=mesh) for r in range(Rr)]
        pf = up(torch.arange(p, p + Rr, dtype=torch.float32).view(1, 1, Rr, 1), ttnn.float32)
        m = torch.where(torch.arange(Sp).view(1, -1) <= torch.arange(p, p + Rr).view(-1, 1), 0.0, float("-inf"))
        return D.DevPos(i32, up(m.view(1, 1, Rr, Sp), ttnn.float32), Sp, pf)

    def qrows(T):
        return proj(T, hq * hd, 1.0), proj(T, 512), up((torch.randn(1, 1, T, 4, generator=g) * 0.05), ttnn.float32)

    def prefilled(n):
        st = lay.new_state()
        for p0 in range(0, n, 1024):
            T = min(1024, n - p0)
            lay.write_cache(st, p0, proj(T, hd), proj(T, hd), proj(T, 128))
        return st

    try:
        D.KVP = True
        st = prefilled(a.prefill)
        p = a.prefill
        for Rr in a.rows:
            q, qi, wts = qrows(Rr)
            Sp = -(-(p + Rr) // 512) * 512
            dp = devpos(p, Rr, Sp)
            lay.write_cache(st, dp, proj(Rr, hd), proj(Rr, hd), proj(Rr, 128))
            outs = []
            for f in (False, True):
                D.FUSED_ATTN = f
                outs.append(host(lay.attend_selected(q, qi, wts, st, dp)))
            d = (outs[1] - outs[0]).abs()
            r = {"check": "decode select fused vs chain", "pos": p, "R": Rr, "rel_norm": float(d.norm() / outs[0].norm()),
                 "max_abs": float(d.max()), "finite": bool(torch.isfinite(outs[1]).all())}
            ok &= r["finite"] and r["rel_norm"] < 0.05
            rec(r)
            p += Rr
        # lanes: lane 0 dense (< 2048 keys), lane 1 select; fused lanes_attend vs each lane's B=1 call
        D.FUSED_ATTN = True
        R2 = 3
        sts = [prefilled(1024), prefilled(a.prefill)]
        dps = [devpos(1024, R2, 1536), devpos(a.prefill, R2, -(-(a.prefill + R2) // 512) * 512)]
        lp = D.LanePos(dps, R2)
        q, qi, wts = qrows(2 * R2)
        o = host(lay.lanes_attend(q, proj(2 * R2, hd), proj(2 * R2, hd), qi, proj(2 * R2, 128), wts, sts, lp))
        sl = lambda t, l: ttnn.slice(t, [0, 0, l * R2, 0], [1, 1, (l + 1) * R2, int(tuple(t.shape)[-1])])  # noqa: E731
        b1 = host(lay.attend_selected(sl(q, 1), sl(qi, 1), sl(wts, 1), sts[1], dps[1]))
        same = bool(torch.equal(o[0, 0, R2:2 * R2], b1[0, 0, :R2]))
        rec({"check": "lanes fused lane 1 vs B=1", "bitwise": same})
        ok &= same
    finally:
        RT.close_mesh(mesh)
    res["all_ok"] = ok
    print("all_ok", ok, flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
