# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N39 op check (one device; sim or card): the AR rows form (tt/fused/ar_rows) against today's tile form, bitwise.
  - unshard: ar_rows.unshard without the gather (ar_rows.pages) of the plan's ttnn.matmul vs dsmm.linear (tile) rows 0..T-1, for the AR linears'
             plans (gdp wo / moe up 768x3072, dsa wo / sw2 2048x3072, dense w2 6144x3072). dsmm.linear(rows=True) and Ops.linear_ar always gather from
             two cards: n39_sim_fwd has them in the model, n49_gather_check the gather
  - experts: experts_idx.run(rows_out=True) vs the tile output rows 0..T-1 (T <= 8)
  - norm:    resid.norm of row-major gathered parts [tp, 1, T, 768] vs the same parts as tiles (MoE latent, N18 SP)
  - write:   resid.run(S, y=parts in ar_rows.pages) vs tile parts; and ZParts(such g, z) vs ZParts(tile g, z)
Tile inputs get garbage (NaN / large) padding rows where it matters (--dirty), as the in-model tiles may.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_DISABLE_SFPLOADMACRO=1 \\
        python models/demos/blackhole/nc95/tools/n39_rows_check.py --rows 1 3 6 --out x.json
"""

import argparse
import json
import sys

import torch

from models.demos.blackhole.nc95.tools.ar_pages import from_pages, to_pages
from models.demos.blackhole.nc95.tools.common import banked_experts
from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3, 6])
    ap.add_argument("--parts", nargs="*", default=["unshard", "experts", "norm", "write"])
    ap.add_argument("--tp", type=int, default=2, help="emulated card parts")
    ap.add_argument("--seed", type=int, default=39)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt import dsmm
    from models.demos.blackhole.nc95.tt.fused import ar_rows, experts_idx, resid
    from models.demos.blackhole.nc95.tt.ops import Ops

    ops = Ops(mesh)
    g = torch.Generator().manual_seed(a.seed)
    L, D = 768, 3072
    DR = ttnn.DRAM_MEMORY_CONFIG
    res = {"args": vars(a), "runs": []}
    ok = True

    def dev(x, dtype=ttnn.float32, rm=False):
        return ttnn.from_torch(x, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT if rm else ttnn.TILE_LAYOUT, device=mesh,
                               memory_config=DR)

    def dirty_tile(x):
        """x [P, 1, T, N] as tiles whose padding rows hold NaN / huge values (not zeros)"""
        P, _, T, N = x.shape
        full = torch.full((P, 1, 32, N), float("nan"))
        full[:, :, T:, : N // 2] = 3e38
        full[:, :, :T] = x
        t = dev(full)
        return ttnn.reshape(t, (P, 1, T, N), (P, 1, 32, N))

    def host(t):
        return ttnn.to_torch(t).float()

    def eq(x, y):
        return bool(torch.equal(x, y))

    try:
        ds_w = {}
        if "unshard" in a.parts:
            for K in (768, 2048, 6144):
                wh = torch.randn(1, 1, K, D, generator=g) * 0.03
                W = {"w": ttnn.from_torch(wh, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DR)}
                assert ops.ds.relayout(W, ["w"]) == ["w"], K
                ds_w[K] = W["w"]
        if "experts" in a.parts:
            k, H, E = 10, 2048, 80
            w1 = ttnn.from_torch(torch.randn(1, E, L, H, generator=g) * 0.05, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT,
                                 device=mesh, memory_config=DR)
            w2 = ttnn.from_torch(torch.randn(1, E, H, L, generator=g) * 0.02, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT,
                                 device=mesh, memory_config=DR)
            w1, w2 = banked_experts(w1, w2)
        nw = resid.replicate_rows(1 + 0.1 * torch.randn(L, generator=g), mesh)
        nwd = resid.replicate_rows(1 + 0.1 * torch.randn(D, generator=g), mesh)
        for T in a.rows:
            r = {"rows": T}
            if "unshard" in a.parts:
                r["unshard"] = {}
                for K, w in ds_w.items():
                    x = dev(torch.randn(1, 1, T, K, generator=g), dtype=ttnn.bfloat16)
                    plan = ops.ds.plan(w)
                    yt = dsmm.linear(x, w, plan, dtype=ttnn.float32, ck=ops.mm_ck)
                    ys = ttnn.matmul(dsmm.shard_x(x, plan), w, program_config=plan.program_config(), memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                                     dtype=ttnn.float32, compute_kernel_config=ops.mm_ck)  # as in dsmm.linear(rows=True)
                    yr = ar_rows.unshard(ys)
                    good = (yr.layout == ttnn.ROW_MAJOR_LAYOUT and tuple(yr.shape) == (1, 1, D // 384, 384 * T)
                            and eq(host(yt)[..., :T, :], from_pages(host(yr), T)))
                    r["unshard"][K] = good
                    ok &= good
            if "experts" in a.parts and T <= experts_idx.MAX_ROWS:
                S = k * T
                lat = dev(torch.randn(1, 1, T, L, generator=g), dtype=ttnn.bfloat16)
                ids_h = torch.randint(0, E, (S,), generator=g)
                ws_h = torch.rand(S, generator=g) + 0.05
                off = torch.rand(S, generator=g) < 0.5
                ids_h[off] = 0
                ws_h[off] = 0
                ids = ttnn.from_torch(ids_h.view(1, 1, 1, S).to(torch.int32), dtype=ttnn.uint16,
                                      layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DR)
                ws = dev(ws_h.view(1, 1, S, 1))
                ot = experts_idx.run(lat, ids, ws, w1, w2, k, 16.0)
                orr = experts_idx.run(lat, ids, ws, w1, w2, k, 16.0, rows_out=True)
                r["experts"] = orr.layout == ttnn.ROW_MAJOR_LAYOUT and eq(host(ot), host(orr))
                ok &= r["experts"]
            if "norm" in a.parts:
                parts = torch.randn(a.tp, 1, T, L, generator=g) * torch.exp(torch.randn(a.tp, 1, T, L, generator=g))
                ref = host(resid.norm(dirty_tile(parts), nw))
                new = host(resid.norm(dev(parts, rm=True), nw))
                r["norm"] = eq(ref, new)
                ok &= r["norm"]
            if "write" in a.parts:
                S = torch.randn(1, 3, T, D, generator=g)
                p = torch.randn(a.tp, 1, T, D, generator=g) * torch.exp(torch.randn(a.tp, 1, T, D, generator=g))
                z = torch.randn(1, 1, T, D, generator=g) * 3
                ret, wr = (0.9, 1.0, 0.7), (0.3, 0.0, 1.1)
                f = (0.2, 0.5, 0.3)
                outs = []
                for y in (dirty_tile(p), dev(to_pages(p), rm=True), resid.ZParts(dirty_tile(p), dev(z), 1.0 / a.tp),
                          resid.ZParts(dev(to_pages(p), rm=True), dev(z), 1.0 / a.tp)):
                    Sn, (o,) = resid.run(dev(S), y=y, ret=ret, wr=wr, reads=[(f, nwd)])
                    outs.append((host(Sn)[..., :T, :], host(o)))
                r["write"] = [eq(outs[0][0], outs[1][0]), eq(outs[0][1], outs[1][1])]
                r["write_z"] = [eq(outs[2][0], outs[3][0]), eq(outs[2][1], outs[3][1])]
                ok &= all(r["write"]) and all(r["write_z"])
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
