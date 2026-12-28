# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N17 row-position check of the decode MoE path (B=2 lanes: lane 1's rows R..2R-1 must give the B=1 rows 0..R-1):
for each R, the same inputs at rows 0..R-1 of an R-row call and at rows R..2R-1 of a 2R-row call (rows 0..R-1 other
random data), with free L1 filled with NaN before every call and (--pad-garbage) non-finite tile padding rows in the
inputs. Checks bitwise equality of the output rows and that the output padding rows are zero, for
  - moe_route (ids / ws of the slots),
  - experts_idx (lat, ids, ws -> acc),
  - resid.norm (the one-stream read of acc, D = 768).

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_DISABLE_SFPLOADMACRO=1 \
        python models/demos/blackhole/nc95/tools/n17_rowpos_check.py --rows 3 --out x.json
"""

import argparse
import json

import torch

from models.demos.blackhole.nc95.tools.common import banked_experts
from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[3])
    ap.add_argument("--experts", type=int, default=16, help="local experts of the card (global 0..E-1 + one other card)")
    ap.add_argument("--parts", nargs="*", default=["route", "experts", "norm"])
    ap.add_argument("--same", type=int, nargs="*", default=[],
                    help="also: one row's data repeated on all of T rows (T in this list) through moe_route, resid.norm "
                         "and ln; every output row must equal row 0 (the row sum's position invariance)")
    ap.add_argument("--pad-garbage", action="store_true")
    ap.add_argument("--no-dirty", action="store_true", help="skip the NaN L1 fill before each call")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import experts_idx, ln, moe_route, resid

    g = torch.Generator().manual_seed(a.seed)
    k, H, L, clamp, EA = 10, 4096, 768, 16.0, 512
    E = a.experts
    DR = ttnn.DRAM_MEMORY_CONFIG
    res = {"args": vars(a), "runs": []}

    def dirty_l1():
        if a.no_dirty:
            return
        held, rows_ = [], 2048
        while rows_ >= 32:
            try:
                held.append(ttnn.full([1, 1, rows_, 1024], float("nan"), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                      device=mesh, memory_config=ttnn.L1_MEMORY_CONFIG))
            except Exception:
                rows_ //= 2
        ttnn.synchronize_device(mesh)
        for t in held:
            ttnn.deallocate(t)

    def dev(x, dtype):
        """x [T, w] as a TILE [1, 1, T, w]; --pad-garbage: tile padding rows hold non-finite / huge values"""
        T_, w = x.shape
        Tp = -(-T_ // 32) * 32
        if not a.pad_garbage or Tp == T_:
            return ttnn.from_torch(x.reshape(1, 1, T_, w), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh,
                                   memory_config=DR)
        junk = torch.tensor([float("nan"), float("inf"), float("-inf"), 3.0e38, -3.0e38])
        full = junk[torch.arange(Tp * w) % len(junk)].reshape(Tp, w)
        full[:T_] = x.float()
        t = ttnn.from_torch(full.reshape(1, 1, Tp, w), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh,
                            memory_config=DR)
        return ttnn.reshape(t, ttnn.Shape([1, 1, T_, w]), ttnn.Shape([1, 1, Tp, w]))

    def host(t):
        return ttnn.to_torch(t).float()

    def padded(t):
        return ttnn.get_device_tensors(t)[0].cpu().to_torch_with_padded_shape().float()

    try:
        w1 = ttnn.from_torch(torch.randn(1, E, L, H, generator=g) * 0.05, dtype=ttnn.bfloat4_b,
                             layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DR)
        w2 = ttnn.from_torch(torch.randn(1, E, H, L, generator=g) * 0.02, dtype=ttnn.bfloat4_b,
                             layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DR)
        w1, w2 = banked_experts(w1, w2)
        bias = moe_route.replicate_rows(torch.randn(EA, generator=g) * 0.1, mesh)
        off = moe_route.card_offsets(mesh, 1, E)
        nw = resid.replicate_rows(1 + 0.1 * torch.randn(L, generator=g), mesh)
        for Rr in a.rows:
            r = {"rows": Rr}
            # routing logits: the first E experts (this card) get a boost so that about half the slots are on-card
            def logits(n):
                x = torch.randn(n, EA, generator=g)
                x[:, :E] += 1.0
                return x
            lg_a, lg_b = logits(Rr), logits(Rr)
            lat_a = torch.randn(Rr, L, generator=g)
            lat_b = torch.randn(Rr, L, generator=g)
            acc_a = torch.randn(Rr, L, generator=g) * 2
            acc_b = torch.randn(Rr, L, generator=g) * 2
            if "route" in a.parts or "experts" in a.parts:
                outs = []
                for lg in (lg_a, torch.cat([lg_b, lg_a])):
                    dirty_l1()
                    ids, ws = moe_route.run(dev(lg, ttnn.float32), bias, off, k=k, e_local=E, scale=2.5)
                    outs.append((ttnn.to_torch(ids).to(torch.int64).flatten(), host(ws).flatten(), ids, ws))
                (ia, sa, ids_a, ws_a), (ib, sb, ids_b, ws_b) = outs
                S = Rr * k
                r["route"] = {"ids_eq": bool(torch.equal(ia, ib[S:])),
                              "ws_eq": bool(torch.equal(sa, sb[S:])), "on_card": int((sa != 0).sum())}
                print("route", Rr, r["route"], flush=True)
            if "experts" in a.parts:
                xo = []
                for lat, ids, ws in ((lat_a, ids_a, ws_a), (torch.cat([lat_b, lat_a]), ids_b, ws_b)):
                    dirty_l1()
                    o = experts_idx.run(dev(lat, ttnn.bfloat16), ids, ws, w1, w2, k, clamp)
                    xo.append((host(o), padded(o)))
                (oa, pa), (ob, pb) = xo
                n = oa.shape[-2]
                diff = (oa - ob[..., Rr:, :]).abs()
                r["experts"] = {"eq": bool(torch.equal(oa, ob[..., Rr:, :])),
                                "rows_eq": [bool(torch.equal(oa[..., i, :], ob[..., Rr + i, :])) for i in range(n)],
                                "max_abs": float(diff.nan_to_num(1e30).max()),
                                "finite": bool(torch.isfinite(ob).all() and torch.isfinite(oa).all()),
                                "pad_zero": [bool((pa[..., n:, :] == 0).all()), bool((pb[..., 2 * n:, :] == 0).all())]}
                print("experts", Rr, r["experts"], flush=True)
            if "norm" in a.parts:
                no = []
                for acc in (acc_a, torch.cat([acc_b, acc_a])):
                    dirty_l1()
                    o = resid.norm(dev(acc, ttnn.float32), nw)
                    no.append(host(o))
                na, nb = no
                r["norm"] = {"eq": bool(torch.equal(na, nb[..., Rr:, :])),
                             "rows_eq": [bool(torch.equal(na[..., i, :], nb[..., Rr + i, :])) for i in range(Rr)]}
                print("norm", Rr, r["norm"], flush=True)
            res["runs"].append(r)
        for T in a.same:
            r = {"same_rows": T}
            lg = torch.randn(1, EA, generator=g)
            lg[:, :E] += 1.0
            ids, ws = moe_route.run(dev(lg.expand(T, EA).contiguous(), ttnn.float32), bias, off, k=k, e_local=E, scale=2.5)
            ih, wh = ttnn.to_torch(ids).to(torch.int64).reshape(T, k), host(ws).reshape(T, k)
            r["route"] = [bool(torch.equal(ih[i], ih[0]) and torch.equal(wh[i], wh[0])) for i in range(T)]
            x = (torch.randn(1, L, generator=g) * torch.exp(torch.randn(1, L, generator=g))).expand(T, L).contiguous()
            nh = host(resid.norm(dev(x, ttnn.float32), nw)).reshape(T, L)
            r["norm"] = [bool(torch.equal(nh[i], nh[0])) for i in range(T)]
            D2 = 1024
            lw = resid.replicate_rows(1 + 0.1 * torch.randn(D2, generator=g), mesh)
            lb = resid.replicate_rows(0.1 * torch.randn(D2, generator=g), mesh)
            xl = (torch.randn(1, D2, generator=g) * torch.exp(torch.randn(1, D2, generator=g))).expand(T, D2).contiguous()
            lh = host(ln.run(dev(xl, ttnn.float32), lw, lb, 1e-6)).reshape(T, D2)
            r["ln"] = [bool(torch.equal(lh[i], lh[0])) for i in range(T)]
            print("same", T, r, flush=True)
            res["runs"].append(r)
    finally:
        R.close_mesh(mesh)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
