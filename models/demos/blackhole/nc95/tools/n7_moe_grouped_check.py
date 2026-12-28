# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N7 #2 check (simulator or card): the fused moe_grouped routed partial (tt/fused/moe_grouped.routed, weights in the
banks) against the composed grouped path (MoELayer.experts_grouped on a stub layer, the same weights interleaved) for the
same latents and routes, and both against an fp64 CPU mirror. The two aren't bitwise the same (the composed gather splits
rows into bf16 halves): the limits are those of N7's runs, with room. Few local experts keep the simulator affordable; expert 0
is routed by every token (jobs of several row tiles). The fused path alone, all sizes: moe_grouped_rust_routed.py.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n7_moe_grouped_check.py \\
        --tokens 96 --experts 32 --out x.json
"""

import argparse
import json
import sys
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R


# against the composed path: the largest difference in a row, relative to the row's largest number (measured 6.3e-6), and how many
# numbers are the same as bf16 (0.998); against fp64: relative to the largest number of all (1.7e-3)
ROW, BF16, F64 = 2e-5, 0.99, 3e-3


def relu2(x, c=16.0):
    t = torch.tanh(x / c)
    r = torch.relu(t * c)
    return r * r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--experts", type=int, default=32, help="local experts, a multiple of 32 (the card owns global 0..E-1)")
    ap.add_argument("--owned", type=int, default=3, help="owned slots per token (expert 0 always)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wscale", type=float, default=0.05)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    import ttnn
    from models.demos.blackhole.nc95.tt.fused import experts_idx as XI, moe_grouped as MG, xlayout as XL

    g = torch.Generator().manual_seed(a.seed)
    T, E, K = a.tokens, a.experts, MG.TOP_K
    lat = (torch.randn(T, MG.LATENT, generator=g) * 2.0).bfloat16()
    idx = torch.zeros(T, K, dtype=torch.int64)
    for t in range(T):
        own = [0] + (1 + torch.randperm(E - 1, generator=g)[: a.owned - 1]).tolist()
        rest = (E + torch.randperm(512 - E, generator=g)[: K - len(own)]).tolist()
        ids = own + rest
        perm = torch.randperm(K, generator=g)
        idx[t] = torch.tensor(ids)[perm]
    rl = torch.zeros(T, E)
    for t in range(T):
        for j in range(K):
            e = int(idx[t, j])
            if e < E:
                rl[t, e] = float(torch.rand(1, generator=g)) * 0.5 + 0.05
    w1 = torch.randn(1, E, MG.LATENT, MG.HIDDEN, generator=g) * a.wscale
    w2 = torch.randn(1, E, MG.HIDDEN, MG.LATENT, generator=g) * a.wscale

    mesh = R.open_mesh(1)
    res = {"tokens": T, "experts": E, "owned": a.owned}
    try:
        dev = lambda x, dt, lay: ttnn.from_torch(x, dtype=dt, layout=lay, device=mesh)  # noqa: E731
        t0 = time.time()
        d_w1 = dev(w1, ttnn.bfloat4_b, ttnn.TILE_LAYOUT)
        d_w2 = dev(w2, ttnn.bfloat4_b, ttnn.TILE_LAYOUT)
        q1 = ttnn.to_torch(d_w1).float()[0]
        q2 = ttnn.to_torch(d_w2).float()[0]
        d_lat = dev(lat.view(1, 1, T, -1), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        d_idx = dev(idx.view(1, 1, T, K).to(torch.int32), ttnn.uint16, ttnn.TILE_LAYOUT)
        d_rl = dev(rl.view(1, 1, T, E), ttnn.float32, ttnn.TILE_LAYOUT)
        owner = torch.zeros(1, 512, dtype=torch.int32)
        owner[0, :E] = 1
        d_owner = dev(owner, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT)
        res["upload_s"] = time.time() - t0
        grid = mesh.compute_with_storage_grid_size()
        res["grid"] = [grid.x, grid.y]
        print(f"grid {grid.x}x{grid.y} upload {res['upload_s']:.1f}s", flush=True)
        b_w1, b_w2 = XL.Banked(*XL.relayout(d_w1, 1, 1, 0)), XL.Banked(*XL.relayout(d_w2, 1, XI.Q, 0))
        t0 = time.time()
        fused = lambda: ttnn.to_torch(MG.routed(d_lat, d_idx, d_rl, d_owner, b_w1, b_w2, clamp=16.0)).float().view(T, -1)  # noqa: E731
        dev_out = fused()
        res["device_s"] = time.time() - t0
        print(f"device {res['device_s']:.1f}s", flush=True)
        # (a) the composed grouped path itself (MoELayer.experts_grouped on a stub layer, tp 1): dense routing over
        # 512 experts with this card's columns = rl
        from types import SimpleNamespace

        from models.demos.blackhole.nc95.tt import moe as M
        from models.demos.blackhole.nc95.tt.ops import Ops

        lay = M.MoELayer.__new__(M.MoELayer)
        lay.ops, lay.k, lay.E, lay.cfg = Ops(mesh), K, E, {}
        lay.d = SimpleNamespace(expert_hidden=MG.HIDDEN, latent=MG.LATENT, relu2_clamp=16.0, n_experts=512)
        lay.w1, lay.w2, lay.banked, lay.streamed = d_w1, d_w2, False, False
        lay._spd = ttnn.from_torch(torch.ones(1, 1, 1, E, dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                                   layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh)
        lay.ar_all = ttnn.from_torch(torch.arange(512, dtype=torch.float32).view(1, 1, 1, -1), dtype=ttnn.float32,
                                     layout=ttnn.TILE_LAYOUT, device=mesh)
        dense = torch.zeros(T, 512)
        dense[:, :E] = rl
        d_dense = dev(dense.view(1, 1, T, 512), ttnn.float32, ttnn.TILE_LAYOUT)
        comp = ttnn.to_torch(lay.experts_grouped(d_lat, d_dense, d_idx)).float().view(T, -1)
        lay.w1, lay.w2, lay.banked = b_w1, b_w2, True  # as in the model: experts_grouped -> experts_fused (owner built by the layer)
        # tp 1: partition = identity, width E
        via_layer = ttnn.to_torch(lay.experts_grouped(d_lat, d_rl, d_idx)).float().view(T, -1)
        res["layer_switch_equal"] = bool(torch.equal(via_layer, dev_out))
        res["layer_switch_max_abs"] = float((via_layer - dev_out).abs().max())
        again = fused()
        res["rerun_equal"] = bool(torch.equal(again, dev_out))
        res["rerun_max_abs"] = float((again - dev_out).abs().max())
        if not res["rerun_equal"]:
            bad = ((again - dev_out).abs().max(1).values > 0).nonzero().flatten().tolist()
            res["rerun_bad_rows"] = bad[:40]
        # (b) CPU mirror of the arithmetic (torch fp32 matmuls; the device's fp32 accumulation is not IEEE, info only)
        ref = torch.zeros(T, MG.LATENT, dtype=torch.float64)
        for e in range(E):
            toks = [t for t in range(T) if (idx[t] == e).any()]
            if toks:
                h = (lat[toks].float() @ q1[e]).bfloat16().float()
                o64 = relu2(h).bfloat16().double() @ q2[e].double()
                for i, t in enumerate(toks):
                    ref[t] += float(rl[t, e]) * o64[i]
        scale = float(comp.abs().max())
        diff = (dev_out - comp).abs()
        res["ref_scale"] = scale
        res["fused_vs_composed_max_abs"] = float(diff.max())
        res["fused_vs_composed_max_rel_row"] = float((diff.max(1).values / comp.abs().max(1).values.clamp_min(1e-30)).max())
        res["fused_vs_composed_bitwise_frac"] = float((dev_out == comp).float().mean())
        bf = lambda x: x.float().bfloat16()  # noqa: E731
        res["fused_vs_composed_bf16_equal_frac"] = float((bf(dev_out) == bf(comp)).float().mean())
        res["fused_vs_cpu_f64_max_abs"] = float((dev_out.double() - ref).abs().max())
        res["composed_vs_cpu_f64_max_abs"] = float((comp.double() - ref).abs().max())
        res["ok"] = (res["layer_switch_equal"] and res["rerun_equal"] and res["fused_vs_composed_max_rel_row"] <= ROW
                     and res["fused_vs_composed_bf16_equal_frac"] >= BF16 and res["fused_vs_cpu_f64_max_abs"] <= F64 * scale)
        print(json.dumps(res, indent=1), flush=True)
    finally:
        R.close_mesh(mesh)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    print("OK" if res["ok"] else "FAIL", flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
