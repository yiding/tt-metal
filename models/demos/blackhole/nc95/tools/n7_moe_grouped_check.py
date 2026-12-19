# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N7 #2 check (simulator or card): the fused moe_grouped routed partial (tt/fused/moe_grouped.routed) against the
composed grouped path (MoELayer.experts_grouped on a stub layer) on the same device weights, latents and routes, plus
the device dispatch against q38fn's host form and both against an fp64 CPU mirror (info). Few local experts keep the simulator affordable;
expert 0 is routed by every token (multi-row-tile jobs, sub-jobs).

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n7_moe_grouped_check.py \
        --tokens 96 --experts 8 --out x.json
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def relu2(x, c=16.0):
    t = torch.tanh(x / c)
    r = torch.relu(t * c)
    return r * r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--experts", type=int, default=8, help="local experts (the card owns global 0..E-1)")
    ap.add_argument("--owned", type=int, default=3, help="owned slots per token (expert 0 always)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wscale", type=float, default=0.05)
    ap.add_argument("--columns", type=int, default=0)
    ap.add_argument("--wnoc", nargs="*", default=[], help="N12 #2: also run weight-read modes 'wnoc[:wsplit8]' "
                    "(MG.WNOC / MG.WSPLIT8) and compare them bitwise to the first run")
    ap.add_argument("--skip-composed", action="store_true", help="only the fused runs (and the --wnoc compares)")
    ap.add_argument("--banked", nargs="*", default=[], help="N16: nb1,nb2[,wnoc] configs on the banked expert layout (bitwise vs the interleaved default)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    import ttnn
    from models.demos.blackhole.nc95.tt.fused import moe_grouped as MG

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
        t0 = time.time()
        keep = {}
        o = MG.routed(d_lat, d_idx, d_rl, d_owner, d_w1, d_w2, clamp=16.0, columns=a.columns or None, keep=keep)
        dev_out = ttnn.to_torch(o).float().view(T, -1)
        res["device_s"] = time.time() - t0
        print(f"device {res['device_s']:.1f}s", flush=True)
        geo = keep["dispatch"].geo
        res["geo"] = dict(rows=geo.rows, cap_tiles=geo.cap_tiles, max_passes=geo.max_passes, columns=geo.columns,
                          cores=geo.cores, chunk=geo.chunk)
        # dispatch vs q38fn's host form (test-only import)
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused.moe_grouped import Geometry as QG, host_dispatch_passes

        qg = QG(geo.rows, E, geo.columns, geo.chunk, geo.cores, geo.cap_tiles, geo.max_passes)
        ipad = torch.full((geo.rows, K), 511, dtype=torch.int64)  # pad rows: an unowned expert
        ipad[:T] = idx
        hp = host_dispatch_passes(ipad.numpy(), owner[0].numpy(), qg)
        u = lambda t: (ttnn.to_torch(t).to(torch.int64) & 0xFFFFFFFF).numpy()  # noqa: E731
        d = keep["dispatch"]
        import numpy as np

        res["dispatch"] = {
            "row_map": bool(np.array_equal(u(d.row_map).reshape(hp.row_map.shape), hp.row_map.astype(np.int64))),
            "schedule": bool(np.array_equal(u(d.schedule).reshape(hp.schedule.shape), hp.schedule.astype(np.int64))),
            "passes": bool(np.array_equal(u(d.passes).reshape(hp.passes.shape), hp.passes.astype(np.int64))),
        }
        res["passes_used"] = int((u(d.passes).reshape(-1, 16)[:, 1] > 0).sum())
        print("dispatch", res["dispatch"], "passes used", res["passes_used"], flush=True)
        for m in a.wnoc:
            mode, _, sp = m.partition(":")
            was = (MG.WNOC, MG.WSPLIT8)
            MG.WNOC, MG.WSPLIT8 = int(mode), int(sp or MG.WSPLIT8)
            t1 = time.time()
            o2 = ttnn.to_torch(MG.routed(d_lat, d_idx, d_rl, d_owner, d_w1, d_w2, clamp=16.0,
                                         columns=a.columns or None)).float().view(T, -1)
            MG.WNOC, MG.WSPLIT8 = was
            res.setdefault("wnoc", {})[m] = {"bitwise": bool(torch.equal(o2, dev_out)),
                                             "max_abs": float((o2 - dev_out).abs().max()), "s": time.time() - t1}
            print("wnoc", m, res["wnoc"][m], flush=True)
        if a.skip_composed:
            print(json.dumps(res, indent=1), flush=True)
            if a.out:
                with open(a.out, "w") as f:
                    json.dump(res, f, indent=1)
            return
        # (a) the composed grouped path itself (MoELayer.experts_grouped on a stub layer, tp 1): dense routing over
        # 512 experts with this card's columns = rl
        from types import SimpleNamespace

        from models.demos.blackhole.nc95.tt import moe as M
        from models.demos.blackhole.nc95.tt.ops import Ops

        lay = M.MoELayer.__new__(M.MoELayer)
        lay.ops, lay.k, lay.E, lay.cfg = Ops(mesh), K, E, {}
        lay.d = SimpleNamespace(expert_hidden=MG.HIDDEN, latent=MG.LATENT, relu2_clamp=16.0, n_experts=512)
        lay.w1, lay.w2 = d_w1, d_w2
        lay._spd = ttnn.from_torch(torch.ones(1, 1, 1, E, dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                                   layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh)
        lay.ar_all = ttnn.from_torch(torch.arange(512, dtype=torch.float32).view(1, 1, 1, -1), dtype=ttnn.float32,
                                     layout=ttnn.TILE_LAYOUT, device=mesh)
        dense = torch.zeros(T, 512)
        dense[:, :E] = rl
        d_dense = dev(dense.view(1, 1, T, 512), ttnn.float32, ttnn.TILE_LAYOUT)
        was = M.FUSED_GROUPED
        M.FUSED_GROUPED = False
        comp = ttnn.to_torch(lay.experts_grouped(d_lat, d_dense, d_idx)).float().view(T, -1)
        M.FUSED_GROUPED = True  # the model's switch: experts_grouped -> experts_fused (owner built by the layer)
        # tp 1: partition = identity, width E
        via_layer = ttnn.to_torch(lay.experts_grouped(d_lat, d_rl, d_idx)).float().view(T, -1)
        M.FUSED_GROUPED = was
        res["layer_switch_equal"] = bool(torch.equal(via_layer, dev_out))
        res["layer_switch_max_abs"] = float((via_layer - dev_out).abs().max())
        again = ttnn.to_torch(MG.routed(d_lat, d_idx, d_rl, d_owner, d_w1, d_w2, clamp=16.0)).float().view(T, -1)
        res["rerun_equal"] = bool(torch.equal(again, dev_out))
        res["rerun_max_abs"] = float((again - dev_out).abs().max())
        if not res["rerun_equal"]:
            bad = ((again - dev_out).abs().max(1).values > 0).nonzero().flatten().tolist()
            res["rerun_bad_rows"] = bad[:40]
        if a.banked:
            from models.demos.blackhole.nc95.tt.fused import experts_idx as XI
            from models.demos.blackhole.nc95.tt.fused import xlayout as XL

            b1 = XL.Banked(*XL.relayout(d_w1, 1, 1, 0))
            b2 = XL.Banked(*XL.relayout(d_w2, 1, XI.Q, 0))
            nb0, bc0 = (MG.NB1, MG.NB2, MG.WNOC), MG.BANKED_CFG
            MG.BANKED_CFG = None  # the sweep's (nb1, nb2, wnoc) on both layouts
            for cfg in a.banked:
                v = [int(x) for x in cfg.split(",")]
                MG.NB1, MG.NB2 = v[0], v[1]
                MG.WNOC = v[2] if len(v) > 2 else nb0[2]
                for name, (u1, u2) in (("banked", (b1, b2)), ("interleaved", (d_w1, d_w2))):
                    ob = ttnn.to_torch(MG.routed(d_lat, d_idx, d_rl, d_owner, u1, u2, clamp=16.0)).float().view(T, -1)
                    res[f"{name}_{cfg}_equal"] = bool(torch.equal(ob, dev_out))
            MG.NB1, MG.NB2, MG.WNOC = nb0
            MG.BANKED_CFG = bc0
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
        print(json.dumps(res, indent=1), flush=True)
    finally:
        R.close_mesh(mesh)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
