# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N9 #2 bench (card): the fused moe_grouped GEMM (tt/fused/moe_grouped.gemm) per call at a model-sized row group
(256 local bfp4_b experts, uniform random top-10 over 512 experts, so ~5 owned slots per token), over knob configs
``nb1,nb2,rmax,fidelity,probe[,split[,rot]]`` (probe 1: no weight reads, probe 2: no GEMM math; timing only). Each non-probe config's
sorted rows are compared bit for bit against the first config's. Wall time per call with a device sync, after one
warm-up (compile) call.

    tt-hw python models/demos/blackhole/nc95/tools/n9_moe_gemm_bench.py --tokens 2048 \
        --configs 4,2,2,hifi4,0 4,2,2,hifi4,1 4,2,2,hifi4,2 --out x.json
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, nargs="+", default=[2048])
    ap.add_argument("--experts", type=int, default=256)
    ap.add_argument("--configs", nargs="+", default=["4,2,2,hifi4,0"])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--routed", action="store_true", help="also time the whole routed() call at the first config")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    import ttnn
    from models.demos.blackhole.nc95.tt.fused import moe_grouped as MG

    E, K = a.experts, MG.TOP_K
    g = torch.Generator().manual_seed(a.seed)
    mesh = R.open_mesh(1)
    res = {"experts": E, "runs": []}
    try:
        t0 = time.time()
        # weights: one random 16-expert block repeated (timing only; the GEMM's cost is data-independent)
        blk = E if E <= 16 else 16
        w1h = (torch.randn(1, blk, MG.LATENT, MG.HIDDEN, generator=g) * 0.05).bfloat16()
        w2h = (torch.randn(1, blk, MG.HIDDEN, MG.LATENT, generator=g) * 0.05).bfloat16()
        d1 = ttnn.from_torch(w1h, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=mesh)
        d2 = ttnn.from_torch(w2h, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=mesh)
        try:
            w1 = ttnn.concat([d1] * (E // blk), dim=1) if E > blk else d1
            w2 = ttnn.concat([d2] * (E // blk), dim=1) if E > blk else d2
        except Exception as ex:  # noqa: BLE001 (fallback: host repeat + upload)
            print("device concat failed, host repeat:", ex, flush=True)
            rep = lambda h: h.repeat(1, E // blk, 1, 1)  # noqa: E731
            w1 = ttnn.from_torch(rep(w1h), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=mesh)
            w2 = ttnn.from_torch(rep(w2h), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=mesh)
        res["upload_s"] = time.time() - t0
        print(f"weights {tuple(w1.shape)} {tuple(w2.shape)} {res['upload_s']:.1f}s", flush=True)
        owner = torch.zeros(1, 512, dtype=torch.int32)
        owner[0, :E] = 1
        d_owner = ttnn.from_torch(owner, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh)
        grid = mesh.compute_with_storage_grid_size()
        cols = grid.x * grid.y
        res["grid"] = [grid.x, grid.y]
        for T in a.tokens:
            lat = (torch.randn(T, MG.LATENT, generator=g) * 2.0).bfloat16()
            idx = torch.stack([torch.randperm(512, generator=g)[:K] for _ in range(T)])
            rl = torch.zeros(T, E)
            m = idx < E
            rl[m.nonzero()[:, 0], idx[m]] = torch.rand(int(m.sum()), generator=g) * 0.5 + 0.05
            d_lat = ttnn.from_torch(lat.view(1, 1, T, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh)
            d_idx = ttnn.from_torch(idx.view(1, 1, T, K).to(torch.int32), dtype=ttnn.uint16, layout=ttnn.TILE_LAYOUT,
                                    device=mesh)
            d_rl = ttnn.from_torch(rl.view(1, 1, T, E), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh)
            geo = MG.geometry(T, local_experts=E, columns=cols)
            disp = {}

            def get_d(split):
                if split not in disp:
                    MG.SPLIT = bool(split)
                    disp[split] = MG.dispatch(d_idx, d_owner, geo)
                    MG.SPLIT = False
                return disp[split]

            d = get_d(0)
            lat_rm = ttnn.to_layout(d_lat, ttnn.ROW_MAJOR_LAYOUT)
            per_e = torch.bincount(idx[m], minlength=E)
            tiles = int((-(-per_e // 32)).sum())
            info = {"tokens": T, "owned_pairs": int(m.sum()), "row_tiles": tiles, "max_expert_rows": int(per_e.max()),
                    "passes": geo.max_passes, "columns": cols}
            print(info, flush=True)
            ref = None
            for c in a.configs:
                nb1, nb2, rmax, fid, probe, *sp = c.split(",")
                MG.NB1, MG.NB2, MG.RMAX, MG.PROBE = int(nb1), int(nb2), int(rmax), int(probe)
                d = get_d(int(sp[0]) * int(rmax) if sp else 0)
                MG.ROT = len(sp) > 1 and sp[1] == "1"
                MG.FIDELITY = {"hifi4": ttnn.MathFidelity.HiFi4, "hifi3": ttnn.MathFidelity.HiFi3,
                               "hifi2": ttnn.MathFidelity.HiFi2}[fid]
                out = F_alloc(MG, geo, mesh)
                MG.gemm(lat_rm, d, d_rl, w1, w2, out, pass_index=0, clamp=16.0)
                ttnn.synchronize_device(mesh)
                ts = []
                for _ in range(a.reps):
                    tb = time.perf_counter()
                    MG.gemm(lat_rm, d, d_rl, w1, w2, out, pass_index=0, clamp=16.0)
                    ttnn.synchronize_device(mesh)
                    ts.append((time.perf_counter() - tb) * 1e3)
                r = dict(info, config=c, ms=sorted(ts), ms_min=min(ts), ms_med=sorted(ts)[len(ts) // 2])
                if int(probe) == 0:
                    o = ttnn.to_torch(out).view(-1, MG.LATENT)
                    live = torch.zeros(o.shape[0], dtype=torch.bool)
                    sched = (ttnn.to_torch(get_d(0).schedule).to(torch.int64) & 0xFFFFFFFF).view(cols, -1)
                    for col in range(cols):
                        nj = int(sched[col, 0])
                        for j in range(nj):
                            first, n = int(sched[col, 2 + 3 * j + 1]), int(sched[col, 2 + 3 * j + 2])
                            live[first * 32: first * 32 + n] = True
                    o = o[live]
                    if ref is None:
                        ref = o
                        r["ref"] = True
                    else:
                        r["bitwise_vs_first"] = bool(torch.equal(o, ref))
                        r["max_abs_vs_first"] = float((o.float() - ref.float()).abs().max())
                    r["finite"] = bool(torch.isfinite(o).all())
                print(json.dumps(r), flush=True)
                res["runs"].append(r)
                ttnn.deallocate(out)
            MG.NB1, MG.NB2, MG.RMAX, MG.PROBE, MG.ROT = 4, 2, 2, 0, False
            if a.routed:
                nb1, nb2, rmax, fid, probe, *sp = a.configs[0].split(",")
                MG.SPLIT = bool(sp and int(sp[0]))
                MG.ROT = len(sp) > 1 and sp[1] == "1"
                MG.NB1, MG.NB2, MG.RMAX = int(nb1), int(nb2), int(rmax)
                MG.routed(d_lat, d_idx, d_rl, d_owner, w1, w2, clamp=16.0)
                ttnn.synchronize_device(mesh)
                ts = []
                for _ in range(a.reps):
                    tb = time.perf_counter()
                    o = MG.routed(d_lat, d_idx, d_rl, d_owner, w1, w2, clamp=16.0)
                    ttnn.synchronize_device(mesh)
                    ts.append((time.perf_counter() - tb) * 1e3)
                    ttnn.deallocate(o)
                MG.SPLIT = MG.ROT = False
                r = dict(info, config="routed:" + a.configs[0], ms=sorted(ts), ms_min=min(ts))
                print(json.dumps(r), flush=True)
                res["runs"].append(r)
            for dd in disp.values():
                for t in (dd.row_map, dd.sorted_tokens, dd.schedule, dd.passes):
                    ttnn.deallocate(t)
            for t in (lat_rm, d_lat, d_idx, d_rl):
                ttnn.deallocate(t)
    finally:
        if a.out:
            with open(a.out, "w") as f:
                json.dump(res, f, indent=1)
        R.close_mesh(mesh)


def F_alloc(MG, geo, mesh):
    import ttnn

    from models.demos.blackhole.nc95.tt import fused as F

    return F.allocate((1, 1, geo.cap_rows, MG.LATENT), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh)


if __name__ == "__main__":
    main()
