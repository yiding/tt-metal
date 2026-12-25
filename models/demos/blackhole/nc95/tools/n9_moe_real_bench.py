# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N9 #2 bench on real routing (card, TP2): one prefill of a bench prompt with the fused MoE path, every `--stride`-th
moe_grouped.routed call captured (its latents, top-k ids, routing weights and the layer's own expert weights), then
per captured call the grouped GEMM (moe_grouped.gemm, pass 0) timed per knob config ``nb1,nb2,rmax,fidelity,probe[,split[,rot[,wnoc[,wsplit8]]]]]``
(as tools/n9_moe_gemm_bench.py) and the whole routed() call at the first config, wall per call with a mesh sync.
Non-probe configs' sorted rows are checked bitwise against the first config. Per call also the routing shape on each
card (owned pairs, row tiles, the largest expert).

    run_py.sh n9_moe_real_bench --id ctx8k --stride 7 --configs 4,2,2,hifi4,0 4,2,2,hifi3,0 --out x.json
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R

PROMPTS = "/data/q38fn-ws/validation/nc95-n4/bench_prompts.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default=PROMPTS)
    ap.add_argument("--id", default="ctx8k")
    ap.add_argument("--seg", type=int, default=2048)
    ap.add_argument("--stride", type=int, default=7)
    ap.add_argument("--configs", nargs="+", default=["4,2,2,hifi4,0"])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--calls", type=int, nargs="*", help="capture only these routed calls (default: every stride-th)")
    ap.add_argument("--max-ctx", type=int, default=33792)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    prompts = {p["id"]: p for p in json.load(open(a.prompts))}
    toks = prompts[a.id]["tokens"]
    res = {"args": vars(a), "load_start": load_avg(), "calls": []}
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt import fused as F
    from models.demos.blackhole.nc95.tt.fused import moe_grouped as MG
    from models.demos.blackhole.nc95.tt.model import NC95Device

    MG.BANKED_CFG = None  # N16: the configs below set NB1 / NB2 / WNOC on the banked layout too
    fid = {"hifi4": ttnn.MathFidelity.HiFi4, "hifi3": ttnn.MathFidelity.HiFi3, "hifi2": ttnn.MathFidelity.HiFi2, "lofi": ttnn.MathFidelity.LoFi}
    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx, load_mtp=False)
        st = m.new_state(mtp=False)
        orig = MG.routed
        cap = []
        count = [0]

        def hook(lat, idx, rl, owner, w1, w2, **kw):
            if (count[0] in a.calls) if a.calls else (count[0] % a.stride == 0):
                cap.append(dict(n=count[0], lat=ttnn.clone(lat), idx=ttnn.clone(idx), rl=ttnn.clone(rl), owner=owner,
                                w1=w1, w2=w2, clamp=kw["clamp"]))
            count[0] += 1
            return orig(lat, idx, rl, owner, w1, w2, **kw)

        MG.routed = hook
        m.reset_state(st)
        tb = time.time()
        m.prefill(toks, st, seg=a.seg)
        res["prefill_s"] = time.time() - tb
        MG.routed = orig
        res["routed_calls"] = count[0]
        print(f"prefill {res['prefill_s']:.1f}s, {count[0]} routed calls, {len(cap)} captured", flush=True)
        g = mesh.compute_with_storage_grid_size()
        cols = g.x * g.y
        dev0 = lambda t: ttnn.get_device_tensors(t)  # noqa: E731
        for c in cap:
            T = int(tuple(c["lat"].shape)[-2])
            E = int(tuple(c["w1"].shape)[1])
            idx_h = ttnn.to_torch(dev0(c["idx"])[0]).to(torch.int64).view(T, -1)[:, : MG.TOP_K]
            own_h = [ttnn.to_torch(t).to(torch.int64).view(-1) for t in dev0(c["owner"])]
            shape = []
            for o in own_h:
                loc = torch.cumsum(o, 0) - 1
                sel = o[idx_h] != 0
                per_e = torch.bincount(loc[idx_h[sel]], minlength=E)
                shape.append({"pairs": int(sel.sum()), "row_tiles": int((-(-per_e // 32)).sum()),
                              "max_rows": int(per_e.max()), "experts_ge_3_tiles": int((per_e > 64).sum())})
            r = {"call": c["n"], "T": T, "cards": shape, "configs": []}
            geo = MG.geometry(T, local_experts=E, columns=cols)
            lat_rm = ttnn.to_layout(c["lat"], ttnn.ROW_MAJOR_LAYOUT)
            disp = {}

            def get_d(key):
                if key not in disp:
                    MG.SPLIT = key[1]
                    disp[key] = MG.dispatch(c["idx"], c["owner"], geo)
                    MG.SPLIT = False
                return disp[key]
            ref = None
            for cfg in a.configs:
                nb1, nb2, rmax, fd, probe, *sp = cfg.split(",")
                MG.NB1, MG.NB2, MG.RMAX, MG.PROBE, MG.FIDELITY = int(nb1), int(nb2), int(rmax), int(probe), fid[fd]
                MG.SPLIT = bool(sp and int(sp[0]))
                d = get_d((int(rmax), MG.SPLIT))
                MG.SPLIT = False
                MG.ROT = len(sp) > 1 and sp[1] == "1"
                MG.WNOC = int(sp[2]) if len(sp) > 2 else 0  # N12 #2: weight reads on NoC1
                MG.WSPLIT8 = int(sp[3]) if len(sp) > 3 else 4
                out = ttnn.zeros((1, 1, geo.cap_rows, MG.LATENT), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                 device=mesh)  # zeroed: pad rows are never written
                print(f"call {c['n']} config {cfg}", flush=True)  # N16: a hang names its config
                MG.gemm(lat_rm, d, c["rl"], c["w1"], c["w2"], out, pass_index=0, clamp=c["clamp"])
                ttnn.synchronize_device(mesh)
                ts = []
                for _ in range(a.reps):
                    tb = time.perf_counter()
                    MG.gemm(lat_rm, d, c["rl"], c["w1"], c["w2"], out, pass_index=0, clamp=c["clamp"])
                    ttnn.synchronize_device(mesh)
                    ts.append(round((time.perf_counter() - tb) * 1e3, 3))
                cr = {"config": cfg, "ms": sorted(ts)}
                if int(probe) == 0:
                    o = torch.cat([ttnn.to_torch(t) for t in dev0(out)])
                    if ref is None:
                        ref = o
                    else:
                        cr["bitwise_vs_first"] = bool(torch.equal(o, ref))
                r["configs"].append(cr)
                ttnn.deallocate(out)
            MG.NB1, MG.NB2, MG.RMAX, MG.PROBE, MG.ROT = 4, 2, 2, 0, False
            MG.FIDELITY = fid["hifi4"]
            nb1, nb2, rmax, fd, _, *sp = a.configs[0].split(",")
            MG.NB1, MG.NB2, MG.RMAX, MG.FIDELITY = int(nb1), int(nb2), int(rmax), fid[fd]
            MG.SPLIT = bool(sp and int(sp[0]))
            MG.ROT = len(sp) > 1 and sp[1] == "1"
            MG.WNOC = int(sp[2]) if len(sp) > 2 else 0
            MG.WSPLIT8 = int(sp[3]) if len(sp) > 3 else 4
            ts = []
            for k in range(a.reps + 1):
                tb = time.perf_counter()
                o = MG.routed(c["lat"], c["idx"], c["rl"], c["owner"], c["w1"], c["w2"], clamp=c["clamp"])
                ttnn.synchronize_device(mesh)
                if k:
                    ts.append(round((time.perf_counter() - tb) * 1e3, 3))
                ttnn.deallocate(o)
            r["routed_ms"] = sorted(ts)
            MG.NB1, MG.NB2, MG.RMAX, MG.FIDELITY, MG.SPLIT, MG.ROT = 4, 2, 2, fid["hifi4"], False, False
            MG.WNOC, MG.WSPLIT8 = 0, 4
            print(json.dumps(r), flush=True)
            res["calls"].append(r)
            for dd in disp.values():
                for t in (dd.row_map, dd.sorted_tokens, dd.schedule, dd.passes):
                    ttnn.deallocate(t)
            ttnn.deallocate(lat_rm)
        for cfg in a.configs:
            v = [min(x["ms"]) for r in res["calls"] for x in r["configs"] if x["config"] == cfg]
            res.setdefault("mean_min_ms", {})[cfg] = sum(v) / len(v)
        v = [min(r["routed_ms"]) for r in res["calls"]]
        res["mean_routed_ms"] = sum(v) / len(v)
        print(json.dumps({"mean_min_ms": res["mean_min_ms"], "mean_routed_ms": res["mean_routed_ms"]}), flush=True)
    finally:
        res["load_end"] = load_avg()
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
        R.close_mesh(mesh)


if __name__ == "__main__":
    main()
