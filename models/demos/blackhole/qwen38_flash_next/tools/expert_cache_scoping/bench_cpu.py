"""D33 CPU MoE cost vs distinct experts at the verify shapes (R = 5 / 10 rows), with partial (miss-only) expert sets.

Real routing windows (a D33 capture: --capture calls-*.npz dir, verify calls of R rows) or the expert-balance capture.
Each call keeps a random subset of M of the window's distinct experts (the "misses"): an entry whose expert is not kept
gets a kept expert's id and score 0 (so the distinct set read by the kernel is exactly the kept set; the real cache
build would drop those entries). Layers rotate (16 layers, a 300 us busy gap between calls) like D11's bound.py, so
the expert bytes come from DRAM. Prints the per-M median and an affine fit t = a + b * M for each R.

PYTHONPATH=<ws> python bench_cpu.py [--rows 5 10] [--json out.json]
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics
import time

import numpy as np
import torch

from models.demos.blackhole.qwen38_flash_next.cpu.moe import Qwen38CpuMoE

ROOT = "/data/models/qwen38-cache/caches/bf4-pairs/16734777e25681e34d99f240ec684618b16cc93f71749215832aa6929c3f078a"


def loadavg():
    return " ".join(open("/proc/loadavg").read().split()[:3])


def windows_from_capture(path, R, layers):
    out = {layer: [] for layer in layers}
    for f in sorted(glob.glob(f"{path}/calls-*.npz")):
        d = np.load(f)
        hdr, ids = d["hdr"], d["ids"]
        off = np.concatenate([[0], np.cumsum(hdr[:, 2])])
        for i, (t, layer, rows, _, _) in enumerate(hdr):
            if rows == R and layer in out and len(out[layer]) < 400:
                out[layer].append(torch.from_numpy(ids[off[i]: off[i + 1]].astype(np.int32)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=list(range(32, 48)))
    ap.add_argument("--rows", type=int, nargs="+", default=[5, 10])
    ap.add_argument("--keep", type=int, nargs="+", default=[1, 2, 4, 8, 12, 16, 20, 25, 30, 35, 40, 50, 60, 70])
    ap.add_argument("--reps", type=int, default=24)
    ap.add_argument("--gap-us", type=float, default=300.0)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--capture", default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    print("loadavg start", loadavg(), flush=True)
    g = torch.Generator().manual_seed(33)
    fe = Qwen38CpuMoE(ROOT, layers=args.layers, threads=args.threads)
    if args.capture is None:
        cap = torch.load("/data/q38fn-ws/validation/expert-balance/captures/long4096.pt")["idx"]
    results = {"load_start": loadavg(), "rows": {}}
    for R in args.rows:
        if args.capture:
            wins = windows_from_capture(args.capture, R, args.layers)
        else:
            S = cap.shape[1]
            wins = {layer: [cap[layer, s: s + R].to(torch.int32) for s in
                            torch.randint(0, S - R, (400,), generator=g).tolist()] for layer in args.layers}
        hidden = torch.randn(R, 2560).to(torch.bfloat16)
        out = torch.empty(R, 2560)
        per = {}
        plans = []
        for rep in range(args.reps + 2):
            for M in args.keep:
                for layer in args.layers:
                    w = wins[layer][int(torch.randint(0, len(wins[layer]), (1,), generator=g))]
                    ex = w.unique()
                    if len(ex) < M:
                        continue
                    keep = ex[torch.randperm(len(ex), generator=g)[:M]]
                    mask = torch.isin(w, keep)
                    idx = w.clone()
                    sc = (torch.rand(R, 10, generator=g) + 0.05)
                    sc = sc / sc.sum(1, keepdim=True)
                    sc[~mask] = 0.0
                    fill = keep[torch.randint(0, M, (R, 10), generator=g)].to(torch.int32)
                    idx[~mask] = fill[~mask]
                    plans.append((rep, M, layer, idx, sc.float(), len(idx.unique())))
        order = torch.randperm(len(plans), generator=g).tolist()
        fe.wake()
        for i in order:
            rep, M, layer, idx, sc, distinct = plans[i]
            tg = time.perf_counter()
            while time.perf_counter() - tg < args.gap_us * 1e-6:
                pass
            t1 = time.perf_counter()
            fe.routed(layer, hidden, idx, sc, out=out)
            dt = time.perf_counter() - t1
            assert distinct == M
            if rep >= 2:
                per.setdefault(M, []).append(dt * 1e6)
        Ms = sorted(per)
        med = [statistics.median(per[m]) for m in Ms]
        b, a = np.polyfit(Ms, med, 1)
        results["rows"][R] = {"median_us": dict(zip(Ms, med)), "fit_a_us": a, "fit_b_us_per_expert": b,
                              "n": {m: len(per[m]) for m in Ms}}
        print(f"R={R}: " + " ".join(f"{m}:{v:.0f}" for m, v in zip(Ms, med)) + f" | fit {a:.1f} + {b:.2f}*M us"
              f" | load {loadavg()}", flush=True)
    results["load_end"] = loadavg()
    if args.json:
        open(args.json, "w").write(json.dumps(results, indent=1))
    fe.close()


if __name__ == "__main__":
    main()
