"""Evaluate a global-budget dynsim run (dynsim.py global) with the C1-calibrated cost model, vs the per-layer-budget
result of the same allocation. usage: dynglobal_eval.py GLOBAL.pt PARAMS.json EXPOSURE"""
import json, sys
import numpy as np, torch
sys.path.insert(0, __import__("os").path.dirname(__file__))
from dyncost import model, EXPERT_MB
g = torch.load(sys.argv[1], weights_only=False); p = json.load(open(sys.argv[2])); x = float(sys.argv[3])
a, b, c_cut, host0, dev1, rdev = model(p)
rows = g["meta"]["rows"] == p["rows"]
nres = p["resident_backbone"]
alloc = {int(k): v for k, v in g["alloc"].items()}
tot_base = tot = 0.0; ups = 0.0; hits = []
for l in range(48):
    if l in g["layers"]:
        D = g["layers"][l]["D"][rows].astype(float)
    else:
        continue
for l, ent in g["layers"].items():
    D = ent["D"][rows].astype(float); H, Hc, U = (v[rows].astype(float) for v in ent["res"])
    M = D - H; cpu = (M > 0.5) * (a + b * M); dev = p["dev0_ms"] + dev1 * Hc + p["launch_ms"]
    cost = np.maximum(c_cut + cpu + np.maximum(0, dev - host0 - cpu) - rdev(D), p["cut_floor_ms"]) + p["upload_ms_per_expert"] * x * U
    tot += cost.mean(); ups += U.mean(); hits.append(H.sum() / D.sum())
print(f"{sys.argv[1]}: cached-layer cost {tot:.2f} ms/pass, uploads {ups:.1f}/pass ({ups*EXPERT_MB/2:.1f} MB/card), mean hit {np.mean(hits):.3f}")
