"""M5 C2 step 0: cost + allocation for the dynamic cache (dynsim.py grid results), C1-calibrated cost model.

Per layer and pass, extra time over a resident layer (ms), as cost.py (C1 measured inputs: params JSON from
validation/m5-c1/cost/): CPU-only c_cut + a + b*D - r(D); cached c_cut + C(M) + max(0, dev(Hc) - host0 - C(M)) - r(D)
(floor), plus uploads x upload_ms_per_expert x exposure (1: blocking on the pass thread, 0: background).

Budgets: B MB per device per pass -> B / EXPERT_MB experts per card per pass. Per-layer budgets: every cached layer
gets u = (experts per card per pass) / (number of cached layers); the optimizer (multiple-choice knapsack over
resident / CPU / cached at f, memory = the production's resident units) is run for each u of the grid, and an
allocation is feasible when n_cached * u <= the budget.

python dyncost.py GRID.pt PARAMS.json [--budgets 8,16,32] [--exposure 1] [--warm empty|warm] [--out OUT.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cost import knapsack  # noqa: E402

EXPERT_MB = 2.7648  # one expert's w0_w1 + w2 at ring 8 (8 x (230,400 + 115,200) bytes)


def model(p):
    R = str(p["rows"])
    a, host0, dev1, dev1r = p["a_ms"][R], p["host0_ms"][R], p["dev1_ms"][R], p["dev1_res_ms"][R]
    c_cut = p["c_cut_ms"]
    rdev = lambda d: p["dev0_res_ms"] + dev1r * d / 2.0
    b = (p["delta_per_layer_ms"][R] - a - c_cut + rdev(p["mean_D"][R])) / p["mean_D"][R]
    return a, b, c_cut, host0, dev1, rdev


def costs_for(grid, p, key_fmt, exposure, rows):
    a, b, c_cut, host0, dev1, rdev = model(p)
    up = p["upload_ms_per_expert"] * exposure
    out = {}
    for layer, res in grid["layers"].items():
        sel = grid["meta"]["rows"] == rows
        D = res["D"][sel].astype(float)
        e = {"cpu": float((c_cut + a + b * D - rdev(D)).mean()), "cache": {}, "hit": {}, "uploads": {}}
        for f in grid["fracs"]:
            r = res.get(key_fmt.format(f=f))
            if r is None:
                continue
            H, Hc, U = (x[sel].astype(float) for x in r)
            M = D - H
            cpu = (M > 0.5) * (a + b * M)
            dev = p["dev0_ms"] + dev1 * Hc + p["launch_ms"]
            cost = np.maximum(c_cut + cpu + np.maximum(0.0, dev - host0 - cpu) - rdev(D), p["cut_floor_ms"])
            e["cache"][f] = float((cost + up * U).mean())
            e["hit"][f] = float(H.sum() / D.sum())
            e["uploads"][f] = float(U.mean())
        out[layer] = e
    return out


def evaluate(costs, picks):
    return sum(costs[l]["cpu"] if v == "cpu" else costs[l]["cache"][float(v[5:])] for l, v in picks.items() if v != "res")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid")
    ap.add_argument("params")
    ap.add_argument("--budgets", default="8,16,32")
    ap.add_argument("--exposure", type=float, default=1.0)
    ap.add_argument("--warm", default="empty")
    ap.add_argument("--rules", default=None)
    ap.add_argument("--out")
    args = ap.parse_args()
    grid = torch.load(args.grid, weights_only=False)
    p = json.load(open(args.params))
    rows = p["rows"]
    nres = p["resident_backbone"]
    layers = sorted(grid["layers"])
    base_picks = {l: ("res" if l < nres else "cpu") for l in layers}
    report = {"params": args.params, "grid": args.grid, "exposure": args.exposure, "warm": args.warm, "results": []}

    def run(label, key_fmt, budget_card=None, u=None):
        c = costs_for(grid, p, key_fmt, args.exposure, rows)
        base = evaluate(c, base_picks)
        total, picks = knapsack(c, nres)
        cached = {l: float(v[5:]) for l, v in picks.items() if v.startswith("cache")}
        n_c = len(cached)
        upl = sum(c[l]["uploads"][f] for l, f in cached.items())
        hit = float(np.mean([c[l]["hit"][f] for l, f in cached.items()])) if cached else 0.0
        rec = {"label": label, "u": u, "budget_card": budget_card, "saving_ms": base - total, "base_ms": base,
               "resident": sum(v == "res" for v in picks.values()), "cpu": sum(v == "cpu" for v in picks.values()),
               "cached": n_c, "fracs": {str(l): f for l, f in sorted(cached.items())}, "uploads_per_pass": upl,
               "upload_mb_per_card": upl * EXPERT_MB / 2, "mean_hit": hit,
               "feasible": budget_card is None or n_c * u <= budget_card + 1e-9}
        report["results"].append(rec)
        return rec

    w = args.warm
    stat = run("static(frozen warm)", "static@{f}/warm") if any(f"static@{grid['fracs'][0]}/warm" in r and r[f"static@{grid['fracs'][0]}/warm"] is not None for r in grid["layers"].values()) else None
    if stat:
        print(f"static (cross-run warm set, frozen): -{stat['saving_ms']:.2f} ms/pass | res {stat['resident']} cached {stat['cached']} hit {stat['mean_hit']:.3f}")
    rules = args.rules.split(",") if args.rules else list(grid["rules"]) + (["w8r"] if w == "warm" else [])
    for budget in (float(x) for x in args.budgets.split(",")):
        bc = budget / EXPERT_MB
        for rule in rules:
            best = None
            for u in grid["us"]:
                fmt = "w8@{f}/u%s/reset" % u if rule == "w8r" else "%s@{f}/u%s/%s" % (rule, u, w)
                rec = run(f"{rule} {budget:g}MB", fmt, bc, u)
                if rec["feasible"] and (best is None or rec["saving_ms"] > best["saving_ms"]):
                    best = rec
            if best:
                print(f"{budget:4g} MB/dev/pass ({bc:.1f}/card) {rule:5s} u={best['u']:<6g} -{best['saving_ms']:.2f} ms/pass | res "
                      f"{best['resident']} cpu {best['cpu']} cached {best['cached']} | hit {best['mean_hit']:.3f} | "
                      f"{best['uploads_per_pass']:.1f} uploads/pass ({best['upload_mb_per_card']:.1f} MB/card) | fracs "
                      + ",".join(f"{k}:{v:g}" for k, v in best["fracs"].items()))
            else:
                print(f"{budget:4g} MB {rule}: no feasible u")
    if args.out:
        json.dump(report, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
