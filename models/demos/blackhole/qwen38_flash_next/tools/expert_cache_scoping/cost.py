"""D33 cost model + allocation optimizer over sim.py results.

Per layer and pass, the extra pass time over a resident layer (ms):
  CPU-only : c_cut + a + b * D - r(D)                  (D distinct experts of the pass; r(D) = dev0_res + dev1_res * D/2
                                                       is the resident layer's device MoE the cut replaces)
  cached   : max(floor, c_cut + C(M) + max(0, dev(Hc) + launch - host0 - C(M)) - r(D)) + up * U
             M = D - H misses, C(M) = [M > 0] * (a + b * M) the CPU call; the device hit call (launched before the CPU
             call) overlaps the host's cut window host0 + C(M); an all-hit pass still cuts (the trace segment boundary
             is fixed) but skips the CPU call
  resident : 0
c_cut is calibrated so that the CPU-only cost at mean(D) equals the measured pass time per resident layer moved to the
CPU ("delta_per_layer_ms", serve A/B); a, b from the CPU bench (miss-only calls); dev(Hc) = dev0 + dev1 * max(per-card
distinct hits) (moe_compute bench, trace replay); launch = the extra trace launch + the on-device add of the two partial
outputs; up = per-expert upload time x exposure (exposure 1: blocking H2D on the pass thread; 0: a background copy).

Optimizer: multiple-choice knapsack over the 48 backbone layers, options {resident (1 unit), CPU (0), cached at f (f
units)}, budget = the production's resident backbone layers (+ --extra units). Baseline = production (layers 0..N-1
resident). "reorder": the best N resident layers with no cache.

Usage: python cost.py SIM.pt PARAMS.json [--policy NAME ...] [--extra U] [--exposure X] [--out out.json]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

UNITS = 16  # knapsack granularity: 1/16 layer


def layer_option_costs(sim, run, policy, p, layers, s=1.0, exposure=None):
    """{layer: {"cpu": mean ms/pass, "cache": {f: mean ms/pass}, ...}}; s scales the hits (sensitivity)."""
    R = p["rows"]
    b, a, host0 = p["b_ms"][str(R)], p["a_ms"][str(R)], p["host0_ms"][str(R)]
    dev1 = p["dev1_ms"][str(R)]
    up = p["upload_ms_per_expert"] * (p["upload_exposure"] if exposure is None else exposure)
    dev1r = p["dev1_res_ms"][str(R)]
    rdev = lambda d: p["dev0_res_ms"] + dev1r * d / 2.0  # resident layer's device MoE (per-card share of D)
    c_cut = p["delta_per_layer_ms"][str(R)] - a - b * p["mean_D"][str(R)] + rdev(p["mean_D"][str(R)])
    if p.get("c_cut_ms") is not None:  # sensitivity: fix the cut cost, refit b so the CPU-only cost still matches delta
        c_cut = p["c_cut_ms"]
        b = (p["delta_per_layer_ms"][str(R)] - a - c_cut + rdev(p["mean_D"][str(R)])) / p["mean_D"][str(R)]
    floor = p["cut_floor_ms"]
    # prefill: a non-resident layer's per-prompt cost (streamed upload, uncached part only for a cached layer),
    # amortised over the request's decode passes
    pen = p.get("prefill_layer_ms", 0.0) / p.get("passes_per_request", 1e18)
    out = {}
    for layer in layers:
        res = sim["layers"][layer][run]
        sel = res["rows"] == R
        D = res["D"][sel].astype(float)
        entry = {"cpu": float((c_cut + a + b * D - rdev(D)).mean()) + pen, "D": float(D.mean()), "cache": {}, "hit": {},
                 "uploads": {}, "allhit": {}, "c_cut": c_cut}
        for f in sim["fracs"]:
            key = f"{policy}@{f}"
            if key not in res:
                continue
            r = res[key]
            H = r["H"][sel].astype(float) * s
            M = D - H
            miss = M > 0.5 if s == 1.0 else M > 1e-9
            hc = r["Hc"][sel].max(axis=1).astype(float) * s
            dev = p["dev0_ms"] + dev1 * hc + p["launch_ms"]
            cpu = miss * (a + b * M)
            cost = c_cut + cpu + np.maximum(0.0, dev - host0 - cpu) - rdev(D)
            cost = np.maximum(cost, floor)
            U = r["U"][sel].astype(float) if "U" in r else np.zeros_like(D)
            cost = cost + up * U
            entry["cache"][f] = float(cost.mean()) + pen * (1.0 - f)
            entry["hit"][f] = float(H.sum() / max(1.0, D.sum()))
            entry["uploads"][f] = float(U.mean())
            entry["allhit"][f] = float((~miss).mean())
        out[layer] = entry
    return out


def knapsack(costs, budget_units, allow_cache=True):
    """Minimise the sum of per-layer costs; returns (total, choice per layer)."""
    layers = sorted(costs)
    INF = 1e18
    cap = int(round(budget_units * UNITS))
    best = np.full(cap + 1, INF)
    best[0] = 0.0
    choice = []
    for layer in layers:
        opts = [("res", UNITS, 0.0), ("cpu", 0, costs[layer]["cpu"])]
        if allow_cache:
            opts += [(f"cache{f}", int(round(f * UNITS)), c) for f, c in costs[layer]["cache"].items()]
        nb = np.full(cap + 1, INF)
        arg = np.full(cap + 1, -1, dtype=int)
        for oi, (_, w, c) in enumerate(opts):
            cand = np.full(cap + 1, INF)
            if w == 0:
                cand = best + c
            elif w <= cap:
                cand[w:] = best[:-w] + c
            better = cand < nb
            nb[better] = cand[better]
            arg[better] = oi
        choice.append((opts, arg))
        best = nb
    k = int(np.argmin(best))
    total = float(best[k])
    picks = {}
    for layer, (opts, arg) in zip(reversed(layers), reversed(choice)):
        name, w, _ = opts[int(arg[k])]
        picks[layer] = name
        k -= w
    return total, picks


def evaluate(costs, picks):
    tot = 0.0
    for layer, name in picks.items():
        if name != "res":
            tot += costs[layer]["cpu"] if name == "cpu" else costs[layer]["cache"][float(name[5:])]
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sim")
    ap.add_argument("params")
    ap.add_argument("--policy", nargs="+", default=["static_req"])
    ap.add_argument("--run", type=int, default=0)
    ap.add_argument("--extra", type=float, default=0.0, help="extra layer units beyond the production budget")
    ap.add_argument("--fmax", type=float, default=0.5)
    ap.add_argument("--exposure", type=float, default=None)
    ap.add_argument("--hit-scale", type=float, nargs="*", default=[0.9, 0.8, 0.7])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    sim = torch.load(args.sim, weights_only=False)
    params = json.load(open(args.params))
    nres = params["resident_backbone"]
    budget = nres + args.extra
    layers = sorted(sim["layers"])
    report = {"params": params, "budget": budget, "exposure": args.exposure, "policies": {}}
    tpp = params.get("tokens_per_pass", 1.0)
    for policy in args.policy:
        costs = layer_option_costs(sim, args.run, policy, params, layers, exposure=args.exposure)
        for layer in costs:
            costs[layer]["cache"] = {f: c for f, c in costs[layer]["cache"].items() if f <= args.fmax}
        base_picks = {layer: ("res" if layer < nres else "cpu") for layer in layers}
        base = evaluate(costs, base_picks)
        reorder_total, reorder_picks = knapsack(costs, budget, allow_cache=False)
        opt_total, opt_picks = knapsack(costs, budget, allow_cache=True)
        sens = {}
        for s in args.hit_scale:
            c2 = layer_option_costs(sim, args.run, policy, params, layers, s=s, exposure=args.exposure)
            sens[s] = base - evaluate(c2, opt_picks)
        cached = {k: v for k, v in opt_picks.items() if v.startswith("cache")}
        uploads = sum(costs[k]["uploads"][float(v[5:])] for k, v in cached.items())
        report["policies"][policy] = {
            "baseline_ms_per_pass": base, "reorder_ms_per_pass": reorder_total, "opt_ms_per_pass": opt_total,
            "saving_reorder_ms": base - reorder_total, "saving_opt_ms": base - opt_total,
            "saving_opt_ms_per_token": (base - opt_total) / tpp, "uploads_per_pass": uploads,
            "opt_alloc": {str(k): v for k, v in opt_picks.items()},
            "reorder_resident": [k for k, v in reorder_picks.items() if v == "res"],
            "hit_scale_saving_ms": sens,
            "per_layer": {str(k): v for k, v in costs.items()},
        }
        nres_opt = sum(v == "res" for v in opt_picks.values())
        ncpu = sum(v == "cpu" for v in opt_picks.values())
        print(f"{policy:14s} base {base:6.2f} ms/pass (CPU-layer part) | reorder -{base - reorder_total:.2f} | opt "
              f"-{base - opt_total:.2f} ms/pass (-{(base - opt_total) / tpp:.2f} ms/token) | res {nres_opt} cpu {ncpu} "
              f"cached {len(cached)} ({uploads:.1f} uploads/pass): "
              + ",".join(f"{k}:{float(v[5:]) * 100:g}" for k, v in sorted(cached.items()))
              + " | hit x" + " x".join(f"{s}: -{v:.2f}" for s, v in sens.items()))
    if args.out:
        json.dump(report, open(args.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
