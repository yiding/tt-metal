"""D33: summary tables from sim.py results.

python analyze.py SIM.pt [--run I] [--rows 5] [--layers 0-47] [--json out.json]
Prints: per policy x f the distinct-expert hit rate and slot hit rate (pooled over layers and passes), uploads per layer
per pass; per layer the hit rate of chosen policies at f=0.25; the warm-up curve (hit rate by pass index since the
request's first pass) for chosen policies at f=0.25; per-workload hit rates.
"""

import argparse
import json
from collections import defaultdict

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sim")
    ap.add_argument("--run", type=int, default=0)
    ap.add_argument("--rows", type=int, default=None)
    ap.add_argument("--layers", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--focus", nargs="+", default=["static_req", "static_x", "seed", "oracle_req", "lru_all", "lfu_all",
                                                     "lfu_u1", "lfu_u2", "static+lfu_u1", "seed+lfu_u1"])
    a = ap.parse_args()
    sim = torch.load(a.sim, weights_only=False)
    layers = sorted(sim["layers"])
    if a.layers:
        lo, hi = (int(x) for x in a.layers.split("-"))
        layers = [l for l in layers if lo <= l <= hi]
    fracs = sim["fracs"]
    meta = sim["meta"][a.run]
    reqs = meta["req"]
    first = sim["layers"][layers[0]][a.run]
    sel = np.ones(len(first["D"]), bool) if a.rows is None else first["rows"] == a.rows
    policies = sorted({k.split("@")[0] for k in first if "@" in k})
    out = {"n_passes": int(sel.sum()), "layers": layers, "pooled": {}, "per_layer": {}, "warmup": {}, "per_set": {}}
    print(f"passes {sel.sum()}, rows {a.rows}, layers {layers[0]}-{layers[-1]}; mean D "
          f"{np.mean([sim['layers'][l][a.run]['D'][sel].mean() for l in layers]):.1f}")
    print("pooled distinct-hit / slot-hit (uploads per layer per pass):")
    print("policy".ljust(18) + "".join(f"{f * 100:>16.2f}%" for f in fracs))
    for pol in policies:
        row, js = [], {}
        for f in fracs:
            H = D = SH = S = U = 0.0
            for l in layers:
                r = sim["layers"][l][a.run]
                k = f"{pol}@{f}"
                if k not in r:
                    continue
                H += r[k]["H"][sel].sum(); D += r["D"][sel].sum(); SH += r[k]["SH"][sel].sum(); S += r["S"][sel].sum()
                U += r[k]["U"][sel].sum() if "U" in r[k] else 0
            n = sel.sum() * len(layers)
            js[f] = {"distinct": H / D, "slot": SH / S, "uploads": U / n}
            row.append(f"{H / D:.3f}/{SH / S:.3f}" + (f"({U / n:.1f})" if U else ""))
        out["pooled"][pol] = js
        print(pol.ljust(18) + "".join(x.rjust(17) for x in row))
    print("\nper layer, distinct hit at f=0.25 (and mean D):")
    hdr = "layer   D  " + " ".join(p[:11].rjust(11) for p in a.focus)
    print(hdr)
    for l in layers:
        r = sim["layers"][l][a.run]
        vals = {}
        for pol in a.focus:
            k = f"{pol}@0.25"
            if k in r:
                vals[pol] = float(r[k]["H"][sel].sum() / r["D"][sel].sum())
        out["per_layer"][l] = {"D": float(r["D"][sel].mean()), **vals}
        print(f"{l:5d} {r['D'][sel].mean():5.1f} " + " ".join(f"{vals.get(p, float('nan')):11.3f}" for p in a.focus))
    # warm-up: pass index since the request's first pass
    req = first["req"]
    idx = np.zeros(len(req), int)
    seen = defaultdict(int)
    for i, rq in enumerate(req):
        idx[i] = seen[rq]
        seen[rq] += 1
    bins = [(0, 4), (4, 16), (16, 64), (64, 256), (256, 1 << 30)]
    print("\nwarm-up, distinct hit at f=0.25 by pass index since the request start:")
    print("policy".ljust(18) + "".join(f"{b[0]:>6}-{min(b[1], 9999):<6}" for b in bins))
    for pol in a.focus:
        row = []
        out["warmup"][pol] = {}
        for lo, hi in bins:
            m = sel & (idx >= lo) & (idx < hi)
            H = sum(sim["layers"][l][a.run][f"{pol}@0.25"]["H"][m].sum() for l in layers)
            D = sum(sim["layers"][l][a.run]["D"][m].sum() for l in layers)
            out["warmup"][pol][f"{lo}-{hi}"] = H / D if D else None
            row.append(f"{H / D:.3f}" if D else "  -  ")
        print(pol.ljust(18) + "".join(x.rjust(13) for x in row))
    print("\nper workload set, distinct hit at f=0.25:")
    sets = sorted({reqs[r]["set"] for r in set(req.tolist()) if r >= 0})
    print("policy".ljust(18) + "".join(s.rjust(10) for s in sets))
    for pol in a.focus:
        row = []
        out["per_set"][pol] = {}
        for s in sets:
            m = sel & np.array([r >= 0 and reqs[r]["set"] == s for r in req])
            H = sum(sim["layers"][l][a.run][f"{pol}@0.25"]["H"][m].sum() for l in layers)
            D = sum(sim["layers"][l][a.run]["D"][m].sum() for l in layers)
            out["per_set"][pol][s] = H / D if D else None
            row.append(f"{H / D:.3f}" if D else "-")
        print(pol.ljust(18) + "".join(x.rjust(10) for x in row))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
