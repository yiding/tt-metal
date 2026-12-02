"""M5 C2 step 0: dynamic expert cache simulator, LRU eviction with budgeted admission (CPU only).

Input: D33 captures (parse.py's parsed.pt: per verify pass the routed ids [48, rows, 10] of every backbone layer).
Each layer's cache is two per-card caches (EP2 home card e // 256), K = f * 256 slots per card. Passes replay in time
order; at B=2 one cache serves both lanes. A pass sees the cache as it was before the pass (the uploads issued after
pass k serve pass k+1 on).

Admission (after the pass, per card, at most the card's upload credit; credit accrues u experts per pass per card,
capped at 4 * max(u, 1)):
  first      the pass's misses, most-routed (row, k) slots first
  w{W}       only experts that already missed within the last W passes (a doorkeeper / ghost list)
  tlfu       a miss is admitted only if its decayed frequency (half-life 64 passes) beats the LRU victim's
Eviction: LRU (least recently routed). Warm start: empty, or a static hot set (top K per card by pass frequency over
another capture). Mode "reset": the cache returns to its warm-start contents at every request start (B=1).

Per-layer budget: every cached layer gets u per card per pass. Global budget (--global): one credit per card per pass
shared by all cached layers, candidates of all layers ranked by their decayed miss frequency (the same admission
filters apply).

Usage:
  python dynsim.py grid OUT.pt RUN_DIR [--warm WARM_RUN_DIR] [--procs N]      per-layer budgets, grid of f x u x rule
  python dynsim.py global OUT.pt RUN_DIR ALLOC.json BUDGET_PER_CARD RULE [--warm WARM_RUN_DIR]
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim import lane_requests  # noqa: E402

FRACS = (0.125, 0.25, 0.375, 0.5)
U_GRID = (0.0625, 0.125, 0.25, 0.5, 1.0)
RULES = ("first", "w8", "w64", "tlfu")
HALF = 64.0
DECAY = 0.5 ** (1.0 / HALF)


def prepare(run_dir):
    d = torch.load(f"{run_dir}/parsed.pt", weights_only=False)
    items = lane_requests(d)
    ids = [p["ids"].astype(np.int16) for p, _ in items]  # [48, rows, 10] each
    rows = np.array([p["rows"] for p, _ in items])
    lanes = [[rq for _, rq in lanes] for _, lanes in items]
    # request start flags and pass age (passes since the youngest lane's request started)
    seen, age, start = {}, np.zeros(len(items), np.int32), np.zeros(len(items), bool)
    for k, lr in enumerate(lanes):
        ages = []
        for rq in lr:
            if rq not in seen:
                seen[rq] = k
                start[k] = True
            ages.append(k - seen[rq])
        age[k] = min(ages) if ages else 0
    return {"ids": ids, "rows": rows, "lanes": lanes, "age": age, "start": start, "run": str(run_dir)}


def static_rank(data, layer):
    """Experts of each card ranked by distinct-per-pass frequency over a capture (the warm-start hot set source)."""
    cnt = np.zeros(512)
    for ids in data["ids"]:
        cnt[np.unique(ids[layer])] += 1
    return [list(np.argsort(-cnt[256 * c: 256 * c + 256], kind="stable") + 256 * c) for c in range(2)]


class LayerCache:
    """Two per-card LRU caches of one layer (arrays over the 512 experts)."""

    def __init__(self, cap, rule, warm=None):
        self.cap, self.rule = cap, rule
        self.window = int(rule[1:]) if rule.startswith("w") else None
        self.cached = np.zeros(512, bool)
        self.last = np.full(512, -1e18)
        self.miss_at = np.full(512, -1e18)
        self.freq = np.zeros(512)
        self.warm = warm
        self.reset()

    def reset(self):
        self.cached[:] = False
        self.last[:] = -1e18
        if self.warm is not None and self.cap > 0:
            for card in range(2):
                top = self.warm[card][: self.cap]
                self.cached[top] = True
                self.last[top] = -1e9 - np.arange(len(top))  # rank order: the hottest is the most recent

    def lookup(self, ex):
        return self.cached[ex]

    def after_pass(self, k, ex, slots, hit):
        """Touch the hits, age the frequencies; returns the candidates per card (sorted by priority)."""
        self.last[ex[hit]] = k
        self.freq *= DECAY
        self.freq[ex] += 1.0
        miss = ex[~hit]
        mslots = slots[~hit]
        if self.window is not None:
            ok = (k - self.miss_at[miss]) <= self.window
            self.miss_at[miss] = k
            miss, mslots = miss[ok], mslots[ok]
        order = np.lexsort((-self.freq[miss], -mslots)) if self.rule == "first" else np.argsort(-self.freq[miss], kind="stable")
        miss = miss[order]
        return [miss[miss < 256], miss[miss >= 256]]

    def admit(self, card, e, k):
        """Insert e (evicting the LRU tail when full); False when the rule refuses."""
        if self.cap <= 0:
            return False
        lo = 256 * card
        part = self.cached[lo: lo + 256]
        if part.sum() >= self.cap:
            idx = np.flatnonzero(part)
            v = lo + idx[np.argmin(self.last[lo + idx])]
            if self.rule == "tlfu" and self.freq[e] <= self.freq[v]:
                return False
            self.cached[v] = False
            self.last[v] = -1e18
        self.cached[e] = True
        self.last[e] = k
        return True


def run_layer(data, layer, f, u, rule, warm=None, mode="lru"):
    """One layer, per-layer budget u (experts per card per pass). Returns per pass H, Hc max, U (both cards)."""
    cap = int(round(f * 256))
    cache = LayerCache(cap, rule, warm)
    n = len(data["ids"])
    H = np.zeros(n, np.int16)
    Hc = np.zeros(n, np.int16)
    U = np.zeros(n, np.int16)
    credit = [0.0, 0.0]
    cmax = 4.0 * max(u, 1.0)
    for k in range(n):
        if mode == "reset" and data["start"][k]:
            cache.reset()
        ex, slots = np.unique(data["ids"][k][layer], return_counts=True)
        ex = ex.astype(np.int64)
        hit = cache.lookup(ex)
        H[k] = hit.sum()
        hc1 = int((ex[hit] >= 256).sum())
        Hc[k] = max(hc1, int(H[k]) - hc1)
        if mode == "frozen":
            continue
        cands = cache.after_pass(k, ex, slots, hit)
        for card in range(2):
            credit[card] = min(credit[card] + u, cmax)
            for e in cands[card]:
                if credit[card] < 1.0:
                    break
                if cache.admit(card, int(e), k):
                    credit[card] -= 1.0
                    U[k] += 1
                elif rule == "tlfu":
                    break
    return H, Hc, U


def _grid_worker(args):
    layer, data, warm_data, rules, fracs, us = args
    warm = static_rank(warm_data, layer) if warm_data is not None else None
    D = np.array([len(np.unique(ids[layer])) for ids in data["ids"]], np.int16)
    out = {"D": D}
    for f in fracs:
        for w_name, w in (("empty", None), ("warm", warm)):
            if w_name == "warm" and w is None:
                continue
            out[f"static@{f}/{w_name}"] = run_layer(data, layer, f, 0.0, "first", w, mode="frozen") if w is not None else None
            for rule in rules:
                for u in us:
                    out[f"{rule}@{f}/u{u}/{w_name}"] = run_layer(data, layer, f, u, rule, w)
            if w is not None:
                for u in us:
                    out[f"w8@{f}/u{u}/reset"] = run_layer(data, layer, f, u, "w8", w, mode="reset")
    return layer, out


def run_global(data, alloc, budget, rule, warm_data=None):
    """All cached layers together, one upload credit per card per pass (``budget`` experts), candidates of all layers
    ranked by decayed miss frequency."""
    layers = sorted(int(l) for l, f in alloc.items() if f > 0)
    caches = {l: LayerCache(int(round(alloc[str(l)] * 256)), rule, static_rank(warm_data, l) if warm_data else None)
              for l in layers}
    n = len(data["ids"])
    out = {l: (np.zeros(n, np.int16), np.zeros(n, np.int16), np.zeros(n, np.int16)) for l in layers}
    credit = [0.0, 0.0]
    cmax = 4.0 * max(budget, 1.0)
    for k in range(n):
        pool = [[], []]
        for l in layers:
            c = caches[l]
            ex, slots = np.unique(data["ids"][k][l], return_counts=True)
            ex = ex.astype(np.int64)
            hit = c.lookup(ex)
            H, Hc, U = out[l]
            H[k] = hit.sum()
            hc1 = int((ex[hit] >= 256).sum())
            Hc[k] = max(hc1, int(H[k]) - hc1)
            cands = c.after_pass(k, ex, slots, hit)
            for card in range(2):
                pool[card] += [(c.freq[e], l, int(e)) for e in cands[card]]
        for card in range(2):
            credit[card] = min(credit[card] + budget, cmax)
            for fr, l, e in sorted(pool[card], reverse=True):
                if credit[card] < 1.0:
                    break
                if caches[l].admit(card, e, k):
                    credit[card] -= 1.0
                    out[l][2][k] += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grid")
    g.add_argument("out")
    g.add_argument("run")
    g.add_argument("--warm")
    g.add_argument("--procs", type=int, default=24)
    g.add_argument("--layers", default="0-47")
    g.add_argument("--rules", default=",".join(RULES))
    g.add_argument("--fracs", default=",".join(map(str, FRACS)))
    g.add_argument("--us", default=",".join(map(str, U_GRID)))
    gl = sub.add_parser("global")
    gl.add_argument("out")
    gl.add_argument("run")
    gl.add_argument("alloc")
    gl.add_argument("budget", type=float)
    gl.add_argument("rule")
    gl.add_argument("--warm")
    args = ap.parse_args()
    data = prepare(args.run)
    warm = prepare(args.warm) if args.warm else None
    meta = {"rows": data["rows"], "age": data["age"], "start": data["start"], "run": data["run"],
            "warm": None if warm is None else warm["run"]}
    if args.cmd == "grid":
        a, b = (args.layers.split("-") + [None])[:2]
        layers = list(range(int(a), int(b or a) + 1))
        fr = tuple(float(x) for x in args.fracs.split(","))
        us = tuple(float(x) for x in args.us.split(","))
        rules = tuple(args.rules.split(","))
        with Pool(args.procs) as pool:
            res = dict(pool.map(_grid_worker, [(l, data, warm, rules, fr, us) for l in layers]))
        torch.save({"meta": meta, "layers": res, "fracs": fr, "us": us, "rules": rules}, args.out)
    else:
        alloc = json.load(open(args.alloc))
        out = run_global(data, alloc, args.budget, args.rule, warm)
        D = {l: np.array([len(np.unique(ids[l])) for ids in data["ids"]], np.int16) for l in out}
        torch.save({"meta": meta, "alloc": alloc, "budget": args.budget, "rule": args.rule,
                    "layers": {l: {"D": D[l], "res": v} for l, v in out.items()}}, args.out)


if __name__ == "__main__":
    main()
