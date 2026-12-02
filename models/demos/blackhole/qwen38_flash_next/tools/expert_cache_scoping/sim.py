"""D33 offline expert-cache simulator (CPU only).

Input: parsed.pt of capture runs (parse.py). For each backbone layer, each cache fraction f (of the layer's 512 experts)
and each policy, replays the verify passes in time order and records per pass: distinct experts D, distinct hits H,
slots S, slot hits SH, uploads U (experts inserted after the pass), per-card hit / miss distinct counts.

Placement: EP2 home card (expert e lives on card e // 256); each card holds f * 256 slots of its own experts
("home"), so every policy runs as two per-card caches of capacity K/2. Variant "free" (static only): global top-K,
any card.

Policies (names):
  static_in      top-K by pass frequency over all scored passes (in-sample ceiling)
  static_req     fit on the other half of the requests (even/odd request split, held-out scoring)
  static_x       fit on the other workload group (thinking+instruct <-> code/json/chat/long)
  seed           per request: top-K of the request's prefill routing histogram (slot counts); at B=2 each lane's
                 request gets half the slots of each card's cache (re-seeded when the lane's request changes)
  oracle_req     per request: top-K of its own decode pass frequency (hindsight ceiling of any per-request static set)
  lru_all, lfu_all       insert every miss after the pass (literature baseline, uploads unbounded)
  lru_u{u}, lfu_u{u}     admission control: at most u insertions per layer per pass (fractional u accrues credit);
                         a miss is admitted only if its decayed frequency beats the victim's (TinyLFU-style); victim =
                         LRU tail (lru) or least decayed frequency (lfu)
  static+lfu_u{u}, seed+lfu_u{u}: 75 % of the slots fixed (static_req / seed), 25 % dynamic (lfu admission)
Frequencies decay with a half-life of HALF passes.

Usage: python sim.py OUT.pt RUN [RUN ...] [--layers 0-47] [--procs 4]
"""

from __future__ import annotations

import argparse
import math
from collections import OrderedDict
from multiprocessing import Pool

import numpy as np
import torch

FRACS = (0.0625, 0.125, 0.25, 0.375, 0.5)
U_LIST = (0.5, 1, 2, 4)
HALF = 64.0
SETS_A = ("thinking", "instruct")


def load(runs):
    out = []
    for run in runs:
        d = torch.load(f"{run}/parsed.pt", weights_only=False)
        out.append(d)
    return out


def chain_requests(d):
    """chain id (one MTP chain object per request) -> request index: the request whose first token time is nearest the
    chain's first pass event (greedy, each request once)."""
    reqs = d["requests"]
    first = {}
    for p in d["passes"]:
        for e in p.get("lanes", []):
            first.setdefault(e["chain"], e["t"])
    pairs = sorted((abs(reqs[ri]["first"] - t), c, ri) for c, t in first.items() for ri in range(len(reqs)))
    out, used = {}, set()
    for dist, c, ri in pairs:
        if c in out or ri in used or dist > 5_000_000_000:
            continue
        out[c] = ri
        used.add(ri)
    return out


def lane_requests(d):
    """Per complete pass: (pass, [(row slice, request index)]): lane u = rows [5u, 5u + 5), its request from the u-th
    complete_pass event's chain (event order = lane order; checked: each chain stays in one slot and row blocks keep
    their routing continuity)."""
    c2r = chain_requests(d)
    reqs = d["requests"]
    res = []
    for p in d["passes"]:
        if not p["complete"]:
            continue
        nl = p["rows"] // 5
        lanes = []
        for u in range(nl):
            rq = -1
            if u < len(p["lanes"]):
                rq = c2r.get(p["lanes"][u]["chain"], -1)
            elif nl == 1 and p["active_requests"]:
                rq = p["active_requests"][0]
            lanes.append((slice(5 * u, 5 * u + 5), rq))
        res.append((p, lanes))
    return res


class Cache:
    """Per-card cache of capacity cap with LRU order and decayed frequencies."""

    def __init__(self, cap, kind, u):
        self.cap, self.kind, self.u = cap, kind, u
        self.order = OrderedDict()  # LRU order: oldest first
        self.credit = 0.0

    def hits(self, ex):
        return [e for e in ex if e in self.order]

    def touch(self, ex):
        for e in ex:
            if e in self.order:
                self.order.move_to_end(e)

    def victim(self, freq):
        if self.kind == "lru":
            return next(iter(self.order))
        return min(self.order, key=lambda e: freq[e])

    def update(self, misses, freq):
        """After the pass: insert misses (all, or admission-controlled); return the number inserted."""
        if self.cap <= 0:
            return 0
        if self.u is None:  # insert every miss
            n = 0
            for e in misses:
                if len(self.order) >= self.cap:
                    v = self.victim(freq)
                    del self.order[v]
                self.order[e] = True
                n += 1
            return n
        self.credit = min(self.credit + self.u, max(self.u, 1.0) * 4)
        cand = sorted(misses, key=lambda e: -freq[e])
        n = 0
        for e in cand:
            if self.credit < 1.0:
                break
            if len(self.order) < self.cap:
                self.order[e] = True
            else:
                v = self.victim(freq)
                if freq[e] <= freq[v]:
                    break
                del self.order[v]
                self.order[e] = True
            self.credit -= 1.0
            n += 1
        return n


def static_sets(pass_ex, weights, cap_card):
    """Top cap_card experts per card by (weighted) pass frequency over pass_ex."""
    cnt = np.zeros(512)
    for ex, w in zip(pass_ex, weights):
        if w:
            cnt[ex] += 1
    s = set()
    for card in range(2):
        part = cnt[256 * card: 256 * card + 256]
        top = np.argsort(-part, kind="stable")[:cap_card] + 256 * card
        s.update(int(e) for e in top)
    return s, cnt


def top_per_card(hist, cap_card, exclude=()):
    s = []
    for card in range(2):
        part = hist[256 * card: 256 * card + 256].astype(np.float64).copy()
        order = np.argsort(-part, kind="stable") + 256 * card
        s += [int(e) for e in order if int(e) not in exclude][:cap_card]
    return s


def simulate_layer(args):
    layer, runs_data, fracs = args
    out = {}
    for ri, d in enumerate(runs_data):
        reqs = d["requests"]
        items = d["items"]
        # per pass: distinct experts (sorted), slot counts, lane rows' requests
        pass_ex, pass_slots, pass_lanes, pass_rows = [], [], [], []
        for p, lanes in items:
            ids = p["ids"][layer].astype(np.int64)
            ex, cnt = np.unique(ids, return_counts=True)
            pass_ex.append(ex)
            pass_slots.append(cnt)
            pass_lanes.append([(sl, rq, np.unique(ids[sl])) for sl, rq in lanes])
            pass_rows.append(p["rows"])
        n = len(pass_ex)
        req_of = np.array([pl[0][1] for pl in pass_lanes])
        groupA = np.array([reqs[r]["set"] in SETS_A if r >= 0 else False for r in req_of])
        parity = np.array([(r % 2 == 0) if r >= 0 else False for r in req_of])
        D = np.array([len(e) for e in pass_ex])
        S = np.array([s.sum() for s in pass_slots])
        res = {"D": D, "S": S, "rows": np.array(pass_rows), "req": req_of}
        # decode frequency per request (for oracle_req)
        req_freq = {}
        for k in range(n):
            for sl, rq, ex in pass_lanes[k]:
                req_freq.setdefault(rq, np.zeros(512))[ex] += 1

        def score(cache_of_pass, name):
            H = np.zeros(n, np.int32)
            SH = np.zeros(n, np.int32)
            Hc = np.zeros((n, 2), np.int32)
            for k in range(n):
                c = cache_of_pass(k)
                m = np.isin(pass_ex[k], c) if not isinstance(c, set) else np.fromiter((e in c for e in pass_ex[k].tolist()), bool, len(pass_ex[k]))
                H[k] = m.sum()
                SH[k] = pass_slots[k][m].sum()
                Hc[k, 1] = (pass_ex[k][m] >= 256).sum()
                Hc[k, 0] = H[k] - Hc[k, 1]
            res[name] = {"H": H, "SH": SH, "Hc": Hc}

        for f in fracs:
            cap = int(round(f * 512))
            cc = cap // 2
            # static: in-sample, request split, workload split, free placement
            s_in, _ = static_sets(pass_ex, np.ones(n, bool), cc)
            score(lambda k: s_in, f"static_in@{f}")
            s_even, _ = static_sets(pass_ex, parity, cc)
            s_odd, _ = static_sets(pass_ex, ~parity, cc)
            score(lambda k: s_odd if parity[k] else s_even, f"static_req@{f}")
            sA, _ = static_sets(pass_ex, groupA, cc)
            sB, _ = static_sets(pass_ex, ~groupA, cc)
            score(lambda k: sB if groupA[k] else sA, f"static_x@{f}")
            cnt = np.zeros(512)
            for ex in pass_ex:
                cnt[ex] += 1
            s_free = set(int(e) for e in np.argsort(-cnt, kind="stable")[:cap])
            score(lambda k: s_free, f"static_free@{f}")
            # per-request seeded / oracle (B=2: each lane's request half of each card's slots)
            for name, src in (("seed", lambda rq: reqs[rq]["prefill_hist"][layer] if rq >= 0 else np.zeros(512)),
                              ("oracle_req", lambda rq: req_freq.get(rq, np.zeros(512)))):
                memo = {}

                def cache_k(k, src=src, memo=memo):
                    key = tuple(rq for _, rq, _ in pass_lanes[k])
                    if key not in memo:
                        if len(key) == 1:
                            memo[key] = set(top_per_card(src(key[0]), cc))
                        else:
                            half = cc // 2
                            a = top_per_card(src(key[0]), half)
                            b = top_per_card(src(key[1]), cc - half, exclude=set(a))
                            memo[key] = set(a + b)
                    return memo[key]

                score(cache_k, f"{name}@{f}")
            # dynamic policies
            dyn = [("lru_all", "lru", None, 1.0), ("lfu_all", "lfu", None, 1.0)]
            dyn += [(f"lru_u{u}", "lru", u, 1.0) for u in U_LIST] + [(f"lfu_u{u}", "lfu", u, 1.0) for u in U_LIST]
            dyn += [(f"static+lfu_u{u}", "lfu", u, 0.25) for u in (1, 2)] + [(f"seed+lfu_u{u}", "lfu", u, 0.25) for u in (1, 2)]
            for name, kind, u, dfrac in dyn:
                dcap = max(1, int(round(cc * dfrac))) if dfrac < 1 else cc
                base_cap = cc - dcap
                caches = [Cache(dcap, kind, None if u is None else u / 2.0) for _ in range(2)]  # u per layer -> per card
                freq = np.zeros(512)
                decay = 0.5 ** (1.0 / HALF)
                H = np.zeros(n, np.int32); SH = np.zeros(n, np.int32); U = np.zeros(n, np.int32)
                Hc = np.zeros((n, 2), np.int32)
                seed_memo = {}
                for k in range(n):
                    ex = pass_ex[k]
                    if name.startswith("static+"):
                        base = s_odd if parity[k] else s_even
                        # base = the top base_cap per card of the held-out static order
                        key = ("s", bool(parity[k]))
                        if key not in seed_memo:
                            hist = static_sets(pass_ex, ~parity if parity[k] else parity, cc)[1]
                            seed_memo[key] = set(top_per_card(hist, base_cap))
                        base = seed_memo[key]
                    elif name.startswith("seed+"):
                        key = tuple(rq for _, rq, _ in pass_lanes[k])
                        if key not in seed_memo:
                            if len(key) == 1:
                                h = reqs[key[0]]["prefill_hist"][layer] if key[0] >= 0 else np.zeros(512)
                                seed_memo[key] = set(top_per_card(h, base_cap))
                            else:
                                half = base_cap // 2
                                h0 = reqs[key[0]]["prefill_hist"][layer] if key[0] >= 0 else np.zeros(512)
                                h1 = reqs[key[1]]["prefill_hist"][layer] if key[1] >= 0 else np.zeros(512)
                                a = top_per_card(h0, half)
                                seed_memo[key] = set(a + top_per_card(h1, base_cap - half, exclude=set(a)))
                        base = seed_memo[key]
                    else:
                        base = ()
                    hit = np.zeros(len(ex), bool)
                    exl = ex.tolist()
                    for j, e in enumerate(exl):
                        card = e // 256
                        hit[j] = (e in base) or (e in caches[card].order)
                    H[k] = hit.sum(); SH[k] = pass_slots[k][hit].sum()
                    Hc[k, 1] = (ex[hit] >= 256).sum(); Hc[k, 0] = H[k] - Hc[k, 1]
                    freq *= decay
                    freq[ex] += 1.0
                    for card in range(2):
                        cx = [e for j, e in enumerate(exl) if e // 256 == card]
                        caches[card].touch(cx)
                        misses = [e for j, e in enumerate(exl) if e // 256 == card and not hit[j] and e not in base]
                        U[k] += caches[card].update(misses, freq)
                res[f"{name}@{f}"] = {"H": H, "SH": SH, "Hc": Hc, "U": U}
        out[ri] = res
    return layer, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--layers", default="0-47")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--fracs", default=",".join(str(f) for f in FRACS))
    args = ap.parse_args()
    a, b = args.layers.split("-") if "-" in args.layers else (args.layers, args.layers)
    layers = list(range(int(a), int(b) + 1))
    fracs = tuple(float(x) for x in args.fracs.split(","))
    runs_data = []
    for d in load(args.runs):
        items = lane_requests(d)
        slim = {"requests": [{k: v for k, v in r.items()} for r in d["requests"]],
                "items": [({"ids": p["ids"], "rows": p["rows"]}, lanes) for p, lanes in items], "run": d["run"]}
        runs_data.append(slim)
    with Pool(args.procs) as pool:
        results = dict(pool.map(simulate_layer, [(layer, runs_data, fracs) for layer in layers]))
    meta = [{"run": d["run"], "req": [{k: v for k, v in r.items() if k != "prefill_hist"} for r in d["requests"]]}
            for d in runs_data]
    torch.save({"layers": results, "meta": meta, "fracs": fracs}, args.out)


if __name__ == "__main__":
    main()
