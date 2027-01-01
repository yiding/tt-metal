# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DP13: device gaps between programs (chip 0 and 1), grouped by (previous family -> next family), plus the largest
single gaps, median over spec steps. A gap = start of program minus the latest end so far on that chip.
    python dp13_gaps.py p8.json [--step spec|plain] [--chip 0]"""
import argparse, json, statistics, sys
from collections import defaultdict
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import dp13_families as F  # noqa
import dp13_groups as G  # noqa


def walk(progs, labels, chip, f):
    rs = sorted(([p[1] / f, p[2] / f] + list(p[3:]) for p in progs if p[0] == chip), key=lambda p: p[0])
    out = []
    prev_end = None
    pos = defaultdict(int); last_key = last_fm = last_lin = None
    prevtag = None
    for s, e, k, cores, li in rs:
        op, comp, site, layer, kind, path = labels[li]
        u = F.unit_of(path, comp)
        fm = F.family(op, comp, site, kind)
        key = (u, layer)
        if key != last_key:
            pos[key] = 0; last_key = key
        name = None
        if fm == "ds_linear":
            seq = F.linear_seq(kind if layer >= 0 else "-", u); i = pos[key]; pos[key] += 1
            name = seq[i] if i < len(seq) else f"?{i}"; last_lin = name
        elif fm in ("gdp_linears", "moe_linears", "moe_shared", "dsa_linears"):
            pos[key] += 2
        elif fm == "dsa_scoregather":
            fm = "ar_unshard" if last_lin == "dsa_wo" else ("dsa_gather" if last_fm == "dsa_topk" else "dsa_score")
        last_fm = fm
        tag = f"{u}:{name or fm}"
        gap = 0.0 if prev_end is None else max(0.0, s - prev_end)
        out.append((gap / 1e3, prevtag, tag, layer, k / 1e3, s))
        prev_end = e if prev_end is None else max(prev_end, e)
        prevtag = tag
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("file"); ap.add_argument("--step", default="spec")
    ap.add_argument("--chip", type=int, default=0); ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args(); d = json.load(open(a.file)); labels = d["labels"]
    f = F.clock_scale([p for st in d.get("spec", []) for p in st["programs"]])
    lst = [st["programs"] for st in d["spec"]] if a.step == "spec" else [d["plain"]["programs"]]
    trans = defaultdict(list)
    for p in lst:
        t = defaultdict(lambda: [0, 0.0])
        for gap, pv, nx, layer, k, s in walk(p, labels, a.chip, f):
            if pv is None: continue
            kk = (pv.split(":", 1)[1], nx.split(":", 1)[1])
            t[kk][0] += 1; t[kk][1] += gap
        for kk, v in t.items(): trans[kk].append(v)
    n = len(lst)
    rows = sorted(((kk, statistics.median([v[1] for v in vs] + [0] * (n - len(vs))), vs[0][0]) for kk, vs in trans.items()), key=lambda r: -r[1])
    tot = sum(r[1] for r in rows)
    print(f"## {a.file} {a.step} chip {a.chip}: total gap {tot/1e3:.3f} ms over {n} steps (median per transition)")
    for kk, us, c in rows[:a.top]:
        print(f"{us:8.1f} us  n={c:4d}  {us/c:6.2f} us/each  {kk[0]} -> {kk[1]}")
    big = sorted(walk(lst[0], labels, a.chip, f), key=lambda r: -r[0])[:10]
    print("largest single gaps (step 0):")
    for gap, pv, nx, layer, k, s in big:
        print(f"{gap:7.2f} us  {pv} -> {nx} (L{layer})")


if __name__ == "__main__":
    main()
