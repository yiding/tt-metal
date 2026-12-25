# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N26: analyze an n26_prefill_profile output (CPU only).

    python n26_prof_analyze.py <prefix> [--json out.json] [--detail]

Per chip: kernel time by category (layer class x part), device idle between programs (union of program intervals;
host gaps), idle attributed to the category of the program after the gap, per prefill segment, per layer.
"""

import argparse
import bisect
import re
import gzip
import json
from collections import defaultdict


def category(op, stack, layers, bi):
    """(class, part) for one program. stack: nc95 frames innermost first, 'module:qualname' joined by '>'."""
    fr = re.split(r">(?=\w+:)", stack) if stack else []  # qualnames may hold '<locals>' / '<lambda>'
    quals = [f.split(":", 1)[1] for f in fr]
    mods = [f.split(":", 1)[0] for f in fr]
    has = lambda s: any(s in q for q in quals)  # noqa: E731
    lc = layers.get(str(bi), layers.get(bi, "?")) if bi >= 0 else "-"
    opn = op.rsplit(".", 1)[-1]
    if has("Ops.all_reduce"):
        return "all_reduce", _owner(quals) + "/" + opn
    if "resid" in mods or has("Ops.read") or has("Ops.write"):
        return "resid_norm", (_inner(fr, "resid") or fr[0] if fr else "?") + "/" + opn
    if has("GDPLayer"):
        return "gdp", _below(fr, "GDPLayer") + "/" + opn
    if has("DSALayer"):
        sub = "select" if has("prefill_select") else ("dense" if has("DSALayer.attend") else "proj_cache")
        return "dsa_" + sub, _below(fr, "DSALayer") + "/" + opn
    if has("DenseFFN"):
        return "dense_ffn", _below(fr, "DenseFFN") + "/" + opn
    if has("MoELayer"):
        return "moe", _below(fr, "MoELayer") + "/" + opn
    return "other", (fr[-1] if fr else "?") + "/" + opn


def _owner(quals):
    for q in quals:
        for c in ("GDPLayer", "DSALayer", "MoELayer", "DenseFFN"):
            if q.startswith(c):
                return c
    return "?"


def _inner(fr, mod):
    for f in fr:
        if f.startswith(mod + ":"):
            return f
    return None


def _below(fr, cls):
    """the frame chain from the class method down to the innermost nc95 frame (max 2 levels)"""
    idx = next(i for i, f in enumerate(fr) if f.split(":", 1)[1].startswith(cls))
    chain = [fr[idx]] + ([fr[idx - 1]] if idx >= 1 else []) + ([fr[0]] if idx >= 2 else [])
    return ">".join(c.split(":", 1)[1] if c.split(":", 1)[0] in ("dsa", "gdp", "moe") else c for c in chain)


def analyze(prefix, detail=False):
    s = json.load(open(prefix + ".json"))
    rows = [json.loads(l) for l in gzip.open(prefix + ".records.jsonl.gz", "rt")]
    labels = s["labels"]
    ll = sorted(s["launch_label"])
    ids = [x[0] for x in ll]
    layers = s["layers"]
    res = {"P": s["P"], "wall_s_profiled_unlabelled": s["wall_s_profiled_unlabelled"],
           "wall_s_labelled": s["wall_s_labelled"], "load": [s["load_start"], s["load_end"]], "chips": {}}
    for chip in sorted({r[0] for r in rows}):
        rs = sorted((r for r in rows if r[0] == chip), key=lambda r: r[3])
        # start / end are device clock cycles: cycles per ns from the programs' own (end - start) / duration
        ghz = sum(r[4] - r[3] for r in rs) / max(1, sum(r[2] for r in rs))
        cat = defaultdict(float)
        part = defaultdict(lambda: [0.0, 0])
        per_layer = defaultdict(float)
        per_lc = defaultdict(float)
        idle_by = defaultdict(float)
        seg_ms = defaultdict(float)
        idle = 0.0
        hi = None
        big_gaps = []
        for r in rs:
            i = bisect.bisect_right(ids, r[1]) - 1
            op, stack, bi, seg = labels[ll[i][1]] if i >= 0 else ("?", "", -1, -1)
            c, p = category(op, stack, layers, bi)
            ms = r[2] / 1e6
            cat[c] += ms
            part[(c, p)][0] += ms
            part[(c, p)][1] += 1
            if bi >= 0:
                per_layer[bi] += ms
                per_lc[(layers[str(bi)] if str(bi) in layers else "?", c)] += ms
            seg_ms[seg] += ms
            if hi is not None and r[3] > hi:
                g = (r[3] - hi) / ghz / 1e6
                idle += g
                idle_by[c] += g
                if g > 0.2:
                    big_gaps.append((g, c, p, bi, seg))
            hi = r[4] if hi is None else max(hi, r[4])
        span = (hi - rs[0][3]) / ghz / 1e6
        tot = sum(cat.values())
        res["chips"][chip] = {
            "programs": len(rs), "clock_ghz": ghz, "kernel_ms": tot, "span_ms": span, "idle_ms": idle,
            "category": sorted(([k, v, 100 * v / span] for k, v in cat.items()), key=lambda x: -x[1]),
            "idle_before": sorted(([k, v] for k, v in idle_by.items()), key=lambda x: -x[1]),
            "parts": sorted(([k[0], k[1], v[0], v[1]] for k, v in part.items()), key=lambda x: -x[2])[: 200 if detail else 60],
            "layer_class": sorted(([k[0], k[1], v] for k, v in per_lc.items()), key=lambda x: -x[2]),
            "per_layer": sorted([k, v] for k, v in per_layer.items()),
            "segments": sorted([k, v] for k, v in seg_ms.items()),
            "big_gaps": sorted(big_gaps, reverse=True)[:30],
        }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("--json")
    ap.add_argument("--detail", action="store_true")
    a = ap.parse_args()
    res = analyze(a.prefix, a.detail)
    print(f"P {res['P']} wall unlabelled {res['wall_s_profiled_unlabelled']:.3f} s labelled {res['wall_s_labelled']:.3f} s load {res['load']}")
    for chip, c in res["chips"].items():
        print(f"chip {chip}: clock {c['clock_ghz']:.3f} GHz programs {c['programs']} kernel {c['kernel_ms']:.1f} ms span {c['span_ms']:.1f} idle {c['idle_ms']:.1f}")
        for k, v, pct in c["category"]:
            print(f"   {k:14s} {v:9.1f} ms {pct:5.1f}%")
        print("   idle before:", [(k, round(v, 1)) for k, v in c["idle_before"][:8]])
        for k in c["parts"][:40]:
            print(f"     {k[0]:12s} {k[2]:8.1f} ms {k[3]:6d}  {k[1]}")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
