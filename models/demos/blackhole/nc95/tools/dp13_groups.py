# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DP13: per-family-group decode table (ms per step, chip 0, median over the profiled steps) from dp11_profile --mode
prof outputs, using dp13_families' classifier. Groups: GDP (gdp_step, gdp_commit, gdp qkvz / db / wo linears), DSA
(score, gather, top-k, attend, softmax, ln, glue, kv write, dsa qkv / iwq / iwp / wo linears), MoE (experts_idx,
moe_route, gate / down / up / sw1 / sw2, relu2, dense ffn w1 / w2), AR / CCL (all_gather ARs, N39 unshard, AR glue),
resid / ln (resid.run incl. norms), MTP layer (every program of the drafter units draft / chain / draft_sel /
chain_copy except their heads), head / sampler (LM head chunks + unshard, sampler, head gathers, spec_ctl), DS
conversions, other glue; plus device idle (gaps between programs) per group (charged to the program after the gap).
    python dp13_groups.py p8.json [--json out.json]
"""
import argparse
import json
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import dp13_families as F  # noqa: E402

MTP_UNITS = ("draft", "chain", "draft_sel", "chain_copy")


def group_of(fm, name, unit):
    if unit in MTP_UNITS:
        return "MTP layer"
    if fm in ("lm_head", "sampler", "head_gather", "spec_ctl"):
        return "head / sampler"
    if fm in ("gdp_linears", "gdp_step", "gdp_commit") or (name or "").startswith("gdp_"):
        return "GDP"
    if fm.startswith("dsa") or (name or "").startswith("dsa_"):
        return "DSA"
    if fm in ("experts_idx", "moe_linears", "moe_shared", "moe_route", "relu2") or (name or "").startswith(("moe_", "ffn_")):
        return "MoE / FFN"
    if fm in ("all_reduce", "ar_unshard", "ar_glue"):
        return "AR / CCL"
    if fm == "resid":
        return "resid / ln"
    if fm == "ds_conv":
        return "DS conversions"
    return "other glue"


def step_groups(progs, labels, chip, f, kind_rows):
    rs = sorted(([p[1] / f, p[2] / f] + list(p[3:]) for p in progs if p[0] == chip), key=lambda p: p[0])
    g = defaultdict(lambda: [0, 0.0, 0.0])
    pos = defaultdict(int)
    prev_end = None
    last_key = last_fm = last_lin = None
    for s, e, k, cores, li in rs:
        op, comp, site, layer, kind, path = labels[li]
        u = F.unit_of(path, comp)
        fm = F.family(op, comp, site, kind)
        gap = 0.0 if prev_end is None else max(0.0, s - prev_end)
        prev_end = e if prev_end is None else max(prev_end, e)
        key = (u, layer)
        if key != last_key:
            pos[key] = 0
            last_key = key
        name = None
        if fm == "ds_linear":
            seq = F.linear_seq(kind if layer >= 0 else "-", u)
            i = pos[key]
            pos[key] += 1
            name = seq[i] if i < len(seq) else f"?{i}"
            last_lin = name
        elif fm in ("gdp_linears", "moe_linears", "moe_shared", "dsa_linears"):
            pos[key] += 2
        elif fm == "dsa_scoregather":
            fm = "ar_unshard" if last_lin == "dsa_wo" else ("dsa_gather" if last_fm == "dsa_topk" else "dsa_score")
        last_fm = fm
        gr = group_of(fm, name, u)
        g[gr][0] += 1
        g[gr][1] += k / 1e6
        g[gr][2] += gap / 1e6
    span = (max(r[1] for r in rs) - rs[0][0]) / 1e6
    return g, span


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--chip", type=int, default=0)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    d = json.load(open(a.file))
    labels = d["labels"]
    f = F.clock_scale([p for st in d.get("spec", []) for p in st["programs"]])
    out = {"file": a.file, "load": [d.get("load_start"), d.get("load_end")]}
    for step, lst in (("spec", [st["programs"] for st in d.get("spec", [])]),
                      ("plain", [d["plain"]["programs"]] if "plain" in d else [])):
        if not lst:
            continue
        res = [step_groups(p, labels, a.chip, f, None) for p in lst]
        names = set().union(*[r[0].keys() for r in res])
        tab = {n: {"progs": statistics.median(r[0].get(n, [0, 0, 0])[0] for r in res),
                   "ms": statistics.median(r[0].get(n, [0, 0, 0])[1] for r in res),
                   "idle_ms": statistics.median(r[0].get(n, [0, 0, 0])[2] for r in res)} for n in names}
        span = statistics.median(r[1] for r in res)
        out[step] = {"groups": tab, "span_ms": span}
        print(f"## {step} ({a.file.rsplit('/', 1)[-1]}) span {span:.2f} ms")
        tk = ti = 0
        for n, v in sorted(tab.items(), key=lambda kv: -kv[1]["ms"]):
            tk += v["ms"]
            ti += v["idle_ms"]
            print(f"{n:16s} {v['progs']:6.0f} {v['ms']:7.3f} {v['idle_ms']:7.3f}")
        print(f"{'TOTAL':16s} {'':6s} {tk:7.3f} {ti:7.3f}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
