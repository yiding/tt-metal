# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DP11: summarize tools/dp11_profile.py --mode prof outputs (CPU only).

Per measured spec step and chip: kernel sum, span, device idle (gaps between programs, attributed to the unit of the
program after the gap), and kernel time by unit / (unit, layer class) / (unit, site) / op. Units:
  verify      target forward of the R (x B) rows      vhead   target head + head_sample draw rows (sample_rows)
  accept      spec_ctl/samp_ctl accept, residual draw, final      commit  gdp_commit (abuf)
  draft       drafter pass on R rows + row select     dhead   drafter head + draw (pick_s / sample_rows)
  chain       drafter 1-row passes                    chead   chain heads + draws
  emb         device embedding lookups                advance next verify positions
  plain       plain sampled 1-row step (target), phead its head + draw

    python tools/dp11_analyze.py prof_8k.json [more.json] [--json summary.json]
"""

import argparse
import json
import statistics
from collections import defaultdict


def unit_of(path, comp):
    """coarse unit from the labeller's unit path 'f1/f2|callee'"""
    if path in ("-", "other", "?"):
        return "other"
    fs, callee = path.split("|", 1)
    fs = fs.split("/")
    if comp.startswith("head_sample") and fs[-1] == "_run" and len(fs) > 1:
        fs, callee = fs[:-1], "model.sample_rows"  # head_sample's own _run (not Decoder._run): the head draw
    inner = fs[-1]
    if inner == "_run":
        return "phead" if "sample_rows" in callee or "head" in callee else "plain"
    if inner == "_pick_s":
        if "sample_rows" in callee or "head" in callee:
            return "chead" if "_chain_s" in fs else "dhead"
        return "pick"
    if inner == "_verify_s":
        if callee.endswith("forward_x") or callee == "ttnn.copy":
            return "verify"
        if callee.endswith("sample_rows"):
            return "vhead"
        if "gdp_commit" in callee:
            return "commit"
        return "accept"
    if inner in ("_draft_s", "_draft"):
        return "draft" if callee.endswith("mtp_x") else ("dhead" if "head" in callee else "draft_sel")
    if inner in ("_chain_s", "_chain"):
        return "chain" if callee.endswith("mtp_x") else ("chead" if "head" in callee else "chain_copy")
    if inner in ("_step_units_s", "_step_units"):
        if "lookup" in callee:
            return "emb"
        if "advance" in callee:
            return "advance"
        return "step_misc:" + callee
    return inner.strip("_") + ":" + callee


def layer_class(unit, layer, kind, site):
    if layer >= 0:
        return f"L:{kind}"
    if unit in ("draft", "chain"):
        return "mtp"
    if site.startswith("model.") or site.startswith("ops."):
        return "model:" + site.split(".", 1)[1]
    return "-"


def clock_scale(progs):
    """profiler start / end stamps are device cycles, kernel_ns is ns: cycles per ns from the data (BH AICLK ~1.35)"""
    cyc = sum(p[2] - p[1] for p in progs)
    ns = sum(p[3] for p in progs)
    return cyc / ns if ns else 1.0


def step_summary(progs, labels, chip, f=1.0):
    rows = sorted(([p[0], p[1] / f, p[2] / f] + list(p[3:]) for p in progs if p[0] == chip), key=lambda p: p[1])
    if not rows:
        return None
    agg = {k: defaultdict(lambda: [0.0, 0]) for k in ("unit", "unit_class", "unit_site", "op", "class", "unit_op")}
    idle = defaultdict(float)
    prev_end = None
    for chip_, s, e, k, cores, li in rows:
        op, comp, site, layer, kind, path = labels[li]
        u = unit_of(path, comp)
        lc = layer_class(u, layer, kind, site)
        for key, v in (("unit", u), ("unit_class", f"{u}|{lc}"), ("unit_site", f"{u}|{comp}"), ("op", op),
                       ("class", lc), ("unit_op", f"{u}|{op}")):
            agg[key][v][0] += k / 1e6
            agg[key][v][1] += 1
        if prev_end is not None:
            idle[u] += max(0, s - prev_end) / 1e6
        prev_end = e if prev_end is None else max(prev_end, e)
    out = {"programs": len(rows), "kernel_ms": sum(r[3] for r in rows) / 1e6,
           "span_ms": (max(r[2] for r in rows) - rows[0][1]) / 1e6, "idle_ms": sum(idle.values()),
           "idle_by_unit": dict(sorted(idle.items(), key=lambda kv: -kv[1]))}
    for k, d in agg.items():
        out[k] = sorted(([n, v[0], v[1]] for n, v in d.items()), key=lambda x: -x[1])
    return out


def merge(steps, key):
    """median over steps of a [name, ms, n] table"""
    acc = defaultdict(list)
    cnt = {}
    for s in steps:
        for n, ms, c in s[key]:
            acc[n].append(ms)
            cnt[n] = c
    ns = len(steps)
    return sorted(([n, statistics.median(v + [0.0] * (ns - len(v))), cnt[n]] for n, v in acc.items()),
                  key=lambda x: -x[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--json", default="")
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()
    summ = {}
    for f in a.files:
        d = json.load(open(f))
        labels = d["labels"]
        res = {"prompt_len": d["prompt_len"], "bucket": d.get("bucket"), "args": d["args"],
               "load": [d.get("load_start"), d.get("load_end")]}
        for chip in (0, 1):
            f = clock_scale([p for s in d.get("spec", []) for p in s["programs"]])
            res["clock_ghz"] = f
            steps = [step_summary(s["programs"], labels, chip, f) for s in d.get("spec", [])]
            steps = [s for s in steps if s]
            if not steps:
                continue
            r = {"accepted": [s["accepted"] for s in d["spec"]], "n_steps": len(steps)}
            for k in ("programs", "kernel_ms", "span_ms", "idle_ms"):
                r[k] = statistics.median(s[k] for s in steps)
            r["idle_by_unit"] = merge([{"t": [[n, v, 0] for n, v in s["idle_by_unit"].items()]} for s in steps], "t")
            for k in ("unit", "unit_class", "unit_site", "op", "class", "unit_op"):
                r[k] = merge(steps, k)
            if "plain" in d:
                ps = step_summary(d["plain"]["programs"], labels, chip, f)
                if ps:
                    r["plain"] = ps
            res[f"chip{chip}"] = r
        summ[f] = res
        c0 = res.get("chip0")
        if not c0:
            continue
        print(f"== {f}: clock {res.get('clock_ghz', 0):.3f} cycles/ns, P {res['prompt_len']} bucket {res['bucket']} load {res['load']} accepted {c0['accepted']}")
        print(f"   spec step: {c0['programs']} programs, kernel {c0['kernel_ms']:.2f} ms, span {c0['span_ms']:.2f}, "
              f"idle {c0['idle_ms']:.2f}; chip1 kernel {res.get('chip1', {}).get('kernel_ms', 0):.2f}")
        print("   unit ms: " + ", ".join(f"{n} {ms:.2f}" for n, ms, _ in c0["unit"]))
        print("   idle ms: " + ", ".join(f"{n} {ms:.3f}" for n, ms, _ in c0["idle_by_unit"][:8]))
        print("   class ms: " + ", ".join(f"{n} {ms:.2f}" for n, ms, _ in c0["class"][:12]))
        print("   top unit|site:")
        for n, ms, c in c0["unit_site"][: a.top]:
            print(f"     {ms:7.3f} {c:5d}  {n}")
        if "plain" in c0:
            p = c0["plain"]
            print(f"   plain: {p['programs']} programs, kernel {p['kernel_ms']:.2f}, span {p['span_ms']:.2f}, "
                  f"idle {p['idle_ms']:.2f}")
            for n, ms, c in p["unit_site"][:12]:
                print(f"     {ms:7.3f} {c:5d}  {n}")
    if a.json:
        json.dump(summ, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
