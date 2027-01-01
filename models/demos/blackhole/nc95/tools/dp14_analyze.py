# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DP14 analysis (CPU only) of tools/dp14_profile outputs: the prof file (device programs per measured step) and,
optionally, the time file (profiler-off walls and N38's host split of the same points).

Per point (ctx:1..4, near8k:2..4), chip 0 (--chip), median over the measured steps:
  1. families and groups with DP13's classifier unchanged (dp13_families.family / analyze_step, dp13_groups,
     dp13_gaps), the DS linears named by the weight each multiplied (label_w) instead of by position: in a cached
     layer the router's down / gate run before the mixer (N38 A), so DP13's positional names would be wrong there
     (and would misfile the DSA wo's AR unshard); the check prints how many linears differ from the positional name,
     split by cached / resident layers (resident layers must show 0);
  2. the expert-cache cuts on the device: a segment boundary is a change of (trace id, trace counter) between two
     programs; the device gap there is the cut's wait on the host (read, CPU miss sum, write, next segment's launch).
     Per step: cuts, their total gap, per layer; and the part after the last cut (its span, kernel ms by group,
     idle): T1's "rest";
  3. what grows with the live count: per family, programs and ms at each point, ms per added stream, and whether
     the programs grow with the streams (one program per stream, run one after another) or stay one batched program;
  4. with --time: the measured step (profiler off) against the sum: host pre / post, device span (profiled),
     the profiled step's own wall; the cut host parts (cut_read / cut_kernel / cut_host) and the tail (device after
     the last cut + readback); what is left unexplained.

    python dp14_analyze.py p.json [--time t.json] [--chip 0] [--json out.json]
"""

import argparse
import json
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import dp13_families as F  # noqa: E402
import dp13_gaps as GP  # noqa: E402
import dp13_groups as G  # noqa: E402

_ORIG_SEQ = F.linear_seq
SPLIT = ("pre", "cuts", "enqueue", "tail", "between", "post", "total", "cut_read", "cut_kernel", "cut_host")


class _Named:
    """linear_seq for a label that knows its weight: every position is that weight's name"""

    def __init__(self, name):
        self.name = name

    def __len__(self):
        return 1 << 30

    def __getitem__(self, i):
        return self.name


def linear_seq(kind, unit):
    if isinstance(kind, str) and kind.startswith("@"):
        return _Named(kind[1:])
    return _ORIG_SEQ(kind, unit)


_ORIG_FAM = F.family
_ORIG_GROUP = G.group_of
# programs DP13 never saw (merged after it): N49's fused AR transport, N43's fused sparse attention per lane and the
# lane slices / concats around it. Everything DP13 classified keeps DP13's family.
NEW_SITES = {"line_gather.launch": "ar_gather", "sparse_attend.attend": "dsa_sparse_attend"}


def family(op, comp, site, kind):
    if comp == XIDX_COMP:
        return "experts_idx"
    if comp == QO_COMP:
        return "dsa_qo_rows"
    if site in NEW_SITES:
        return NEW_SITES[site]
    if site == "dsa.<lambda>" and op.endswith("slice"):
        return "dsa_lane_slice"
    if site == "dsa.lanes_attend" and op.endswith("concat"):
        return "dsa_lane_concat"
    return _ORIG_FAM(op, comp, site, kind)


def group_of(fm, name, unit):
    if fm == "ar_gather":
        return "AR / CCL" if unit not in G.MTP_UNITS else "MTP layer"
    return _ORIG_GROUP(fm, name, unit)


def install():
    """dp13_families / groups / gaps look linear_seq, family and group_of up at call time: route weight-named labels
    and the new sites through them"""
    F.linear_seq = linear_seq
    F.family = family
    G.group_of = group_of


DSA_COMP, AR_COMP, XIDX_COMP, QO_COMP = "dsa.fused", "ar_rows.unshard", "experts_idx.gather", "sparse_attend.rows"


def recover_comp(labels, steps, chip_seq=True):
    """The component field of a label is the outermost nc95 frame outside the drivers (dp11_profile._label); the DP14
    profile ran with dp14_profile itself outside dp11's driver set, so every label's component reads
    "dp14_profile.<module>". Second, N49 B1 runs both the AR unshards and the indexed experts (experts_idx with the
    gather inside, XIDX) through line_gather.launch, so they share one site and one label: per (step, chip, label) a
    MoE unit's 3 line_gather programs are unshard, experts, unshard; the experts one (the middle, which is also the
    longest at every point) gets component experts_idx.gather and DP13's experts_idx family. DP13's classifier reads it for one decision only that the site does not settle: a
    fused.run program is the DSA's score / gather (component dsa.*) or an N39 AR unshard (else). Recovered here from
    the program order: a fused.run next to a dsa_select.topk program (the score before it, the gather after it) is the
    DSA's, any other is an unshard. Other labels get component = site (head_sample / samp_ctl / spec_ctl prefixes,
    the only other component tests, are the same on the site). Returns (labels', steps' programs with label ids
    remapped)."""
    ext = []
    for op, comp, site, layer, kind, path in labels:
        c = site if str(comp).startswith("dp14_profile") else comp
        ext.append([op, c, site, layer, kind, path])
    var = {}

    def variant(li, comp):
        k = (li, comp)
        if k not in var:
            op, _, site, layer, kind, path = ext[li]
            var[k] = len(ext)
            ext.append([op, comp, site, layer, kind, path])
        return var[k]

    out = []
    for progs in steps:
        new = [list(p) for p in progs]
        for chip in {p[0] for p in progs}:
            idx = sorted((i for i, p in enumerate(progs) if p[0] == chip), key=lambda i: progs[i][1])
            for j, i in enumerate(idx):
                li = progs[i][5]
                if labels[li][2] != "fused.run" or not str(labels[li][1]).startswith("dp14_profile"):
                    continue
                nb = [labels[progs[idx[x]][5]][2] for x in (j - 1, j + 1) if 0 <= x < len(idx)]
                comp = (QO_COMP if "sparse_attend.attend" in nb else DSA_COMP if "dsa_select.topk" in nb
                        else AR_COMP)
                new[i][5] = variant(li, comp)
            by = {}
            for i in idx:
                if labels[progs[i][5]][2] == "line_gather.launch":
                    by.setdefault(progs[i][5], []).append(i)
            for li, ii in by.items():
                if len(ii) % 3 == 0 and (labels[li][4] == "-" or "moe" in str(labels[li][4])):
                    for g in range(0, len(ii), 3):
                        x = max(ii[g:g + 3], key=lambda i: progs[i][2] - progs[i][1])
                        new[x][5] = variant(li, XIDX_COMP)
        out.append(new)
    return ext, out


def named_labels(labels, label_w):
    """labels with a DS linear's layer-kind field replaced by "@<weight name>" (the only use of the kind for a
    ds_linear program is its positional name); MTP-layer linears (layer -1) keep DP13's sequence"""
    out = []
    for lab, w in zip(labels, label_w or [None] * len(labels)):
        op, comp, site, layer, kind, path = lab
        if w and layer >= 0 and F.family(op, comp, site, kind) == "ds_linear":
            out.append([op, comp, site, layer, "@" + w, path])
        else:
            out.append(list(lab))
    return out


def name_check(progs, labels, label_w, chip, cached):
    """DS linears whose weight name differs from DP13's positional name, cached vs resident layers"""
    pos = defaultdict(int)
    last = None
    res = {"cached": [0, 0], "resident": [0, 0]}
    for p in sorted((p for p in progs if p[0] == chip), key=lambda p: p[1]):
        op, comp, site, layer, kind, path = labels[p[5]]
        u = F.unit_of(path, comp)
        if (u, layer) != last:
            pos[(u, layer)] = 0
            last = (u, layer)
        fm = F.family(op, comp, site, kind)
        if fm in ("gdp_linears", "moe_linears", "moe_shared", "dsa_linears"):  # two of the sequence's linears in one program
            pos[(u, layer)] += 2
        if fm != "ds_linear":
            continue
        seq = _ORIG_SEQ(kind if layer >= 0 else "-", u)
        i = pos[(u, layer)]
        pos[(u, layer)] += 1
        w = (label_w or [None] * len(labels))[p[5]]
        if layer < 0 or not w:
            continue
        k = "cached" if layer in cached else "resident"
        res[k][0] += 1
        res[k][1] += int((seq[i] if i < len(seq) else None) != w)
    return {k: {"linears": v[0], "differ": v[1]} for k, v in res.items()}


def cuts(progs, trace, labels, chip, f):
    """segment boundaries (trace id / counter changes) on `chip`: [(gap us, layer before, family before, family after)],
    and the last segment: span us, kernel us by group, idle us"""
    rows = sorted(([p[1] / f, p[2] / f, p[3], p[5], tuple(t)] for p, t in zip(progs, trace) if p[0] == chip),
                  key=lambda r: r[0])
    out, prev_end, prev_seg, prev_lab = [], None, None, None
    last_start = rows[0][0] if rows else 0
    for s, e, k, li, seg in rows:
        if prev_seg is not None and seg != prev_seg:
            op, comp, site, layer, kind, path = labels[li]
            pop, pcomp, psite, player, pkind, ppath = labels[prev_lab]
            out.append((max(0.0, s - prev_end) / 1e3, player, F.family(pop, pcomp, psite, pkind),
                        F.family(op, comp, site, kind)))
            last_start = s
        prev_end = e if prev_end is None else max(prev_end, e)
        prev_seg, prev_lab = seg, li
    tail = [r for r in rows if r[0] >= last_start]
    grp = defaultdict(float)
    pend, idle = None, 0.0
    for s, e, k, li, seg in tail:
        op, comp, site, layer, kind, path = labels[li]
        fm = F.family(op, comp, site, kind)
        grp[G.group_of(fm, None, F.unit_of(path, comp))] += k / 1e3
        if pend is not None:
            idle += max(0.0, s - pend)
        pend = e if pend is None else max(pend, e)
    span = ((max(r[1] for r in tail) - tail[0][0]) / 1e3) if tail else 0.0
    return out, {"span_us": span, "kernel_us": dict(grp), "idle_us": idle / 1e3, "programs": len(tail)}


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def point_rows(pt):
    """rows per lane: verify R*n etc. as dp13_families.main sets them for B lanes"""
    B, R = pt["n"], 3
    return {"verify": R * B, "draft": R * B, "chain": B, "plain": B, "_B": B}


def analyze_point(pt, labels, label_w, chip, cached):
    labels, progs = recover_comp(labels, [st["programs"] for st in pt["steps"]])
    label_w = list(label_w or [])
    label_w += [None] * (len(labels) - len(label_w))  # the recovered variants are fused.run programs: no weight
    steps = [dict(st, programs=p) for st, p in zip(pt["steps"], progs)]
    progs_all = [p for st in steps for p in st["programs"]]
    f = F.clock_scale(progs_all)
    W = int(statistics.mean(statistics.mean(st["pos"]) for st in steps))
    epc = lambda R: 5.0 * {1: 1, 2: 1.7, 3: 2.24, 4: 2.7, 6: 4.2}.get(R, R)  # noqa: E731 (DP13's default model)
    nl = named_labels(labels, label_w)
    fams, spans, grps, cut_l, tails, checks, idle = [], [], [], [], [], [], []
    for st in steps:
        fam, lin, span = F.analyze_step(st["programs"], nl, chip, f, point_rows(pt), W, epc)
        fams.append(fam)
        spans.append(span)
        g, _ = G.step_groups(st["programs"], nl, chip, f, None)
        grps.append(g)
        cl, tl = cuts(st["programs"], st["trace"], nl, chip, f)
        cut_l.append(cl)
        tails.append(tl)
        checks.append(name_check(st["programs"], labels, label_w, chip, cached))
    famt = F.summarize(fams)
    groups = {n: {"progs": med(g.get(n, [0, 0, 0])[0] for g in grps), "ms": med(g.get(n, [0, 0, 0])[1] for g in grps),
                  "idle_ms": med(g.get(n, [0, 0, 0])[2] for g in grps)} for n in set().union(*[g.keys() for g in grps])}
    per_layer = defaultdict(list)
    for cl in cut_l:
        d = defaultdict(float)
        for gap, layer, fb, fa in cl:
            d[layer] += gap
        for k, v in d.items():
            per_layer[k].append(v)
    big = sorted((c for c in cut_l[0]), key=lambda c: -c[0])[:8] if cut_l else []
    return {
        "point": pt["point"], "n": pt["n"], "ids": pt["ids"], "W": W, "span_ms": med(spans),
        "kernel_ms": sum(v["ms"] for v in famt.values()), "idle_ms": sum(v["idle_ms"] for v in famt.values()),
        "families": famt, "groups": groups,
        "cuts": {"n": med(len(c) for c in cut_l), "gap_ms": med(sum(x[0] for x in c) / 1e3 for c in cut_l),
                 "per_layer_us": {str(k): med(v) for k, v in sorted(per_layer.items())},
                 "transitions": sorted({f"{fb}->{fa}" for c in cut_l for _, _, fb, fa in c}),
                 "largest_step0": [[round(g, 2), layer, fb, fa] for g, layer, fb, fa in big]},
        "after_last_cut": {"span_ms": med(t["span_us"] / 1e3 for t in tails),
                           "idle_ms": med(t["idle_us"] / 1e3 for t in tails),
                           "programs": med(t["programs"] for t in tails),
                           "kernel_ms": {k: med(t["kernel_us"].get(k, 0.0) / 1e3 for t in tails)
                                         for k in set().union(*[t["kernel_us"].keys() for t in tails])}},
        "name_check": checks[0] if checks else None,
        "prof_wall_ms": med(st["ms"] for st in steps),
        "capacity": pt.get("capacity"),
    }


def growth(res):
    """per family: programs and ms per point of each arm; per added stream (ms(n) - ms(1)) / (n - 1); 'per stream'
    when the programs grow ~ n (the stream's programs run one after another), 'batched' when they stay the same"""
    out = {}
    for arm in ("ctx", "near8k"):
        pts = [r for r in res if r["point"].startswith(arm + ":") or (arm == "near8k" and r["point"] == "ctx:1")]
        pts.sort(key=lambda r: r["n"])
        if len(pts) < 2:
            continue
        names = set().union(*[r["families"].keys() for r in pts])
        tab = {}
        for nm in names:
            pr = [r["families"].get(nm, {}).get("n", 0) for r in pts]
            ms = [r["families"].get(nm, {}).get("ms", 0.0) for r in pts]
            n0, n1 = pts[0]["n"], pts[-1]["n"]
            ratio = (pr[-1] / pr[0]) if pr[0] else None
            how = None
            if ratio is not None:
                how = "per stream" if ratio >= 0.75 * n1 / n0 else ("batched" if ratio <= 1.25 else "partly per stream")
            tab[nm] = {"n": [r["n"] for r in pts], "progs": pr, "ms": [round(x, 4) for x in ms],
                       "ms_per_added_stream": round((ms[-1] - ms[0]) / (n1 - n0), 4), "programs": how}
        out[arm] = dict(sorted(tab.items(), key=lambda kv: -kv[1]["ms_per_added_stream"]))
    return out


def reconcile(res, tdata):
    """profiler-off steps vs the profiled device span, per point"""
    if not tdata:
        return {}
    by = {p["point"]: p for p in tdata.get("points", [])}
    out = {}
    for r in res:
        tp = by.get(r["point"])
        if tp is None:
            continue
        sp = [s["split"] for s in tp["steps"] if s.get("split")]
        split = {k: med(x.get(k) for x in sp) for k in SPLIT} if sp else {}
        ms = med(s["ms"] for s in tp["steps"])
        dev_host = sum(split.get(k) or 0 for k in ("cuts", "enqueue", "tail"))
        out[r["point"]] = {
            "time_ms": ms, "split": split, "prof_span_ms": r["span_ms"], "prof_wall_ms": r["prof_wall_ms"],
            "kernel_ms": r["kernel_ms"], "device_idle_ms": r["idle_ms"], "cut_gap_ms": r["cuts"]["gap_ms"],
            "after_last_cut_ms": r["after_last_cut"]["span_ms"],
            # host view of the device part (first exec -> last readback) minus the profiled device span: readback,
            # launch latency and the profiler's own inflation of the span (prof_wall - time) read together
            "device_part_host_ms": round(dev_host, 3) if split else None,
            "unexplained_ms": round(dev_host - r["span_ms"], 3) if split and r["span_ms"] else None,
            "host_outside_ms": round((split.get("pre") or 0) + (split.get("post") or 0) + (split.get("between") or 0), 3)
            if split else None,
            "profiler_inflation_ms": round(r["prof_wall_ms"] - ms, 3) if ms and r["prof_wall_ms"] else None,
            "hits_per_step": med(s["d"].get("hits") for s in tp["steps"]),
            "misses_per_step": med(s["d"].get("misses") for s in tp["steps"]),
            "cpu_ms_per_step": med(s["d"].get("cpu_ms") for s in tp["steps"]),
        }
    return out


def report(res, gr, rec, out=print):
    for r in res:
        out(f"\n## {r['point']} n={r['n']} {r['ids']} W~{r['W']}: span {r['span_ms']:.2f} ms, kernel {r['kernel_ms']:.3f}, "
            f"idle {r['idle_ms']:.3f}; cuts {r['cuts']['n']} gap {r['cuts']['gap_ms']:.3f} ms; after the last cut "
            f"{r['after_last_cut']['span_ms']:.3f} ms; prof wall {r['prof_wall_ms']}")
        for g, v in sorted(r["groups"].items(), key=lambda kv: -kv[1]["ms"]):
            out(f"   {g:16s} {v['progs']:6.0f} {v['ms']:7.3f} {v['idle_ms']:7.3f}")
        out(f"   name check {r['name_check']}  capacity {r['capacity'] and {k: r['capacity'][k] for k in ('support', 'fits', 'programs_max', 'same_count')}}")
    for arm, tab in gr.items():
        out(f"\n## growth {arm} (ms per added stream, programs)")
        for nm, v in list(tab.items())[:25]:
            out(f"   {nm:18s} {v['ms_per_added_stream']:8.4f}  progs {v['progs']}  ms {v['ms']}  {v['programs']}")
    if rec:
        out("\n## reconcile (profiler off vs profiled)")
        for p, v in rec.items():
            out(f"   {p}: time {v['time_ms']} = pre/post/between {v['host_outside_ms']} + device part (host view) "
                f"{v['device_part_host_ms']} [prof span {v['prof_span_ms']:.3f}, unexplained {v['unexplained_ms']}]; "
                f"cut host read/kernel/host {[v['split'].get(k) for k in ('cut_read', 'cut_kernel', 'cut_host')]}; "
                f"tail {v['split'].get('tail')}; inflation {v['profiler_inflation_ms']}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("prof")
    ap.add_argument("--time")
    ap.add_argument("--chip", type=int, default=0)
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    install()
    d = json.load(open(a.prof))
    cached = set(d.get("cached_blocks") or [])
    res = [analyze_point(pt, d["labels"], d.get("label_w"), a.chip, cached) for pt in d["points"] if pt["steps"]]
    gr = growth(res)
    rec = reconcile(res, json.load(open(a.time)) if a.time else None)
    report(res, gr, rec)
    if a.json:
        json.dump({"points": res, "growth": gr, "reconcile": rec, "cached_blocks": sorted(cached),
                   "load": [d.get("load_start"), d.get("load_end")]}, open(a.json, "w"), indent=1, default=list)
    return res, gr, rec


if __name__ == "__main__":
    main()
