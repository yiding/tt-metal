# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DP13 (copy of DP12's tools/dp12_families.py, classifier updated for N31 chunked head, N39 AR rows, N40 moe_route
multi-core): per-family decode table from dp11_profile --mode prof outputs (CPU only).

Per measured step (spec, and the plain step when the file has one) and chip: every program is put in a family
(DS linears by weight name, DS conversions, experts_idx, moe_route, gdp_step / gdp_commit, DSA parts, resid / norm,
relu2, all_reduce, LM head, sampler, glue) with programs, kernel ms, the device idle before each program (gap since
the previous program's end), cores, per-call median, bytes moved per card (model below), achieved GB/s and ideal ms
at 460 GB/s.

Bytes model (per card, TP2; bf8 = 1.0625 B, bf4 = 0.5625 B per element):
  DS linears: weight bytes (shapes from n6c's table; drafter eh 6144x3072 bf8); activations ignored.
  LM head: 3072 x 131072 bf8 = 427.8 MB per call.
  experts_idx: distinct on-card experts x 3.54 MB (768x4096 + 4096x768 bf4). Distinct count is not in the profile:
      --experts-per-card (default 5.0 at R=1; R rows use 5 * u(R), u from --union) is a model, flagged as such.
  gdp_step: fp32 state 12 heads x 128 x 64 x 4 B read + write (0.79 MB) + rows x 4 snapshots... (verify: + R x 0.39 MB
      snapshot writes) + projection tiles (32 x 9216 bf16 = 0.59 MB) read.
  gdp_commit: 40 states x 0.39 MB read + write.
  DSA score: index keys bf16 [W, 128] (256 B/key) at the bucket width W; gather: 2048 keys x 1 KB per row read +
      2 x 2048 x 256 x 2 B written per row; QK / PV: gathered K / V re-read per row (1 MB each); topk: W x 4 B x rows.
  resid / all_reduce / small ops: activations (tile-padded, 32 rows) - reported as bytes but the ideal is not
      meaningful (fixed-cost bound).

    python tools/dp12_families.py p.json [--b 1|2] [--json out.json]
"""

import argparse
import json
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from dp11_analyze import clock_scale, unit_of  # noqa: E402

MB = 1e6
BF8, BF4, BF16 = 1.0625, 0.5625, 2.0
LIN = {  # name: (K, N, bytes/elem) per card
    "gdp_qkvz": (3072, 9216, BF8), "gdp_db": (3072, 64, BF16), "gdp_wo": (768, 3072, BF8),
    "dsa_qkv": (3072, 2688, BF8), "dsa_iwq": (3072, 512, BF8), "dsa_iwp": (3072, 32, BF16), "dsa_wo": (2048, 3072, BF8),
    "moe_gate": (3072, 512, BF16), "moe_down": (3072, 768, BF8), "moe_up": (768, 3072, BF8),
    "moe_sw1": (3072, 2048, BF8), "moe_sw2": (2048, 3072, BF8), "ffn_w1": (3072, 6144, BF8), "ffn_w2": (6144, 3072, BF8),
    "mtp_eh": (6144, 3072, BF8), "head": (3072, 131072, BF8),
}
LIN_B = {k: K * N * b for k, (K, N, b) in LIN.items()}
SEQ = {"gdp": ["gdp_qkvz", "gdp_db", "gdp_wo"], "dsa": ["dsa_qkv", "dsa_iwp", "dsa_iwq", "dsa_wo"],
       "moe": ["moe_gate", "moe_down", "moe_up", "moe_sw1", "moe_sw2"], "dense": ["ffn_w1", "ffn_w2"], "none": []}
EXPERT_B = (768 * 4096 * 2) * BF4
GDP_STATE_B = 12 * 128 * 64 * 4


def linear_seq(kind, unit):
    if kind == "-":  # MTP layer (draft / chain): eh, then DSA, then MoE
        return ["mtp_eh"] + SEQ["dsa"] + SEQ["moe"]
    mixer, ffn = kind.split("+")
    return SEQ[mixer] + SEQ[ffn]


def family(op, comp, site, kind):
    o = op.replace("ttnn.", "")
    if site == "dsmm.linear" and o == "matmul":
        return "ds_linear"
    if site in ("dsmm.linear", "dsmm.shard_x", "dsmm.to_dram") and o == "to_memory_config":
        return "ds_conv"
    if (site == "ops.linear" and o == "matmul") or (site == "head.__call__" and o == "matmul") or (site == "linears.run" and comp == "ops.linear"):
        return "lm_head"  # tt/head.py
    if site in ("experts_idx.run",):
        return "experts_idx"
    if site == "moe_route.run":
        return "moe_route"
    if site == "linears.run":
        # tt/fused/linears: two of linear_seq's names in one program: wqkvz and wdb, the MoE's down and gate, or the DSA's wqkv and iwp
        return next((f"{c}_linears" for c in ("moe", "dsa") if comp.startswith(c)), "gdp_linears")
    if site == "shared_expert.run":  # linear_seq's sw1 and sw2 and what is between them
        return "moe_shared"
    if site == "gdp_step.run":
        return "gdp_step"
    if site == "gdp_commit.run":
        return "gdp_commit"
    if site == "fused.run":
        if not comp.startswith("dsa"):
            return "ar_unshard"  # N39 AR rows (ar_rows.unshard) in gdp / moe
        return "dsa_scoregather"  # split by order below (or the DSA wo's AR unshard)
    if site == "dsa_select.topk":
        return "dsa_topk"
    if site == "dsa.attend_selected" or (o in ("matmul", "softmax") and site.startswith("dsa.attend")):
        if o == "matmul":
            return "dsa_attend_mm"
        if o == "softmax":
            return "dsa_softmax"
        return "dsa_attend_glue"
    if site.startswith("kv_write"):
        return "dsa_kvwrite"
    if site == "ln.run":
        return "dsa_ln"
    if site in ("dsa.project", "ops.bf16") or (site == "ops.f32" and kind.startswith("dsa")):
        return "dsa_glue"
    if site.startswith("resid."):
        return "resid"
    if site.startswith("relu2"):
        return "relu2"
    if site == "ops.all_reduce":
        return "all_reduce" if o == "all_gather" else "ar_glue"
    if site in ("head_argmax.run", "head_sample.rows", "head_sample.residual", "head_sample._run") or comp.startswith("head_sample"):
        return "sampler"
    if comp.startswith(("samp_ctl", "spec_ctl.accept", "spec_ctl.pick", "spec_ctl.advance")) or site.startswith(("samp_ctl", "spec_ctl._run")):
        return "spec_ctl"
    if site == "model.gather0":
        return "head_gather"
    return "glue"


def analyze_step(progs, labels, chip, f, rows, ctx_w, epc):
    rs = sorted(([p[1] / f, p[2] / f] + list(p[3:]) for p in progs if p[0] == chip), key=lambda p: p[0])
    fam = defaultdict(lambda: {"n": 0, "k": 0.0, "idle": 0.0, "bytes": 0.0, "cores": [], "us": [], "units": set()})
    lin = defaultdict(lambda: {"n": 0, "k": 0.0, "us": [], "bytes": 0.0, "cores": []})
    pos = defaultdict(int)  # (unit, layer, exec) linear index
    sg = defaultdict(int)
    prev_end = None
    last_layer_key = None
    last_fm = None
    last_lin = None
    for s, e, k, cores, li in rs:
        op, comp, site, layer, kind, path = labels[li]
        u = unit_of(path, comp)
        fm = family(op, comp, site, kind)
        gap = 0.0 if prev_end is None else max(0.0, s - prev_end)
        prev_end = e if prev_end is None else max(prev_end, e)
        key = (u, layer)
        if key != last_layer_key:  # new layer pass: reset ordinal counters
            pos[key] = 0
            sg[key] = 0
            last_layer_key = key
        R = rows.get(u, 1)
        Rl = max(1, R // rows.get("_B", 1))  # DSA programs loop the lanes: rows per call = rows of one lane
        b = 0.0
        name = None
        if fm == "ds_linear":
            seq = linear_seq(kind if layer >= 0 else "-", u)
            i = pos[key]
            pos[key] += 1
            name = seq[i] if i < len(seq) else f"?{i}"
            last_lin = name
            b = LIN_B.get(name, 0.0)
        elif fm == "gdp_linears":
            pos[key] += 2
            b = LIN_B["gdp_qkvz"] + LIN_B["gdp_db"]
        elif fm == "moe_linears":
            pos[key] += 2
            b = LIN_B["moe_down"] + LIN_B["moe_gate"]
        elif fm == "moe_shared":
            pos[key] += 2
            b = LIN_B["moe_sw1"] + LIN_B["moe_sw2"]
        elif fm == "dsa_linears":
            pos[key] += 2
            b = LIN_B["dsa_qkv"] + LIN_B["dsa_iwp"]
        elif fm == "lm_head":
            b = LIN_B["head"]
        elif fm == "experts_idx":
            b = epc(R) * EXPERT_B
        elif fm == "gdp_step":
            b = 2 * GDP_STATE_B + 32 * 9216 * 2 + (R * GDP_STATE_B if R > 1 else 0)
        elif fm == "gdp_commit":
            b = 40 * 2 * GDP_STATE_B
        elif fm == "dsa_scoregather":
            sg[key] += 1
            if last_lin == "dsa_wo":  # N39: the DSA wo's AR-rows unshard
                fm = "ar_unshard"
            elif last_fm != "dsa_topk":  # the score precedes its top-k; the gather follows it (lanes loop both)
                fm = "dsa_score"
                b = ctx_w * 256
            else:
                fm = "dsa_gather"
                b = Rl * 2048 * (1024 + 1024)
        elif fm == "dsa_topk":
            b = ctx_w * 4 * Rl
        elif fm == "dsa_attend_mm":
            b = Rl * 2048 * 512  # K or V gathered, bf16 256 wide
        last_fm = fm
        d = fam[fm]
        d["n"] += 1
        d["k"] += k / 1e3
        d["idle"] += gap / 1e3
        d["bytes"] += b
        d["cores"].append(cores)
        d["us"].append(k / 1e3)
        d["units"].add(u)
        if name:
            l = lin[name]
            l["n"] += 1
            l["k"] += k / 1e3
            l["us"].append(k / 1e3)
            l["bytes"] += b
            l["cores"].append(cores)
    span = (max(r[1] for r in rs) - rs[0][0]) / 1e6
    return fam, lin, span


def summarize(steps):
    """median over steps of per-family numbers"""
    out = {}
    names = set().union(*[s.keys() for s in steps])
    for n in names:
        vals = [s.get(n) for s in steps]
        vals = [v for v in vals if v]
        out[n] = {
            "n": statistics.median(v["n"] for v in vals),
            "ms": statistics.median(v["k"] for v in vals) / 1e3,
            "idle_ms": statistics.median(v["idle"] for v in vals) / 1e3,
            "MB": statistics.median(v["bytes"] for v in vals) / MB,
            "us_med": statistics.median(x for v in vals for x in v["us"]),
            "cores_med": statistics.median(x for v in vals for x in v["cores"]),
            "units": sorted(set().union(*[v.get("units", set()) for v in vals])),
        }
        o = out[n]
        o["GBps"] = o["MB"] / o["ms"] if o["ms"] else 0.0
        o["ideal_ms"] = o["MB"] / 460.0
    return out


def table(title, s, total_span):
    print(f"\n## {title}  (span {total_span:.2f} ms)")
    print(f"{'family':18s} {'progs':>6s} {'kern ms':>8s} {'idle ms':>8s} {'us/call':>8s} {'cores':>5s} {'MB':>8s} {'GB/s':>6s} {'ideal':>6s}")
    tk = ti = 0
    for n, v in sorted(s.items(), key=lambda kv: -(kv[1]["ms"] + kv[1]["idle_ms"])):
        tk += v["ms"]
        ti += v["idle_ms"]
        print(f"{n:18s} {v['n']:6.0f} {v['ms']:8.3f} {v['idle_ms']:8.3f} {v['us_med']:8.1f} {v['cores_med']:5.0f} "
              f"{v['MB']:8.1f} {v['GBps']:6.0f} {v['ideal_ms']:6.3f}")
    print(f"{'TOTAL':18s} {'':6s} {tk:8.3f} {ti:8.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--chip", type=int, default=0)
    ap.add_argument("--epc1", type=float, default=5.0, help="distinct on-card experts per MoE call at R=1")
    ap.add_argument("--union", default="1:1,2:1.7,3:2.24,4:2.7,6:4.2", help="R:distinct-experts multiplier")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    d = json.load(open(a.file))
    labels = d["labels"]
    import re
    W = int(re.findall(r"\d+", str(d.get("bucket") or 8192))[0])
    un = {int(x.split(":")[0]): float(x.split(":")[1]) for x in a.union.split(",")}
    epc = lambda R: a.epc1 * un.get(R, R)  # noqa: E731
    B = int(d["args"].get("batch", 1))
    depth = int(d["args"].get("depth", 2))
    R = depth + 1
    rows = {"verify": R * B, "draft": R * B, "chain": B, "plain": B, "_B": B}
    f = clock_scale([p for st in d.get("spec", []) for p in st["programs"]])
    res = {"file": a.file, "bucket": W, "B": B, "load": [d.get("load_start"), d.get("load_end")]}
    specs = [analyze_step(st["programs"], labels, a.chip, f, rows, W, epc) for st in d.get("spec", [])]
    if specs:
        fam = summarize([s[0] for s in specs])
        lin = summarize([{k: dict(v, idle=0.0, units=set()) for k, v in s[1].items()} for s in specs])
        span = statistics.median(s[2] for s in specs)
        table(f"spec step B={B} ({a.file.rsplit('/', 1)[-1]}, W {W})", fam, span)
        table("  DS linears by weight (spec step)", lin, span)
        res["spec"] = {"families": fam, "linears": lin, "span_ms": span}
    if "plain" in d:
        pr = {"plain": B, "phead": B, "_B": B}
        fam, lin, span = analyze_step(d["plain"]["programs"], labels, a.chip, f, pr, W, epc)
        fs = summarize([fam])
        ls = summarize([{k: dict(v, idle=0.0, units=set()) for k, v in lin.items()}])
        table(f"plain step B={B}", fs, span)
        table("  DS linears by weight (plain)", ls, span)
        res["plain"] = {"families": fs, "linears": ls, "span_ms": span}
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1, default=list)


if __name__ == "__main__":
    main()
