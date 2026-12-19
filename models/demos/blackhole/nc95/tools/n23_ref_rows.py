# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N23 (CPU): which device path is off? The decode / prefill / pure-decode logit rows saved by
`n23_stat_gate.py --compare-only --save-rows rows.pt` against the CPU reference (reference/model.py NC95, one full
forward of toks + seq per context) at positions 0..3. Per row and path: KL(ref || path) on the raw rows, argmax
agreement, filtered-law TV (temperature 1, min_p 0.005) vs the reference law, max / rms logit difference.

    /data/venvs/nc95-cpu/bin/python -I models/demos/blackhole/nc95/tools/n23_ref_rows.py --rows rows.pt --out ref.json
"""

import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))

import torch  # noqa: E402

from models.demos.blackhole.nc95.reference.model import NC95, Precision  # noqa: E402
from models.demos.blackhole.nc95.tools.common import load_avg  # noqa: E402
from models.demos.blackhole.nc95.tools.n1_arms import ARMS  # noqa: E402


def law(lg, min_p=0.005):
    l = lg.double()
    l = torch.where(l < l.max() + math.log(min_p), torch.tensor(float("-inf"), dtype=l.dtype), l)
    return torch.softmax(l, -1)


def cmp(ref, x):
    lr, lx = ref.double().log_softmax(-1), x.double().log_softmax(-1)
    pr, px = law(ref), law(x)
    d = (ref.double() - x.double())
    return {"kl_ref_path": float((lr.exp() * (lr - lx)).sum()), "argmax_same": int(ref.argmax()) == int(x.argmax()),
            "tv_filtered": 0.5 * float((pr - px).abs().sum()), "kept_ref": int((pr > 0).sum()), "kept": int((px > 0).sum()),
            "max_abs": float(d.abs().max()), "rms": float(d.pow(2).mean().sqrt())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", help="rows.pt of n23_stat_gate --save-rows (omit with --cmp: only compute --refs)")
    ap.add_argument("--cmp", help="a --compare-only JSON (contexts + seq) to compute the references from")
    ap.add_argument("--refs", required=True, help="reference rows cache (torch file): loaded if present, else written")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", nargs="*", default=["oracle", "dev_bf4"])
    ap.add_argument("--threads", type=int, default=32)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = {"load_start": load_avg(), "arms": {}}
    t_all = time.time()
    if os.path.exists(a.refs):
        R = torch.load(a.refs)
    else:
        if a.cmp:
            cj = json.load(open(a.cmp))
            src = None
            ctx = {}
            for cname, r in cj["contexts"].items():
                if cname.startswith("auto:"):
                    if src is None:
                        corpus = {c["id"]: c for c in json.load(open("/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"))}
                        src = corpus["long"]["tokens"]
                    toks = src[: r["P"]]
                else:
                    kind, cid, *n = cname.split(":")
                    if kind == "bench":
                        toks = {p["id"]: p for p in json.load(open("/data/q38fn-ws/validation/nc95-n22/bench_prompts.json"))}[cid]["tokens"]
                    else:
                        toks = {c["id"]: c for c in json.load(open("/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"))}[cid]["tokens"]
                    toks = toks[: int(n[0])] if n else toks
                assert len(toks) == r["P"], (cname, len(toks), r["P"])
                ctx[cname] = {"toks": [int(t) for t in toks], "seq": r["seq"]}
        else:
            ctx = torch.load(a.rows)["ctx"]
        R = {"ctx": {k: {"toks": v["toks"], "seq": v["seq"]} for k, v in ctx.items()}, "arms": {}}
        for arm in a.arms:
            m = NC95(prec=ARMS[arm] if arm in ARMS else Precision())
            R["arms"][arm] = {}
            for cname, c in ctx.items():
                toks, seq = list(c["toks"]), list(c["seq"])
                t0 = time.time()
                lg = m.forward(toks + seq[:3], m.new_state())  # [T, V] logits
                P = len(toks)
                R["arms"][arm][cname] = [lg[P - 1 + j].clone() for j in range(4)]  # position j: after token P-1+j
                print("ref", arm, cname, P, time.time() - t0, load_avg(), flush=True)
            del m
        torch.save(R, a.refs)
    if not a.rows:
        return
    sv = torch.load(a.rows)
    by_key = {(tuple(r["toks"]), tuple(r["seq"])): r for r in sv["rows"]}
    for arm in R["arms"]:
        res = {}
        for cname, c in sv["ctx"].items():
            toks, seq = list(c["toks"]), list(c["seq"])
            t0 = time.time()
            P = len(toks)
            refs = R["arms"][arm][cname]
            keys = [(tuple(toks[:-1]), (toks[-1],))] + [(tuple(toks), tuple(seq[:j])) for j in (1, 2, 3)]
            rr = {"P": P, "t_cpu": time.time() - t0}
            for j in range(4):
                r = by_key[keys[j]]
                e = {"dec": cmp(refs[j], r["dec"]), "pre": cmp(refs[j], r["pre"]), "dec_vs_pre": cmp(r["pre"], r["dec"]),
                     "bucket": r["bucket"]}
                if "pure" in c:
                    e["pure"] = cmp(refs[j], c["pure"][j])
                rr[f"pos{j}"] = e
                print(arm, cname, f"pos{j}", json.dumps({k: (v if not isinstance(v, dict) else
                                                          {x: (round(y, 4) if isinstance(y, float) else y) for x, y in v.items()})
                                                         for k, v in e.items()}), flush=True)
            res[cname] = rr
        out["arms"][arm] = res
    out["wall_s"], out["load_end"] = time.time() - t_all, load_avg()
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
