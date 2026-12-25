# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N13 B=2 benchmark: the N4 bench prompt set (tools/n4_bench_prompts.py) run as pairs through tt/lanes.LaneDriver
(traced), MTP off and on. The prompts are queued in --order; a lane takes the next prompt as soon as it is free
(prefill serialized, the other lane's decode pauses; a lone decoding lane runs the B=1 decoder).

Reported per mode:
- paired steady state: steps with both lanes decoding and no eager unit: aggregate tok/s (both lanes' emitted tokens
  / wall) and per-sequence tok/s (its tokens / wall of the same steps);
- whole run: every decode token / decode wall (eager and single-lane steps included, prefill excluded);
- per sequence: prefill_s, decode tok/s over its own steps (steady), mean accepted (on), tokens.

    /data/tools/tt-hw -n nc95-n13-bench .../paged/hwguard.sh 5400 python models/demos/blackhole/nc95/tools/n13_bench.py \
        --prompts .../bench_prompts.json --out b2.json
"""

import argparse
import json
import time

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R

DEFAULT_ORDER = ["capital", "math", "code", "long", "ctx1k", "ctx8k", "ctx32k"]


def summarize(results, log):
    seqs = {}
    for s in results:
        st = s["steps"]
        ss = [x for x in st if not x["eager"]]
        toks = sum(x["emitted"] for x in ss)
        ms = sum(x["ms"] for x in ss)
        pr = [x for x in ss if x["mode"] == "B"]
        seqs[s["id"]] = {
            "lane": s["lane"], "prompt_len": s["P"], "tokens": len(s["gen"]), "prefill_s": s["prefill_s"],
            "steps": len(st), "eager_steps": len(st) - len(ss), "paired_steps": len(pr),
            "decode_tok_s": toks / (ms / 1e3) if ms else None,
            "paired_tok_s": sum(x["emitted"] for x in pr) / (sum(x["ms"] for x in pr) / 1e3) if pr else None,
            "mean_accepted": sum(x["emitted"] - 1 for x in st) / max(1, len(st)),
            "gen": s["gen"],
            "emitted": [x["emitted"] for x in st],  # per step (N22: acceptance identity)
            "step_ms": [round(x["ms"], 3) for x in st],  # per step wall (N22: paired step comparisons)
            "step_mode": ["e" + x["mode"] if x["eager"] else x["mode"] for x in st],
        }
    pb = [r for r in log if r["mode"] == "B" and not r["eager"]]
    p1 = [r for r in log if r["mode"] == "1" and not r["eager"]]
    agg = {
        "paired_steps": len(pb),
        "paired_agg_tok_s": sum(sum(r["emitted"]) for r in pb) / (sum(r["ms"] for r in pb) / 1e3) if pb else None,
        "paired_step_ms_mean": sum(r["ms"] for r in pb) / len(pb) if pb else None,
        "paired_per_seq_tok_s": (sum(sum(r["emitted"]) for r in pb) / 2) / (sum(r["ms"] for r in pb) / 1e3) if pb else None,
        "single_steps": len(p1),
        "single_tok_s": sum(sum(r["emitted"]) for r in p1) / (sum(r["ms"] for r in p1) / 1e3) if p1 else None,
        "run_tokens": sum(sum(r["emitted"]) for r in log),
        "run_decode_s": sum(r["ms"] for r in log) / 1e3,
        "eager_steps": sum(r["eager"] for r in log),
    }
    agg["run_tok_s"] = agg["run_tokens"] / agg["run_decode_s"] if agg["run_decode_s"] else None
    return agg, seqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--order", nargs="*", default=DEFAULT_ORDER)
    ap.add_argument("--modes", nargs="*", default=["off", "on"])
    ap.add_argument("--max-new", type=int, default=0, help="0 = the prompt's max_new")
    ap.add_argument("--max-ctx", type=int, default=0, help="0 = longest prompt + max_new, rounded up to 1024")
    ap.add_argument("--trace-mb", type=int, default=R.TRACE_MB)
    ap.add_argument("--depths", type=int, nargs="*", default=[],
                    help="MTP on at these draft depths (modes on_d<k>), in addition to --modes; default depth = SPEC_DEPTH")
    ap.add_argument("--b1-gen", help="B=1 bench JSON (n4_bench) of the same commit: token identity per prompt/mode")
    a = ap.parse_args()
    P = {p["id"]: p for p in json.load(open(a.prompts))}
    modes = list(a.modes) + [f"on_d{k}" for k in a.depths]
    reqs = [{"id": i, "tokens": P[i]["tokens"], "max_new": a.max_new or P[i]["max_new"]} for i in a.order]
    need = max(len(r["tokens"]) + r["max_new"] + 8 for r in reqs)
    max_ctx = a.max_ctx or (need + 1023) // 1024 * 1024
    out = {"args": vars(a), "max_ctx": max_ctx, "load_start": load_avg(), "modes": {}}
    t_all = time.time()
    mesh = R.open_mesh(2, trace_region_size=a.trace_mb << 20)
    from models.demos.blackhole.nc95.tt.lanes import LaneDriver
    from models.demos.blackhole.nc95.tt.model import NC95Device

    try:
        m = NC95Device(mesh, max_ctx=max_ctx, lanes=2, load_mtp=any(x.startswith("on") for x in modes))
        out["model_load_s"] = m.load_s
        states = [m.new_state(mtp=any(x.startswith("on") for x in modes)) for _ in range(2)]
        drv = {mode: LaneDriver(m, spec=mode.startswith("on"), states=states,
                                depth=int(mode[4:]) if mode.startswith("on_d") else None) for mode in modes}
        out["dram_after_alloc"] = R.dram_view(mesh)
        print("loaded", m.load_s, out["dram_after_alloc"], flush=True)
        for mode in modes:
            d = drv[mode]
            d.log = []
            lb = load_avg()
            t0 = time.time()
            res = d.run(reqs)
            wall = time.time() - t0
            agg, seqs = summarize(res, d.log)
            agg.update({"wall_s": wall, "load_start": lb, "load_end": load_avg()})
            out["modes"][mode] = {"agg": agg, "seqs": seqs, "trace_mb": d.multi.trace_mb,
                                  "trace_mb_peak": max([v for x in [d.multi] + list(d.one) for v in x.trace_mb.values()],
                                                       default=None),
                                  "trace_region_mb": a.trace_mb}
            print(mode, json.dumps(agg), flush=True)
            for k, v in seqs.items():
                print(" ", mode, k, json.dumps({x: y for x, y in v.items() if x != "gen"}), flush=True)
            m.release_traces()
        if a.b1_gen:
            b1 = json.load(open(a.b1_gen))
            ident = {}
            for it in b1["items"]:
                g2 = out["modes"].get(it["mode"], {}).get("seqs", {}).get(it["id"], {}).get("gen")
                if g2 is not None:
                    n = min(len(g2), len(it["gen"]))
                    ident[f"{it['id']}/{it['mode']}"] = next((j for j in range(n) if g2[j] != it["gen"][j]), None)
            out["first_div_vs_b1"] = ident
            print("first_div_vs_b1", ident, flush=True)
        out["dram_end"] = R.dram_view(mesh)
    finally:
        R.close_mesh(mesh)
    out["wall_s"] = time.time() - t_all
    out["load_end"] = load_avg()
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
