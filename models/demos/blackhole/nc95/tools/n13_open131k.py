# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N13 memory gate: the full model with two lanes of 131072-token caches (trunk + MTP each) and the trace region,
then lane 0 prefilled to --len0 tokens (the ctx32k prompt's tokens repeated: a long-context load, not a meaningful
prompt), lane 1 to the ctx32k prompt, and B=2 speculative then plain steps (traced, tt/lanes.LaneDriver). Reports the
per-card DRAM view after allocation, after the prefills and at the end, and the trace region in use.

    /data/tools/tt-hw -n nc95-n13-131k .../paged/hwguard.sh 2400 python models/demos/blackhole/nc95/tools/n13_open131k.py \
        --prompts .../bench_prompts.json --out open131k.json
"""

import argparse
import json
import time

from models.demos.blackhole.nc95.tools.common import load_avg, serve_open
from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--len0", type=int, default=120000)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--ignore-eos", action="store_true", help="soak (N49): every request runs to max_new")
    ap.add_argument("--trace-mb", type=int, default=R.TRACE_MB)
    a = ap.parse_args()
    t_all = time.time()
    P = {p["id"]: p for p in json.load(open(a.prompts))}
    c = P["ctx32k"]["tokens"]
    long0 = (c[:1] + (c[1:] * (a.len0 // len(c) + 2)))[: a.len0]
    out = {"args": vars(a), "load_start": load_avg()}
    mesh = R.open_mesh(2, trace_region_size=a.trace_mb << 20)
    from models.demos.blackhole.nc95.tt import lanes as L
    from models.demos.blackhole.nc95.tt.lanes import LaneDriver

    if a.ignore_eos:
        L.EOS = -1  # no token ends a request
    from models.demos.blackhole.nc95.tt.model import NC95Device

    try:
        try:  # the per-lane cap: refused before any weight load
            NC95Device(mesh, max_ctx=a.ctx + 1024, lanes=2)
            out["cap_check"] = "NOT REFUSED"
        except ValueError as e:
            out["cap_check"] = f"refused: {e}"
        print("cap_check", out["cap_check"], flush=True)
        t_open = time.time()
        m = NC95Device(mesh, max_ctx=a.ctx, lanes=2)
        out["model_load_s"] = m.load_s
        states = [m.new_state() for _ in range(2)]
        on = LaneDriver(m, spec=True, states=states)
        off = LaneDriver(m, spec=False, states=states)
        out["dram_after_alloc"] = R.dram_view(mesh)
        print("alloc", out["dram_after_alloc"], flush=True)
        serve_open(m, states, [on, off], out=out)  # N32 (fixed forms): warm everything, forbid misses
        out["open_s"] = time.time() - t_open
        out["dram_served"] = R.dram_view(mesh)
        for mode, d in (("on", on), ("off", off)):
            d.log = []
            t0 = time.time()
            res = d.run([{"id": "long0", "tokens": long0, "max_new": 1 + (4 if mode == "on" else 1) * a.steps},
                         {"id": "ctx32k", "tokens": c, "max_new": 1 + (4 if mode == "on" else 1) * a.steps}])
            r = {"wall_s": time.time() - t0, "prefill_s": {s["id"]: s["prefill_s"] for s in res},
                 "tokens": {s["id"]: len(s["gen"]) for s in res},
                 "paired_steps": sum(x["mode"] == "B" for x in d.log),
                 "paired_ms_steady": [round(x["ms"], 1) for x in d.log if x["mode"] == "B" and not x["eager"]][:8],
                 "trace_mb": d.multi.trace_mb, "dram": R.dram_view(mesh), "gen": {s["id"]: s["gen"] for s in res}}
            r["prefill_seg_info"] = getattr(m, "prefill_seg_info", {"seg": m.prefill_seg()})
            out[mode] = r
            print(mode, json.dumps({k: v for k, v in r.items() if k != "gen"}), flush=True)
            m.release_traces()
        out["dram_end"] = R.dram_view(mesh)
        # N24: greedy spec on vs off per lane (same tokens unless a pass crosses a key bucket)
        out["on_vs_off_first_div"] = {}
        for sid in out["on"]["gen"]:
            g1, g0 = out["on"]["gen"][sid], out["off"]["gen"][sid]
            out["on_vs_off_first_div"][sid] = next((i for i, (x, y) in enumerate(zip(g1, g0)) if x != y), None)
        print("on_vs_off_first_div", out["on_vs_off_first_div"], flush=True)
    finally:
        R.close_mesh(mesh)
    out["wall_s"] = time.time() - t_all
    out["load_end"] = load_avg()
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
