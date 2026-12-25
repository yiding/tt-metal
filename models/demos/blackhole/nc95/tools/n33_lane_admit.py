# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N33 option 2 gate: traced decode across embedding evictions. B=1 (each request alone through the lane-0 B=1
decoder, traced) and B=2 through tt/lanes.LaneDriver (traced, MTP on) with three requests, so the third is admitted
(prefilled, the table evicted and restored) while the other lane is mid-generation and its traces were captured
before the admit. Run once per arm (NC95_EMB_EVICT=0 / force, NC95_EMB_EVICT_BLOCK_MB to force a moved restore);
tokens and per-step emitted counts must match the =0 arm bitwise. Logs every evict record (addresses, moved,
recaptured).

    /data/tools/tt-hw -n nc95-n33 .../hwguard.sh 1800 env NC95_EMB_EVICT=force NC95_EMB_EVICT_BLOCK_MB=64 \
        python models/demos/blackhole/nc95/tools/n33_lane_admit.py --prompts .../bench_prompts.json --out a.json
"""

import argparse
import json
import time

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--ids", nargs=3, default=["long", "capital", "code"], help="first = the long-running lane")
    ap.add_argument("--max-new", type=int, nargs=3, default=[200, 24, 64])
    ap.add_argument("--max-ctx", type=int, default=8192)
    ap.add_argument("--trace-mb", type=int, default=R.TRACE_MB)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    P = {p["id"]: p for p in json.load(open(a.prompts))}
    reqs = [{"id": i, "tokens": P[i]["tokens"], "max_new": n} for i, n in zip(a.ids, a.max_new)]
    out = {"args": vars(a), "load_start": load_avg()}
    mesh = R.open_mesh(2, trace_region_size=a.trace_mb << 20)
    from models.demos.blackhole.nc95.tt.lanes import LaneDriver
    from models.demos.blackhole.nc95.tt.model import NC95Device

    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx, lanes=2)
        drv = LaneDriver(m, spec=True)
        b1 = {}
        for q in reqs:  # B=1: each request alone on lane 0's traced B=1 decoder
            seq = drv._admit(0, dict(q))
            while not drv._done(seq):
                p = seq["P"] + len(seq["gen"]) - 1
                e, seq["drafts"] = drv.one[0].step(seq["gen"][-1], seq["drafts"], p)
                seq["steps"].append({"emitted": len(e)})
                drv._emit(seq, e)
            b1[q["id"]] = {"gen": seq["gen"], "emitted": [s["emitted"] for s in seq["steps"]]}
            print("b1", q["id"], len(seq["gen"]), flush=True)
        n_log = len(m.evict_log)
        t0 = time.time()
        res = drv.run([dict(q) for q in reqs])
        out["b2_wall_s"] = time.time() - t0
        b2 = {s["id"]: {"gen": s["gen"], "emitted": [x["emitted"] for x in s["steps"]], "lane": s["lane"],
                        "modes": "".join(x["mode"] for x in s["steps"])} for s in res}
        # the admit of the third request must land while the first is mid-generation (paired steps on both sides)
        out["third_admitted_mid_generation"] = ("B" in b2[a.ids[0]]["modes"] and "B" in b2[a.ids[2]]["modes"])
        out.update({"b1": b1, "b2": b2, "evict_log": m.evict_log, "evict_log_b2": m.evict_log[n_log:],
                    "prefill_seg_info": getattr(m, "prefill_seg_info", None)})
        print("b2", {k: (len(v["gen"]), v["modes"][:40]) for k, v in b2.items()}, flush=True)
        print("third_admitted_mid_generation", out["third_admitted_mid_generation"], flush=True)
        m.release_traces()
    finally:
        out["load_end"] = load_avg()
        json.dump(out, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)


if __name__ == "__main__":
    main()
