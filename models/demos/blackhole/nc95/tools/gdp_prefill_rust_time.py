# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The time of gdp_prefill's programs with the C++ and with the Rust kernels (tt/fused/gdp_prefill/rust.py), on one card.

Each arm is a trace of --calls calls for a span of one size; the traces are all captured first and then replayed in turns,
--reps times: C++, Rust, Rust, C++, so both are there twice, and the difference of the two is the noise. us per call:
median, 10th and 90th percentile over the replays. A call includes what the device needs to start a program on its cores.
The job fails if Rust is longer than C++ by more than the noise in a size, takes more than STOP for 2048 tokens, or
breaks a rule of gdp_prefill_rust_check.py.

    tt-hw -n rs-gdpp-time python models/demos/blackhole/nc95/tools/rs_run.py models/demos/blackhole/nc95/tools/gdp_prefill_rust_time.py --out t.json
"""

import argparse
import json
import os
import sys
import time

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tools.gdp_prefill_rust_check import KERNELS, Bench, judge
from models.demos.blackhole.nc95.tt import runtime as R

ARMS = ("cpp", "rust", "rust2", "cpp2")
STOP = {"pre": 470.0, "post": 140.0}  # us for 2048 tokens


def measure(b, k, calls, reps):
    t, case = b.ttnn, (k.n, 0, 0)
    first = {n: k.call(n, case) for n in ("cpp", "rust")}
    bad, seen = judge(first["cpp"], first["rust"], k.want(case), False)
    ins, outs = [b.dev(*x) for x in k.inputs(case, False)], [b.dev(*x) for x in k.olds(case, False)]
    entries, tids = b.mesh.num_program_cache_entries(), {}
    for n in ARMS:
        tids[n] = t.begin_trace_capture(b.mesh, cq_id=0)
        for _ in range(calls):
            k.launch(n.rstrip("2"), ins, outs, case)
        t.end_trace_capture(b.mesh, tids[n], cq_id=0)
    us, load = {n: [] for n in ARMS}, load_avg()
    for rep in range(reps + 1):  # the first round does not count
        for n in ARMS:
            t0 = time.perf_counter()
            t.execute_trace(b.mesh, tids[n], cq_id=0, blocking=True)
            if rep:
                us[n].append((time.perf_counter() - t0) * 1e6 / calls)
    for x in tids.values():
        t.release_trace(b.mesh, x)
    for x in (*ins, *outs):
        t.deallocate(x)
    at = lambda x, p: round(sorted(x)[min(len(x) - 1, int(p * len(x)))], 2)  # noqa: E731
    r = {"case": k.label, "kernel": k.name, "tokens": k.n, "load": load, "us": {n: {"median": at(x, 0.5), "p10": at(x, 0.1), "p90": at(x, 0.9)} for n, x in us.items()},
         "new_programs": b.mesh.num_program_cache_entries() - entries, "bad": bad, "seen": seen}
    m = {n: x["median"] for n, x in r["us"].items()}
    return r | {"cpp": round((m["cpp"] + m["cpp2"]) / 2, 2), "rust": round((m["rust"] + m["rust2"]) / 2, 2),
                "noise": round(max(abs(m["cpp"] - m["cpp2"]), abs(m["rust"] - m["rust2"])), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="*", default=[2048, 1024, 256, 32], help="tokens of a span")
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--calls", type=int, default=100)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--kernels", nargs="*", default=list(STOP), choices=list(STOP))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.environ.setdefault("NC95_GDP_PREFILL_RUST", "0")
    mesh = R.open_mesh(1, trace_region_size=64 << 20)
    res = {"args": vars(a), "runs": []}
    try:
        b = Bench(mesh, 1, 0)
        for name in a.kernels:
            for n in a.sizes:
                res["runs"].append(measure(b, KERNELS[name](b, n, a.heads), a.calls, a.reps))
                print("TIME", json.dumps(res["runs"][-1]), flush=True)
        res["ran"] = b.rust.RAN
    finally:
        R.close_mesh(mesh)
    res["over"] = [[r["case"], r["cpp"], r["rust"]] for r in res["runs"] if r["rust"] > r["cpp"] + r["noise"] or r["tokens"] == 2048 and r["rust"] > STOP[r["kernel"]]]
    res["ok"] = not res["over"] and all(r["new_programs"] == 0 and not r["bad"] for r in res["runs"])
    json.dump(res, open(a.out, "w"), indent=1)
    print("OK" if res["ok"] else "FAIL", "over the limit:", res["over"], flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
