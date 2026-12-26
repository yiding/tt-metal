# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The time of the norms with the C++ and with the Rust kernels (tt/fused/resid/rust.py), on one card.

Each arm is a trace of --calls calls of one form; the traces are all captured first and then replayed in turns, --reps
times: C++, Rust, Rust, C++, so both are there twice, and the difference of the two is the noise. us per call: median, 10th
and 90th percentile over the replays. A call includes what the device needs to start a program on its cores. The outputs
of all arms have the same bits in the step's rows, or the job fails; it also fails if Rust is more than --limit us longer
than C++ in a form.

    tt-hw -n rs-norm-time python models/demos/blackhole/nc95/tools/rs_run.py models/demos/blackhole/nc95/tools/norm_rust_time.py --out t.json
"""

import argparse
import json
import sys
import time

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tools.norm_rust_check import Bench, Step, cases, judge
from models.demos.blackhole.nc95.tt import runtime as R

ARMS = ("cpp", "rust", "rust2", "cpp2")


def measure(b, case, rows, calls, reps):
    ttnn, dev, first = b.ttnn, case.dev(case.data(rows)), {}
    for n in ARMS:
        first[n] = [b.read(t) for t in case.call(n.rstrip("2"), dev)]
    entries, tids = b.mesh.num_program_cache_entries(), {}
    for n in ARMS:
        tids[n] = ttnn.begin_trace_capture(b.mesh, cq_id=0)
        for _ in range(calls):
            for t in case.call(n.rstrip("2"), dev):
                ttnn.deallocate(t)
        ttnn.end_trace_capture(b.mesh, tids[n], cq_id=0)
    us, load = {n: [] for n in ARMS}, load_avg()
    for rep in range(reps + 1):  # the first round does not count
        for n in ARMS:
            t0 = time.perf_counter()
            ttnn.execute_trace(b.mesh, tids[n], cq_id=0, blocking=True)
            if rep:
                us[n].append((time.perf_counter() - t0) * 1e6 / calls)
    for t in tids.values():
        ttnn.release_trace(b.mesh, t)
    at = lambda x, p: round(sorted(x)[min(len(x) - 1, int(p * len(x)))], 2)  # noqa: E731
    r = {"case": case.label, "rows": rows, "load": load, "us": {n: {"median": at(x, 0.5), "p10": at(x, 0.1), "p90": at(x, 0.9)} for n, x in us.items()},
         "new_programs": b.mesh.num_program_cache_entries() - entries, "bad": judge(first["cpp"], first["rust"], rows)}
    m = {n: x["median"] for n, x in r["us"].items()}
    return r | {"rust_minus_cpp": round((m["rust"] + m["rust2"] - m["cpp"] - m["cpp2"]) / 2, 2),
                "noise": round(max(abs(m["cpp"] - m["cpp2"]), abs(m["rust"] - m["rust2"])), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", nargs="*", default=["ln"], choices=["ln", "step"])
    ap.add_argument("--widths", type=int, nargs="*", default=[3072, 128])
    ap.add_argument("--step-forms", nargs="*", default=["w1pr", "w2pr", "w1z", "w1 shard", "r1", "n1pr", "n1pr shard"], choices=list(Step.FORMS))
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3, 6, 9, 12])
    ap.add_argument("--calls", type=int, default=100)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--limit", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mesh = R.open_mesh(1, trace_region_size=64 << 20)
    res = {"args": vars(a), "runs": []}
    try:
        b = Bench(mesh, 1, 0)
        for case in cases(b, a):
            for rows in a.rows:
                res["runs"].append(measure(b, case, rows, a.calls, a.reps))
                print("TIME", json.dumps(res["runs"][-1]), flush=True)
        res["ran"] = b.rust.RAN
    finally:
        R.close_mesh(mesh)
    res["over"] = [[r["case"], r["rows"], r["rust_minus_cpp"]] for r in res["runs"] if r["rust_minus_cpp"] > a.limit]
    res["ok"] = not res["over"] and all(r["new_programs"] == 0 and not r["bad"] for r in res["runs"])
    json.dump(res, open(a.out, "w"), indent=1)
    print("OK" if res["ok"] else "FAIL", "over the limit:", res["over"], flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
