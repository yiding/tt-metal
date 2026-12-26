# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""gdp_step's time with the C++ kernels and with the Rust kernel (NC95_GDP_STEP_RUST), one card, random inputs, the
served form: a verify of --rows rows with the last verify's commit folded in and the L1 sharded output.

Each arm is a trace of --calls calls. The traces are all captured first and then replayed in turns, --reps times; the
C++ arm is there twice (cpp, cpp2), so their difference is the noise. us per call: median, and the 10th and 90th
percentile over the replays. From a trace the calls follow each other without the host.

    tt-hw -n rs-gdp-time python models/demos/blackhole/nc95/tools/gdp_rust_time.py --lanes 1 2 3 4 --out t.json
"""

import argparse
import json
import os
import sys
import time

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tools.gdp_rust_check import Bench
from models.demos.blackhole.nc95.tt import runtime as R

ARMS = {"cpp": "cpp", "rust": "rust", "cpp2": "cpp"}


def measure(b, rows, B, calls, reps):
    import ttnn

    S, W = b.starts(B)
    P, db = b.inputs(B * rows)
    P, db, acc = b.rows_dev(P, False), b.rows_dev(db, False), b.accepted([l % rows for l in range(B)], rows)
    states = {n: b.states(S, W, rows, True, False) for n in ARMS}

    def call(n):
        for t in b.run(ARMS[n], states[n], P, db, rows, fold=(acc, list(range(B))), shard=True):
            ttnn.deallocate(t)

    for n in ARMS:
        call(n)
    ttnn.synchronize_device(b.mesh)
    entries, tids = b.mesh.num_program_cache_entries(), {}
    for n in ARMS:
        tids[n] = ttnn.begin_trace_capture(b.mesh, cq_id=0)
        for _ in range(calls):
            call(n)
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
    r = {"rows": rows, "lanes": B, "load": load, "us": {n: {"median": at(x, 0.5), "p10": at(x, 0.1), "p90": at(x, 0.9)} for n, x in us.items()},
         "new_programs": b.mesh.num_program_cache_entries() - entries}
    m = {n: x["median"] for n, x in r["us"].items()}
    r |= {"rust_minus_cpp": round(m["rust"] - (m["cpp"] + m["cpp2"]) / 2, 2), "noise": round(abs(m["cpp"] - m["cpp2"]), 2)}
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[3])
    ap.add_argument("--lanes", type=int, nargs="*", default=[1, 2, 3, 4])
    ap.add_argument("--calls", type=int, default=32, help="calls per trace; a step of the model has 32")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--out")
    a = ap.parse_args()
    a.seed, a.beta_shift, a.cos, a.dirty_kb = 0, 0.0, 0.0, 1024
    R.set_tp(1)
    from models.demos.blackhole.nc95.tt.fused.gdp_step import rust

    rust.helper()
    mesh = R.open_mesh(1, trace_region_size=64 << 20)
    res = {"args": vars(a), "flags": os.environ.get("TT_METAL_RUST_FLAGS", ""), "runs": []}
    try:
        b = Bench(mesh, a)
        res["kernels"] = b.kernels()
        for rows in a.rows:
            for B in a.lanes:
                res["runs"].append(measure(b, rows, B, a.calls, a.reps))
                print("TIME", json.dumps(res["runs"][-1]), flush=True)
        res["ran"] = rust.RAN
    finally:
        R.close_mesh(mesh)
    res["ok"] = all(r["new_programs"] == 0 for r in res["runs"]) and not rust.RAN["cpp_because"]
    print("OK" if res["ok"] else "FAIL", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
