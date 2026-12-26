# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""moe_route's time with the C++ kernels and with the Rust kernels (NC95_ROUTE_RUST), one card, random inputs, the plain
and the remap form.

Each arm is a trace of --calls calls; the traces of a form are all captured first and then replayed in turns, --reps
times. The C++ arm is there twice (cpp, cpp2), so their difference is the noise. rust2: two cores for each tile of
experts instead of one. us per call: median, and the 10th and 90th percentile over the replays. In a trace the calls
follow each other without the host. A call includes what the device needs to start a program on its cores.

    tt-hw -n rs-route-time python models/demos/blackhole/nc95/tools/route_rust_time.py --rows 1 3 6 9 12 --out t.json
"""

import argparse
import json
import os
import sys
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tools.route_rust_check import EA, Bench, L, differ
from models.demos.blackhole.nc95.tt import runtime as R

ARMS = {"cpp": ("cpp", 1), "rust": ("rust", 1), "cpp2": ("cpp", 1), "rust2": ("rust", 2)}


def measure(b, rust, T, form, arms, calls, reps):
    ttnn = b.ttnn
    i = b.inputs(torch.randn(T, EA, generator=b.g) * 2, torch.randn(EA, generator=b.g) * 0.05, torch.randn(T, L, generator=b.g).bfloat16())
    record = b.record(T) if form == "remap" else None

    def call(n):
        arm, rust.SPLIT = ARMS[n]
        try:
            return b.call(arm, i, 0, 0 if record is not None else None, record)[1:]
        finally:
            rust.SPLIT = 1

    out = {}
    for n in arms:
        o = call(n)
        out[n] = b.read(*o, record)[0]
    entries, tids = b.mesh.num_program_cache_entries(), {}
    for n in arms:
        tids[n] = ttnn.begin_trace_capture(b.mesh, cq_id=0)
        for _ in range(calls):
            for t in call(n):
                ttnn.deallocate(t)
        ttnn.end_trace_capture(b.mesh, tids[n], cq_id=0)
    us, load = {n: [] for n in arms}, load_avg()
    for rep in range(reps + 1):  # the first round does not count
        for n in arms:
            t0 = time.perf_counter()
            ttnn.execute_trace(b.mesh, tids[n], cq_id=0, blocking=True)
            if rep:
                us[n].append((time.perf_counter() - t0) * 1e6 / calls)
    for t in tids.values():
        ttnn.release_trace(b.mesh, t)
    at = lambda x, p: round(sorted(x)[min(len(x) - 1, int(p * len(x)))], 2)  # noqa: E731
    r = {"rows": T, "form": form, "load": load, "us": {n: {"median": at(x, 0.5), "p10": at(x, 0.1), "p90": at(x, 0.9)} for n, x in us.items()},
         "new_programs": b.mesh.num_program_cache_entries() - entries, "same_ids": not any(differ({"ids": out["cpp"]["ids"]}, {"ids": o["ids"]}) for o in out.values())}
    m = {n: x["median"] for n, x in r["us"].items()}
    return r | {"rust_minus_cpp": round(m["rust"] - (m["cpp"] + m["cpp2"]) / 2, 2), "noise": round(abs(m["cpp"] - m["cpp2"]), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3, 6, 9, 12])
    ap.add_argument("--forms", nargs="*", default=["plain", "remap"], choices=["plain", "remap"])
    ap.add_argument("--no-rust2", action="store_true")
    ap.add_argument("--calls", type=int, default=30, help="calls per trace; a step of the model has 16 plain and 14 remap calls")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--out")
    a = ap.parse_args()
    R.set_tp(1)
    from models.demos.blackhole.nc95.tt.fused.moe_route import rust

    rust.helper()
    mesh = R.open_mesh(1, trace_region_size=64 << 20)
    res = {"args": vars(a), "flags": os.environ.get("TT_METAL_RUST_FLAGS", ""), "runs": []}
    try:
        b = Bench(mesh, 1, 0)
        for form in a.forms:
            for T in a.rows:
                res["runs"].append(measure(b, rust, T, form, [n for n in ARMS if n != "rust2" or not a.no_rust2], a.calls, a.reps))
                print("TIME", json.dumps(res["runs"][-1]), flush=True)
        res["ran"] = rust.RAN
    finally:
        os.environ.pop("NC95_ROUTE_RUST", None)
        R.close_mesh(mesh)
    res["ok"] = all(r["new_programs"] == 0 and r["same_ids"] for r in res["runs"]) and not rust.RAN["cpp_because"]
    print("OK" if res["ok"] else "FAIL", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
