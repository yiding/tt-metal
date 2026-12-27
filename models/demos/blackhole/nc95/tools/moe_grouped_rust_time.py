# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The time of moe_grouped's programs, each alone, on one card.

The programs of a call are recorded with their tensors, then each gets a trace of --calls launches for each arm, and the traces
are replayed in turns, --reps times. us per launch: median, 10th and 90th percentile. A launch includes what the device needs
to start a program on its cores.

  dispatch  count, expert and map: C++, Rust, Rust, C++, so the difference of equal arms is the noise
  gemm      the C++ product: as served, without reads of weights, without arithmetic, as served again (moe_grouped.PROBE)
  combine   as dispatch

The routes are those of the model: --dump has the ids of a prompt for each layer, and card 0 has the experts 0 to 255. The
weights are random, which takes the same time. Without --dump the routes are random too, for the simulator.
The job fails if Rust is longer than C++ by more than the noise in a size: count, expert and map together, as they run one after the
other and only their sum reaches a prompt, combine alone. It also fails if map takes more than --stop us at 8192 rows, or if a page
differs. A single program of the three that is longer is only named ("longer alone").

    tt-hw -n rs-moeg-time python models/demos/blackhole/nc95/tools/rs_run.py models/demos/blackhole/nc95/tools/moe_grouped_rust_time.py \\
        --dump docqa_8k.pt --out t.json
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tools.moe_grouped_rust_check import Bench, judge, model, routes
from models.demos.blackhole.nc95.tt import runtime as R

PROGRAMS = ("count", "expert", "map")


class Recorder:
    """The programs that a call launches, with their tensors, which stay allocated until `free`"""

    def __init__(self, b):
        from models.demos.blackhole.nc95.tt import fused as F

        self.b, self.F, self.kept = b, F, []

    def record(self, call):
        t, run, deallocate, got = self.b.ttnn, self.F.run, self.b.ttnn.deallocate, []
        self.F.run = lambda io, d: (got.append((list(io), d)), run(io, d))[1]
        t.deallocate = lambda x, *a: self.kept.append(x)
        try:
            out = call()
        finally:
            self.F.run, t.deallocate = run, deallocate
        return got, out

    def free(self):
        for x in self.kept:
            self.b.ttnn.deallocate(x)
        self.kept = []


def measure(b, arms, calls, reps):
    """arms: {name: (tensors, program)}. {name: us of each replay}"""
    t, tids, us, n = b.ttnn, {}, {a: [] for a in arms}, b.mesh.num_program_cache_entries()
    for a, (io, d) in arms.items():
        tids[a] = t.begin_trace_capture(b.mesh, cq_id=0)
        for _ in range(calls):
            t.generic_op(io, d)
        t.end_trace_capture(b.mesh, tids[a], cq_id=0)
    for rep in range(reps + 1):  # the first round does not count
        for a, tid in tids.items():
            t0 = time.perf_counter()
            t.execute_trace(b.mesh, tid, cq_id=0, blocking=True)
            if rep:
                us[a].append((time.perf_counter() - t0) * 1e6 / calls)
    for tid in tids.values():
        t.release_trace(b.mesh, tid)
    at = lambda x, p: round(sorted(x)[min(len(x) - 1, int(p * len(x)))], 2)  # noqa: E731
    return {"us": {a: {"median": at(x, 0.5), "p10": at(x, 0.1), "p90": at(x, 0.9)} for a, x in us.items()}, "load": load_avg(),
            "new_programs": b.mesh.num_program_cache_entries() - n}


def compared(r):
    """C++ against Rust, and what the two arms of the same differ by"""
    m = {a: x["median"] for a, x in r["us"].items()}
    return r | {"cpp": round((m["cpp"] + m["cpp2"]) / 2, 2), "rust": round((m["rust"] + m["rust2"]) / 2, 2),
                "noise": round(max(abs(m["cpp"] - m["cpp2"]), abs(m["rust"] - m["rust2"])), 2)}


def longer(r):
    return r["rust"] > r["cpp"] + r["noise"]


def over(runs, stop):
    """rule T1: what is longer than it may be, [program, rows, layer, C++, Rust]"""
    timed, bad = [r for r in runs if "rust" in r], []
    for rows, layer in dict.fromkeys((r["rows"], r["layer"]) for r in timed):
        of = {r["program"]: r for r in timed if (r["rows"], r["layer"]) == (rows, layer)}
        parts = [of[p] for p in PROGRAMS if p in of]
        if parts:
            # The sum of each arm, so that its noise is the sum's own
            sums = {a: {"median": sum(r["us"][a]["median"] for r in parts)} for a in ("cpp", "rust", "rust2", "cpp2")}
            of["dispatch"] = {"program": "dispatch"} | compared({"us": sums})
        bad += [[p, rows, layer, of[p]["cpp"], of[p]["rust"]] for p in ("dispatch", "combine") if p in of and longer(of[p])]
        if rows == 8192 and "map" in of and of["map"]["rust"] > stop:
            bad.append(["map", rows, layer, of["map"]["cpp"], of["map"]["rust"]])
    return bad


def weights(b):
    """w1 and w2 of all experts, in the order of the banks as served: a few random experts, repeated"""
    from models.demos.blackhole.nc95.tt.fused import experts_idx as XI, xlayout as XL

    t, MG, g, out = b.ttnn, b.MG, torch.Generator().manual_seed(1), []
    for shape, q in (((MG.LATENT, MG.HIDDEN), 1), ((MG.HIDDEN, MG.LATENT), XI.Q)):
        few = t.from_torch(torch.randn(1, 8, *shape, generator=g) * 0.02, dtype=t.bfloat4_b, layout=t.TILE_LAYOUT, device=b.mesh)
        all_ = few if b.E == 8 else t.concat([few] * (b.E // 8), dim=1)
        out.append(XL.Banked(*XL.relayout(all_, 1, q, 0)))
        t.deallocate(all_)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="", help="prompt_ids [tokens, layers, 10] of a prompt")
    ap.add_argument("--layers", type=int, nargs="*", default=[2, 12, 22])
    ap.add_argument("--sizes", type=int, nargs="*", default=[8192, 2048, 1024, 256, 32], help="rows, for dispatch and combine")
    ap.add_argument("--probe", type=int, nargs="*", default=[], help="rows, for the arms of gemm")
    ap.add_argument("--programs", nargs="*", default=["dispatch", "combine"], choices=["dispatch", "combine"])
    ap.add_argument("--experts", type=int, default=256)
    ap.add_argument("--calls", type=int, default=100)
    ap.add_argument("--gemm-calls", type=int, default=10)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--stop", type=float, default=450.0, help="us of map with 8192 rows")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mesh = R.open_mesh(1, trace_region_size=96 << 20)
    res = {"args": vars(a), "runs": [], "ok": False}
    try:
        b = Bench(mesh, 0, a.experts)
        t, MG, rec = b.ttnn, b.MG, Recorder(b)
        ids_of = torch.load(a.dump, map_location="cpu", weights_only=False)["prompt_ids"].long().numpy() & 511 if a.dump else None
        if a.dump:
            b.own(np.arange(a.experts))
        w = weights(b) if a.probe else None

        def note(r):
            res["runs"].append(r)
            print("TIME", json.dumps(r), flush=True)

        for rows in dict.fromkeys(a.sizes + a.probe):
            for layer in a.layers if a.dump else [0]:
                real = min(rows, len(ids_of)) if a.dump else rows
                ids = np.zeros((rows, 10), np.int64)
                ids[:real] = ids_of[:real, layer] if a.dump else routes("mixed", rows, b.owned, b.rng)
                geo, x = b.geometry(rows, real), b.ids(ids, real, False)
                got = {arm: rec.record(lambda: b.dispatch(arm, x, geo)) for arm in ("cpp", "rust")}
                want = model(ids, b.owned, geo, b.limit, MG.SCHED_WORDS)
                bad = {arm: judge([b.read(y) for y in out], want, False) for arm, (_, out) in got.items()}
                head = {"rows": rows, "tokens": real, "layer": layer, "bytes of an id": b.bytes, "bad": {k: v for k, v in bad.items() if v}}
                if "dispatch" in a.programs and rows in a.sizes:
                    for i, name in enumerate(PROGRAMS):
                        arms = {n: got[n.rstrip("2")][0][i] for n in ("cpp", "rust", "rust2", "cpp2")}
                        note(head | {"program": name} | compared(measure(b, arms, a.calls, a.reps)))
                d = MG.Dispatch(geo, *got["cpp"][1])
                sorted_ = MG.F.allocate((1, 1, geo.cap_rows, MG.LATENT), t.float32, t.ROW_MAJOR_LAYOUT, mesh)
                if "combine" in a.programs and rows in a.sizes:
                    out = MG.F.allocate((1, 1, geo.rows, MG.LATENT), t.float32, t.ROW_MAJOR_LAYOUT, mesh)
                    one = {}
                    for arm, switch in (("cpp", "0"), ("rust", "combine")):
                        os.environ[b.rust.SWITCH] = switch
                        (one[arm],), _ = rec.record(lambda: MG.combine(sorted_, d, out, pass_index=0))
                    note(head | {"program": "combine"} | compared(measure(b, {n: one[n.rstrip("2")] for n in ("cpp", "rust", "rust2", "cpp2")}, a.calls, a.reps)))
                    t.deallocate(out)
                if rows in a.probe:
                    lat = t.from_torch(torch.randn(1, 1, rows, MG.LATENT).bfloat16(), dtype=t.bfloat16, layout=t.ROW_MAJOR_LAYOUT, device=mesh)
                    rl = t.from_torch(torch.rand(1, 1, rows, b.E), dtype=t.float32, layout=t.TILE_LAYOUT, device=mesh)
                    arms = {}
                    for name, probe in (("served", 0), ("no reads", 1), ("no arithmetic", 2), ("served2", 0)):
                        MG.PROBE = probe
                        try:
                            (arms[name],), _ = rec.record(lambda: MG.gemm(lat, d, rl, *w, sorted_, pass_index=0, clamp=16.0))
                        finally:
                            MG.PROBE = 0
                    jobs = b.read(d.schedule)[: geo.columns]
                    work = {"jobs": int(jobs[:, 0].sum()), "tile rows": int(jobs[:, 1].sum()), "most jobs of a core": int(jobs[:, 0].max()), "most tile rows": int(jobs[:, 1].max())}
                    note(head | {"program": "gemm"} | work | measure(b, arms, a.gemm_calls, a.reps))
                    t.deallocate(lat)
                    t.deallocate(rl)
                rec.free()
                for y in (sorted_, x, *got["cpp"][1], *got["rust"][1]):
                    t.deallocate(y)
        res["ran"] = b.rust.RAN
    finally:
        R.close_mesh(mesh)
        json.dump(res, open(a.out, "w"), indent=1)
    res["over"] = over(res["runs"], a.stop)
    res["longer alone"] = [[r["program"], r["rows"], r["layer"], r["cpp"], r["rust"]] for r in res["runs"] if r["program"] in PROGRAMS and longer(r)]
    res["ok"] = bool(res["runs"]) and not res["over"] and all(r["new_programs"] == 0 and not r["bad"] for r in res["runs"])
    json.dump(res, open(a.out, "w"), indent=1)
    print("OK" if res["ok"] else "FAIL", "over the limit:", res["over"], "longer alone:", res["longer alone"], flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
