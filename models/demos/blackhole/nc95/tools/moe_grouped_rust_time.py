# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The time of moe_grouped's programs, each alone, on one card.

The programs of a call are recorded with their tensors, then each gets two traces of --calls launches, and the traces
are replayed in turns, --reps times. us per launch: median, 10th and 90th percentile. The two traces of a program are the same, so
their difference is the noise. A launch includes what the device needs to start a program on its cores.

  dispatch  count, expert and map
  gemm      the product, with how the jobs are dealt
  combine

The routes are those of the model: --dump has the ids of a prompt for each layer, and card 0 has the experts 0 to 255. The
weights are random, which takes the same time. Without --dump the routes are random too, for the simulator.
The job fails if map takes more than --stop us at 8192 rows, if a page of the dispatch isn't the model's or if a replay makes a program.
Two versions of a kernel are compared by running this from two folders, in turns.

    tt-hw -n rs-moeg-time python models/demos/blackhole/nc95/tools/rs_run.py models/demos/blackhole/nc95/tools/moe_grouped_rust_time.py \\
        --dump docqa_8k.pt --out t.json
"""

import argparse
import json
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


def twice(b, program, calls, reps):
    """{us, noise} of a program: (tensors, descriptor)"""
    r = measure(b, {"one": program, "two": program}, calls, reps)
    one, two = (r["us"][a]["median"] for a in ("one", "two"))
    return r | {"us of a launch": round((one + two) / 2, 2), "noise": round(abs(one - two), 2)}


def over(runs, stop):
    """[rows, layer, us] of the calls of map with 8192 rows that take more than `stop` us"""
    return [[r["rows"], r["layer"], r["us of a launch"]] for r in runs if r["program"] == "map" and r["rows"] == 8192 and r["us of a launch"] > stop]


def weights(b, half=False, zeros=False):
    """w1 and w2 of all experts, in the order of the banks as served: a few random experts, repeated. half: the first half of their hidden columns;
    zeros: all columns, and those of the second half are 0"""
    from models.demos.blackhole.nc95.tt.fused import experts_idx as XI, xlayout as XL

    t, MG, g, out = b.ttnn, b.MG, torch.Generator().manual_seed(1), []
    for dim, shape, q in ((3, (MG.LATENT, MG.HIDDEN), 1), (2, (MG.HIDDEN, MG.LATENT), XI.Q)):
        x = torch.randn(1, 8, *shape, generator=g) * 0.02
        if half or zeros:
            x = x.narrow(dim, 0, MG.HIDDEN // 2).contiguous()
        if zeros:
            x = torch.cat([x, x * 0], dim)
        few = t.from_torch(x, dtype=t.bfloat4_b, layout=t.TILE_LAYOUT, device=b.mesh)
        all_ = few if b.E == 8 else t.concat([few] * (b.E // 8), dim=1)
        out.append(XL.Banked(*XL.relayout(all_, 1, max(q // 2, 1) if half else q, 0)))
        t.deallocate(all_)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="", help="prompt_ids [tokens, layers, 10] of a prompt")
    ap.add_argument("--layers", type=int, nargs="*", default=[2, 12, 22])
    ap.add_argument("--sizes", type=int, nargs="*", default=[8192, 2048, 1024, 256, 32], help="rows")
    ap.add_argument("--programs", nargs="*", default=["dispatch", "gemm", "combine"], choices=["dispatch", "gemm", "combine"])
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
        w = weights(b) if "gemm" in a.programs else None

        def note(r):
            res["runs"].append(r)
            print("TIME", json.dumps(r), flush=True)

        for rows in dict.fromkeys(a.sizes):
            for layer in a.layers if a.dump else [0]:
                real = min(rows, len(ids_of)) if a.dump else rows
                ids = np.zeros((rows, 10), np.int64)
                ids[:real] = ids_of[:real, layer] if a.dump else routes("mixed", rows, b.owned, b.rng)
                geo, x = b.geometry(rows, real), b.ids(ids, real, False)
                launched, pages = rec.record(lambda: b.dispatch(x, geo))
                bad = judge([b.read(y) for y in pages], model(ids, b.owned, geo, b.limit, b.rust.JOBS_PAGE), False)
                head = {"rows": rows, "tokens": real, "layer": layer, "bad": bad}
                if "dispatch" in a.programs:
                    for name, program in zip(PROGRAMS, launched, strict=True):
                        note(head | {"program": name} | twice(b, program, a.calls, a.reps))
                d = MG.Dispatch(geo, *pages)
                sorted_ = MG.F.allocate((1, 1, geo.cap_rows, MG.LATENT), t.float32, t.ROW_MAJOR_LAYOUT, mesh)
                if "gemm" in a.programs:
                    lat = t.from_torch(torch.randn(1, 1, rows, MG.LATENT).bfloat16(), dtype=t.bfloat16, layout=t.ROW_MAJOR_LAYOUT, device=mesh)
                    rl = t.from_torch(torch.rand(1, 1, rows, b.E), dtype=t.float32, layout=t.TILE_LAYOUT, device=mesh)
                    (one,), _ = rec.record(lambda: MG.gemm(lat, d, rl, *w, sorted_, pass_index=0, clamp=16.0))
                    jobs = b.read(d.schedule)[: geo.columns]
                    work = {"jobs": int(jobs[:, 0].sum()), "tile rows": int(jobs[:, 1].sum()), "most jobs of a core": int(jobs[:, 0].max()), "most tile rows": int(jobs[:, 1].max())}
                    note(head | {"program": "gemm"} | work | twice(b, one, a.gemm_calls, a.reps))
                    b.free([lat, rl])
                if "combine" in a.programs:
                    out = MG.F.allocate((1, 1, geo.rows, MG.LATENT), t.float32, t.ROW_MAJOR_LAYOUT, mesh)
                    (one,), _ = rec.record(lambda: MG.combine(sorted_, d, out, pass_index=0))
                    note(head | {"program": "combine"} | twice(b, one, a.calls, a.reps))
                    t.deallocate(out)
                rec.free()
                b.free([sorted_, x, *pages])
    finally:
        R.close_mesh(mesh)
        json.dump(res, open(a.out, "w"), indent=1)
    res["over"] = over(res["runs"], a.stop)
    res["ok"] = bool(res["runs"]) and not res["over"] and all(r["new_programs"] == 0 and not r["bad"] for r in res["runs"])
    json.dump(res, open(a.out, "w"), indent=1)
    print("OK" if res["ok"] else "FAIL", "over the limit:", res["over"], flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
