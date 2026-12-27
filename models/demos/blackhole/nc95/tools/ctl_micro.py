# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Time per call of spec_ctl and samp_ctl, C++ against Rust (NC95_SAMPLER_RUST=ctl), on both cards, for each number of --lanes.

Families: the calls of a step, --n times within one trace. The time is execute_trace's by n, with the profiler off.
    accept, advance          spec_ctl
    picks                    spec_ctl accept and its k picks (accept sets the number of picks back)
    s-accept, s-final        samp_ctl
    step                     all of a sampled step in the server's order: accept, final, each pick by both, advance
Two arms, `both` (C++, the name i3_micro gives it) and `rust`, take turns, forward and backward. Both work on the same tensors, which are set to
the same numbers before each run, and are compared after it, all numbers of all of them.

    python models/demos/blackhole/nc95/tools/ctl_micro.py --out micro.json
"""

import argparse
import json
import os
import time

import numpy as np

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tools.ctl_rust_check import Decoders, differ, made_drafts, made_laws, made_pairs, made_rows

ARMS = {"both": "0", "rust": "ctl"}


def families(c, s, head, drawn, rest, pair, row):
    k = c.k
    return {
        "accept": lambda: c.accept(head),
        "picks": lambda: (c.accept(head), *(c.pick(pair, bump=n > 0) for n in range(k))),
        "advance": lambda: c.advance(head),
        "s-accept": lambda: s.accept(drawn),
        "s-final": lambda: s.final(drawn, rest),
        "step": lambda: (c.accept(head), s.accept(drawn), s.final(drawn, rest), *(f() for n in range(k) for f in (lambda: c.pick(pair, bump=n > 0), lambda: s.pick(row, pair))), c.advance(head)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, nargs="*", default=[1, 4])
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    import ttnn

    from models.demos.blackhole.nc95.tt import runtime as R
    from models.demos.blackhole.nc95.tt import sampling as S
    from models.demos.blackhole.nc95.tt.fused import sampler_rust
    from models.demos.blackhole.nc95.tt.model import NC95Device

    mesh = R.open_mesh(2, trace_region_size=R.TRACE_MB << 20)
    res = {"args": vars(a), "ok": False, "load_start": load_avg(), "us": {}, "bitwise": {}}
    try:
        of = Decoders(mesh)
        for B in a.lanes:
            g = np.random.default_rng([a.seed, B])
            c, s = of.new(B, a.depth, True, 2)
            rows = a.depth + 1
            head = made_pairs(g, 2, B * rows)
            tokens = NC95Device.pick_top1(torch.from_numpy(np.nan_to_num(head, nan=0.0))).view(B, rows).tolist()
            P = S.RECOMMENDED
            start = ([int(g.integers(0, 1 << 20)) for _ in range(B)], made_drafts(g, tokens, a.depth), [S.SamplingParams(P.temperature, P.top_p, P.min_p, P.top_k, l) for l in range(B)], made_laws(g))
            given = [of.dev(x) for x in (head, made_rows(g, 2, B * rows), made_rows(g, 2, B), made_pairs(g, 2, B), made_rows(g, 2, B))]
            for name, call in families(c, s, *given).items():
                traces, times, seen, bad = {}, {n: [] for n in ARMS}, {}, 0
                of.set(c, s, *start)
                for arm, switch in ARMS.items():
                    os.environ[sampler_rust.SWITCH] = switch
                    call()  # nothing is compiled or loaded within the trace
                    ttnn.synchronize_device(mesh)
                    traces[arm] = ttnn.begin_trace_capture(mesh, cq_id=0)
                    for _ in range(a.n):
                        call()
                    ttnn.end_trace_capture(mesh, traces[arm], cq_id=0)
                for rep in range(a.reps):
                    for arm in list(ARMS)[:: 1 if rep % 2 == 0 else -1]:
                        of.set(c, s, *start)
                        ttnn.synchronize_device(mesh)
                        t0 = time.perf_counter()
                        ttnn.execute_trace(mesh, traces[arm], cq_id=0, blocking=True)
                        times[arm].append((time.perf_counter() - t0) / a.n * 1e6)
                        if rep < 2:
                            seen[arm] = of.seen(c, s)
                    if rep < 2:
                        bad += len(differ(seen["both"], seen["rust"]))
                key = f"B{B}_{name}"
                res["us"][key] = {n: {"median": float(np.median(t[1:])), "all": t} for n, t in times.items()}
                res["bitwise"][key] = {"mismatched": {"rust": bad}}
                print(f"{key:14s} C++ {np.median(times['both'][1:]):7.2f} Rust {np.median(times['rust'][1:]):7.2f} us, different tensors {bad}", flush=True)
                for t in traces.values():
                    ttnn.release_trace(mesh, t)
        res["ok"] = bool(res["us"]) and not any(b["mismatched"]["rust"] for b in res["bitwise"].values())
    finally:
        R.close_mesh(mesh)
        res["ran"], res["load_end"] = sampler_rust.RAN, load_avg()
        json.dump(res, open(a.out, "w"), indent=1)
    print("RESULT", "OK" if res["ok"] else "FAIL", flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
