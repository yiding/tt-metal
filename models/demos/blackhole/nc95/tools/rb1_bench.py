# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Resid bundle op timing, one chip (card): per form and row count, --n calls of one resid program back to back in one
captured trace per switch state (off, T1, T2, C3, all), replayed --reps times with the states interleaved; time = wall of
execute_trace / n (profiler off, so it includes the ~0.3 us gap between programs, the same in every state). Every call's
outputs in every state must equal the off state's bytes (a card-side bitwise check and a back-to-back loop of n calls).

Bar before the full gate (coordinator 12-25): all three on at least 3.5 us faster per 32-core program at 3 rows.

    python models/demos/blackhole/nc95/tools/rb1_bench.py --out b.json
"""

import argparse
import json
import os
import time

import torch

from models.demos.blackhole.nc95.tools.rb1_check import ARMS, FORMS, forms
from models.demos.blackhole.nc95.tt import runtime as R

STATES = ["off"] + list(ARMS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--forms", nargs="*", default=["w1pr", "w2pr", "w1", "w1z", "r2", "f1", "n1pr"])
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3, 12])
    ap.add_argument("--n", type=int, default=32, help="calls per trace")
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bad = [f for f in a.forms if f not in FORMS]
    if bad:
        ap.error(f"unknown {bad}")
    mesh = R.open_mesh(1, trace_region_size=64 << 20)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import resid

    g = torch.Generator().manual_seed(1227)
    dev, raw, case, outs = forms(mesh, g)
    res = {"args": vars(a), "load": os.getloadavg(), "us": {}, "bitwise": {}}
    ok = True

    def setsw(names):
        resid.T1, resid.T2, resid.C3 = ("T1" in names), ("T2" in names), ("C3" in names)

    try:
        for form in a.forms:
            for rows in a.rows:
                f = case(form, rows)
                tr = {}
                for st in STATES:
                    setsw(ARMS.get(st, ()))
                    for t in outs(f()):  # program cache warm before the capture
                        ttnn.deallocate(t)
                    ttnn.synchronize_device(mesh)
                    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                    kept = [outs(f()) for _ in range(a.n)]  # kept allocated: see i3_micro
                    ttnn.end_trace_capture(mesh, tid, cq_id=0)
                    tr[st] = {"tid": tid, "kept": kept, "ts": []}
                setsw(())
                for r in range(a.reps):
                    for st in STATES if r % 2 == 0 else STATES[::-1]:
                        t0 = time.perf_counter()
                        ttnn.execute_trace(mesh, tr[st]["tid"], cq_id=0, blocking=True)
                        tr[st]["ts"].append((time.perf_counter() - t0) / a.n * 1e6)
                key = f"{form}_r{rows}"
                ref = [[raw(t) for t in k] for k in tr["off"]["kept"]]
                us, mism = {}, {}
                for st in STATES:
                    if st != "off":
                        got = [[raw(t) for t in k] for k in tr[st]["kept"]]
                        mism[st] = sum(not (len(x) == len(y) and all(torch.equal(p, q) for p, q in zip(x, y)))
                                       for x, y in zip(ref, got))
                    ts = sorted(tr[st]["ts"])
                    us[st] = {"median": ts[len(ts) // 2], "min": ts[0], "max": ts[-1]}
                ok &= not any(mism.values())
                res["us"][key], res["bitwise"][key] = us, {"calls": a.n, "mismatched": mism}
                off = us["off"]["median"]
                print(f"BENCH {key:10s} off {off:7.2f}" + "".join(
                    f" | {st} {us[st]['median']:7.2f} ({us[st]['median'] - off:+6.2f})" for st in STATES[1:])
                    + f" us/call; mismatched {mism} of {a.n}; load {os.getloadavg()[0]:.2f}", flush=True)
                for v in tr.values():
                    ttnn.release_trace(mesh, v["tid"])
                    for k in v["kept"]:
                        for t in k:
                            ttnn.deallocate(t)
    finally:
        R.close_mesh(mesh)
    b = res["us"].get("w1pr_r3")
    if b:
        res["bar"] = {"form": "w1pr_r3", "all_minus_off_us": b["all"]["median"] - b["off"]["median"], "need": -3.5}
        print("BAR w1pr rows 3: all - off = %+.2f us (need <= -3.5)" % res["bar"]["all_minus_off_us"], flush=True)
    res["ok"] = ok
    res["load_end"] = os.getloadavg()
    json.dump(res, open(a.out, "w"), indent=1)
    print("RESULT", "ALL OK" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
