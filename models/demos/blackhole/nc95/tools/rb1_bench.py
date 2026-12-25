# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Resid bundle op timing, one chip (card): per form and row count, --n calls of one resid program back to back in one
captured trace per switch state (off, T1, C3, all = T1 + C3), replayed --reps times with the states interleaved; time = wall of
execute_trace / n (profiler off, so it includes the ~0.3 us gap between programs, the same in every state). Every call's
outputs in every state must equal the off state's bytes (a card-side bitwise check and a back-to-back loop of n calls).

Bar before the gate (coordinator 12-25, second round): all on vs off <= -3.5 us at w1pr rows 3, <= -2.0 us at rows 12
in w1pr, w1z and f1 (the forms that write S'), and w2pr rows 12 not above 0.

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
# named states: (T1, C3, RECT = the rectangle cores without C3, RECT_AT); --states picks them (default STATES)
PRESETS = {
    "off": (False, False, False, (0, 0)),
    "T1": (True, False, False, (0, 0)),
    "C3": (False, True, False, (0, 0)),
    "all": (True, True, False, (0, 0)),
    # RB1 placement study, T1 on in every arm: ref = today's first-N cores without C3
    "ref": (True, False, False, (0, 0)),
    "rect00": (True, False, True, (0, 0)),
    "c3_00": (True, True, False, (0, 0)),
    "c3_r0": (True, True, False, (-1, 0)),
    "c3_0b": (True, True, False, (0, -1)),
    "c3_rb": (True, True, False, (-1, -1)),
}
BAR = {"w1pr_r3": -3.5, "w1pr_r12": -2.0, "w1z_r12": -2.0, "f1_r12": -2.0, "w2pr_r12": 0.0}


def bar(us: dict, st: str = "all") -> dict:
    """st - off per bar case (median us/call); a case missing from the run fails the bar"""
    cases = {}
    for k, need in BAR.items():
        d = us[k][st]["median"] - us[k]["off"]["median"] if k in us and st in us[k] else float("inf")
        cases[k] = {"d": d, "need": need, "ok": d <= need}
    return {"cases": cases, "pass": all(c["ok"] for c in cases.values())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--forms", nargs="*", default=["w1pr", "w2pr", "w1", "w1z", "r2", "f1", "n1pr"])
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3, 12])
    ap.add_argument("--n", type=int, default=32, help="calls per trace")
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--states", nargs="*", default=STATES, help=f"from {' '.join(PRESETS)}; off is the bar reference")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bad = [f for f in a.forms if f not in FORMS] + [s for s in a.states if s not in PRESETS]
    if "off" not in a.states:
        bad.append("off missing (the bar's reference)")
    if bad:
        ap.error(f"unknown {bad}")
    mesh = R.open_mesh(1, trace_region_size=64 << 20)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import resid

    g = torch.Generator().manual_seed(1227)
    dev, raw, case, outs = forms(mesh, g)
    res = {"args": vars(a), "load": os.getloadavg(), "us": {}, "bitwise": {}}
    ok = True

    def setsw(st):
        resid.T1, resid.C3, resid.RECT, resid.RECT_AT = PRESETS[st]

    states = list(a.states)
    for st in a.states:  # where each state puts the 32 / 24 cores (logical origin, NoC 0 rectangle)
        if PRESETS[st][1] or PRESETS[st][2]:
            for n in (32, 24):
                try:
                    cs, rect = resid.rect_cores(mesh, n, PRESETS[st][3])
                except AssertionError as e:  # this card's grid / harvesting: the state cannot run here
                    print(f"PLACE {st} n {n}: REFUSED ({e}); state dropped", flush=True)
                    res.setdefault("dropped", {})[st] = str(e)
                    if st in states:
                        states.remove(st)
                    continue
                print(f"PLACE {st} n {n}: logical ({cs[0].x},{cs[0].y})..({cs[-1].x},{cs[-1].y}) noc0 {rect}", flush=True)
                res.setdefault("place", {})[f"{st}/{n}"] = {"logical": [cs[0].x, cs[0].y, cs[-1].x, cs[-1].y], "noc0": list(rect)}
    g_ = mesh.compute_with_storage_grid_size()
    res["grid"] = [int(g_.x), int(g_.y)]
    print("GRID", res["grid"], flush=True)

    try:
        for form in a.forms:
            for rows in a.rows:
                f = case(form, rows)
                tr = {}
                for st in states:
                    setsw(st)
                    for t in outs(f()):  # program cache warm before the capture
                        ttnn.deallocate(t)
                    ttnn.synchronize_device(mesh)
                    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                    kept = [outs(f()) for _ in range(a.n)]  # kept allocated: see i3_micro
                    ttnn.end_trace_capture(mesh, tid, cq_id=0)
                    tr[st] = {"tid": tid, "kept": kept, "ts": []}
                setsw("off")
                for r in range(a.reps):
                    for st in states if r % 2 == 0 else states[::-1]:
                        t0 = time.perf_counter()
                        ttnn.execute_trace(mesh, tr[st]["tid"], cq_id=0, blocking=True)
                        tr[st]["ts"].append((time.perf_counter() - t0) / a.n * 1e6)
                key = f"{form}_r{rows}"
                ref = [[raw(t) for t in k] for k in tr["off"]["kept"]]
                us, mism = {}, {}
                for st in states:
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
                    f" | {st} {us[st]['median']:7.2f} ({us[st]['median'] - off:+6.2f})" for st in states if st != "off")
                    + f" us/call; mismatched {mism} of {a.n}; load {os.getloadavg()[0]:.2f}", flush=True)
                for v in tr.values():
                    ttnn.release_trace(mesh, v["tid"])
                    for k in v["kept"]:
                        for t in k:
                            ttnn.deallocate(t)
    finally:
        R.close_mesh(mesh)
    res["bars"] = {}
    for st in [s for s in a.states if PRESETS[s][1]]:  # every C3 state against off
        b = res["bars"][st] = bar(res["us"], st)
        print(f"BAR {st}: " + "  ".join(f"{k} {v['d']:+.2f}{'' if v['ok'] else ' MISS'}" for k, v in b["cases"].items())
              + f"  -> {'PASS' if b['pass'] else 'FAIL'}", flush=True)
    if "all" in res["bars"]:
        res["bar"] = res["bars"]["all"]
    res["ok"] = ok
    res["load_end"] = os.getloadavg()
    json.dump(res, open(a.out, "w"), indent=1)
    print("RESULT", "ALL OK" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
