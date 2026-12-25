# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""RB1 placement choice from an rb1_bench json (the placement study, validation/nc95-rb1/q4.sh).

Among the C3 states c3_* that pass the bar (rb1_bench.BAR: all - off at w1pr r3 and the four 12-row cases), the one
with the lowest mean of the four 12-row deltas; a place other than (0,0) must beat c3_00's mean by >= MARGIN us
(else (0,0), if it passes). Writes the place as "x,y" (NC95_RESID_RECT_AT), or "none" when no state passes, and prints
the table plus the placement-alone check (rect00 - ref at 12 rows: C3 off, the 8 x 4 rectangle vs today's cores).

    python models/demos/blackhole/nc95/tools/rb1_place.py q4_bench.json q4_place
"""

import json
import statistics
import sys

from models.demos.blackhole.nc95.tools.rb1_bench import BAR, PRESETS, bar

MARGIN = 1.0
R12 = [k for k in BAR if k.endswith("_r12")]


def choose(us: dict) -> tuple[str, list[str]]:
    lines, cand = [], {}
    states = sorted({s for k in us.values() for s in k if s.startswith("c3_")})
    for st in states:
        b = bar(us, st)
        m = statistics.mean(b["cases"][k]["d"] for k in R12)
        cand[st] = (b["pass"], m)
        lines.append(f"place {st} at {PRESETS[st][3]}: " + "  ".join(f"{k} {v['d']:+.2f}" for k, v in b["cases"].items())
                     + f"  mean r12 {m:+.2f}  {'PASS' if b['pass'] else 'FAIL'}")
    for k in R12:
        if "ref" in us.get(k, {}) and "rect00" in us[k]:
            lines.append(f"placement alone {k}: rect00 - ref = {us[k]['rect00']['median'] - us[k]['ref']['median']:+.2f} us")
    ok = {s: m for s, (p, m) in cand.items() if p}
    if not ok:
        return "none", lines + ["choice: none (no C3 place passes the bar)"]
    best = min(ok, key=ok.get)
    if best != "c3_00" and "c3_00" in ok and ok["c3_00"] - ok[best] < MARGIN:
        best = "c3_00"
    at = PRESETS[best][3]
    return f"{at[0]},{at[1]}", lines + [f"choice: {best} = NC95_RESID_RECT_AT {at[0]},{at[1]} (mean r12 {ok[best]:+.2f})"]


def main():
    us = json.load(open(sys.argv[1]))["us"]
    place, lines = choose(us)
    print("\n".join(lines))
    open(sys.argv[2], "w").write(place + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
