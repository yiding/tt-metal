# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DP12: GDP decode-step zone table from a device profile taken with NC95_GDP_ZONES=1 (kernels/gdp_zone.h).

Input: the g-* rows of the profiler's raw profile_log_device.csv (the queue greps them out before deleting the raw
log; the header line is not needed). Zones are paired per (chip, core, RISC) with a stack; each g-all zone is one
gdp_step program on one core, and its g-decay count is the program's rows (1: plain / drafter, 3: verify at
depth 2). Per rows and RISC (TRISC_0 unpack, TRISC_1 math): programs, then per zone the median and p90 duration
(us), calls per program, us per program and the share of g-all.

    python models/demos/blackhole/nc95/tools/dp12_zones.py zones.csv --out zones.json
"""

import argparse
import collections
import csv
import json
import statistics

MHZ = 1350.0
ORDER = ["g-all", "g-gates", "g-conv", "g-l2", "g-kcol", "g-decay", "g-vread", "g-delta", "g-upd", "g-hsplit",
         "g-out", "g-gnorm", "g-gn-g", "g-gn-wait", "g-gn-stat", "g-gn-out"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out")
    a = ap.parse_args()
    ev = collections.defaultdict(list)  # (chip, x, y, risc) -> [(t, name, type)]
    with open(a.csv) as f:
        for r in csv.reader(f):
            if len(r) < 12 or not r[10].startswith("g-"):
                continue
            ev[(r[0], r[1], r[2], r[3])].append((int(r[5]), r[10], r[11]))
    progs = []  # (rows, risc, core, {zone: [dur cycles]})
    bad = 0
    for key, lst in ev.items():
        lst.sort(key=lambda e: e[0])
        stack, cur = [], None
        for t, name, typ in lst:
            if typ == "ZONE_START":
                stack.append((name, t))
                if name == "g-all":
                    cur = collections.defaultdict(list)
            elif typ == "ZONE_END":
                if not stack or stack[-1][0] != name:
                    bad += 1
                    stack, cur = [], None
                    continue
                _, t0 = stack.pop()
                if cur is None:
                    continue
                cur[name].append(t - t0)
                if name == "g-all":
                    progs.append((len(cur.get("g-decay", [])), key[3], key, cur))
                    cur = None
    out = {"programs": len(progs), "unpaired": bad, "groups": {}}
    groups = collections.defaultdict(list)
    for rows, risc, core, z in progs:
        groups[(rows, risc)].append(z)
    for (rows, risc), zs in sorted(groups.items()):
        n = len(zs)
        allm = statistics.median(z["g-all"][0] for z in zs) / MHZ
        print(f"\nrows {rows} {risc}: {n} core-programs, g-all median {allm:.2f} us")
        print(f"  {'zone':10s} {'med us':>8s} {'p90 us':>8s} {'calls':>6s} {'us/prog':>8s} {'share':>6s}")
        g = {}
        for name in ORDER:
            d = [x for z in zs for x in z.get(name, [])]
            if not d:
                continue
            d.sort()
            calls = len(d) / n
            per = statistics.median(sum(z.get(name, [])) for z in zs) / MHZ
            row = dict(med=d[len(d) // 2] / MHZ, p90=d[int(len(d) * 0.9)] / MHZ, calls=calls, per_prog=per,
                       share=per / allm if allm else 0)
            g[name] = row
            print(f"  {name:10s} {row['med']:8.2f} {row['p90']:8.2f} {calls:6.1f} {per:8.2f} {row['share']:6.1%}")
        out["groups"][f"rows{rows}_{risc}"] = dict(core_programs=n, g_all_med_us=allm, zones=g)
    print(f"\n{len(progs)} core-programs, {bad} unpaired zone ends")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
