# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DP12: per-RISC kernel durations per family from the profiler's cpp_device_perf_report.csv (CPU only).

Matches the dp11_profile programs (chip, start cycle) to the report rows (DEVICE ID, DEVICE KERNEL START CYCLE) and
prints, per family and unit kind (plain / verify ...), the median per-call kernel duration, the BRISC / NCRISC /
TRISC0-2 kernel durations (the report's per-RISC max over cores) and the first-to-last core start.

    python tools/dp12_risc.py p_8k.json profdir/.logs/cpp_device_perf_report.csv
"""

import csv
import json
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from dp11_analyze import unit_of  # noqa: E402
from dp12_families import family  # noqa: E402

COLS = ["DEVICE KERNEL DURATION [ns]", "DEVICE BRISC KERNEL DURATION [ns]", "DEVICE NCRISC KERNEL DURATION [ns]",
        "DEVICE TRISC0 KERNEL DURATION [ns]", "DEVICE TRISC1 KERNEL DURATION [ns]", "DEVICE TRISC2 KERNEL DURATION [ns]",
        "DEVICE KERNEL FIRST TO LAST START [ns]"]


def main():
    pj, rep = sys.argv[1], sys.argv[2]
    d = json.load(open(pj))
    L = d["labels"]
    want = {}
    for kind, progs in [("plain", d.get("plain", {}).get("programs", []))] + [("spec", s["programs"]) for s in d["spec"]]:
        for p in progs:
            want[(p[0], p[1])] = (kind, p)
    devs = sorted({k[0] for k in want})
    rows = {}
    with open(rep) as f:
        r = csv.DictReader(f)
        for row in r:
            try:
                key = (int(row["DEVICE ID"]), int(row["DEVICE KERNEL START CYCLE"]))
            except ValueError:
                continue
            rows[key] = row
    # the json's chip index vs report DEVICE ID: try identity, else map by order
    ids = sorted({k[0] for k in rows})
    hit = sum(1 for k in want if k in rows)
    cmap = {c: c for c in devs}
    if hit < len(want) // 2:
        cmap = dict(zip(devs, ids))
        hit = sum(1 for k in want if (cmap[k[0]], k[1]) in rows)
    print(f"matched {hit} / {len(want)} programs (chip map {cmap})")
    agg = defaultdict(lambda: defaultdict(list))
    for (c, s), (kind, p) in want.items():
        row = rows.get((cmap[c], s))
        if row is None or c != 0:
            continue
        l = L[p[5]]
        u = unit_of(l[5], l[1])
        fm = family(l[0], l[1], l[2], l[4])
        if fm in ("resid",):
            fm = f"resid:{l[1]}"
        k = (fm, "plain" if kind == "plain" else u)
        for col in COLS:
            v = row[col]
            agg[k][col].append(float(v) / 1e3 if v not in ("", None) else float("nan"))
        agg[k]["cores"].append(int(row["CORE COUNT"]))
    print(f"{'family':24s} {'unit':8s} {'n':>4s} {'kern':>7s} {'BR':>7s} {'NC':>7s} {'T0':>7s} {'T1':>7s} {'T2':>7s} {'skew':>6s} {'cores':>5s}")
    for k in sorted(agg, key=lambda k: (k[1], -sum(agg[k][COLS[0]]))):
        a = agg[k]
        med = [statistics.median(a[c]) for c in COLS]
        print(f"{k[0]:24s} {k[1]:8s} {len(a[COLS[0]]):4d} " + " ".join(f"{m:7.1f}" if c != COLS[-1] else f"{m:6.2f}" for m, c in zip(med, COLS))
              + f" {statistics.median(a['cores']):5.0f}")


if __name__ == "__main__":
    main()
