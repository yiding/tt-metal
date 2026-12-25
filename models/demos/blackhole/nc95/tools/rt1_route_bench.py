# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""RT1 (DP14 item 3): moe_route's multi-core form (N40, 16 cores, dense weights off as in decode) per row count, plain
(resident layers) and ROUTE_REMAP (cached layers: identity table row = every expert a hit, the record with lat, as
N38's probe), one device.

  --mode time   profiler off: device time per call, a captured trace of --n back-to-back calls / n (n40_kcost's
                method), --reps replays, median. Also each arm's outputs (ids, ws words, record words) hashed.
  --mode zones  profiler on (TT_METAL_DEVICE_PROFILER=1) and NC95_ROUTE_ZONES=1 (kernels/route_zone.h): per (arm, rows)
                one warm call then --calls eager calls, ReadDeviceProfiler after each block, so the raw
                profile_log_device.csv holds the blocks in order; `--parse CSV` turns its r-* rows into per-stage
                medians (rt1_route_zones below). Outputs hashed as in time mode (zones must not change them).

    python models/demos/blackhole/nc95/tools/rt1_route_bench.py --mode time --out t.json
    NC95_ROUTE_ZONES=1 TT_METAL_DEVICE_PROFILER=1 ... --mode zones --out z.json
    python models/demos/blackhole/nc95/tools/rt1_route_bench.py --parse zones.csv --plan z.json --out zt.json
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import statistics
import sys
import time

import torch

EA, K, SCALE, E, L = 512, 10, 3.16, 256, 768
MHZ = 1350.0
ARMS = ("plain", "remap")


def _h(t) -> str:
    return hashlib.sha1(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


def make_inputs(ttnn, moe_route, mesh, rows):
    from models.demos.blackhole.nc95.tools.n38_route_remap_check import tables

    g = torch.Generator().manual_seed(3)
    bias_rep = moe_route.replicate_rows(torch.randn(EA, generator=g) * 0.05, mesh)
    ot = torch.zeros(1, 1, 1, 8, dtype=torch.int32)
    card_off = ttnn.from_torch(ot, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh)
    table = ttnn.from_torch(tables(0), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh)
    per = {}
    for T in rows:
        lg = ttnn.from_torch(torch.randn(1, 1, T, EA, generator=g) * 2, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                             device=mesh)
        lat = ttnn.from_torch(torch.randn(1, 1, T, L, generator=g).to(torch.bfloat16), dtype=ttnn.bfloat16,
                              layout=ttnn.TILE_LAYOUT, device=mesh)
        rec = ttnn.from_torch(torch.zeros(1, 1, 1, moe_route.record_words(T, K, L), dtype=torch.int32),
                              dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh)
        per[T] = dict(lg=lg, lat=lat, rec=rec)
    return dict(bias_rep=bias_rep, card_off=card_off, table=table, per=per)


def call(moe_route, x, T, arm):
    p = x["per"][T]
    rm = moe_route.Remap(x["table"], 0, p["rec"], p["lat"]) if arm == "remap" else None
    return moe_route.run(p["lg"], x["bias_rep"], x["card_off"], k=K, e_local=E, scale=SCALE, cores=16, dense=False,
                         remap=rm)


def outputs(ttnn, x, T, arm, res) -> dict:
    _, ids, ws = res
    o = {"ids": _h(ttnn.to_torch(ids).to(torch.int32)), "ws": _h(ttnn.to_torch(ws).float())}
    if arm == "remap":
        o["rec"] = _h(ttnn.to_torch(x["per"][T]["rec"]).to(torch.int32))
    return o


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("time", "zones"))
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3, 6, 9, 12])
    ap.add_argument("--arms", nargs="*", default=list(ARMS), choices=ARMS)
    ap.add_argument("--n", type=int, default=200, help="time: calls per trace")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--calls", type=int, default=4, help="zones: eager calls per block (after one warm call)")
    ap.add_argument("--parse", help="zones: the r-* rows of a raw profile_log_device.csv")
    ap.add_argument("--plan", help="--parse: the zones run's json (block order)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.parse:
        out = rt1_route_zones(a.parse, json.load(open(a.plan)))
        json.dump(out, open(a.out, "w"), indent=1)
        return 0 if out["blocks_ok"] else 3
    if a.mode is None:
        ap.error("--mode or --parse")
    from models.demos.blackhole.nc95.tt import runtime as R

    mesh = R.open_mesh(1, trace_region_size=64 << 20)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import moe_route

    res = {"args": vars(a), "zones_build": moe_route.ZONES, "us": {}, "out": {}, "blocks": []}
    try:
        x = make_inputs(ttnn, moe_route, mesh, a.rows)
        for arm in a.arms:
            for T in a.rows:
                key = f"{arm}/{T}"
                r = call(moe_route, x, T, arm)  # compile + warm
                ttnn.synchronize_device(mesh)
                res["out"][key] = outputs(ttnn, x, T, arm, r)
                if a.mode == "time":
                    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                    outs = [call(moe_route, x, T, arm) for _ in range(a.n)]
                    ttnn.end_trace_capture(mesh, tid, cq_id=0)
                    ts = []
                    for _ in range(a.reps):
                        ttnn.synchronize_device(mesh)
                        t0 = time.perf_counter()
                        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                        ts.append((time.perf_counter() - t0) / a.n * 1e6)
                    ttnn.release_trace(mesh, tid)
                    del outs
                    res["us"][key] = {"median": sorted(ts)[len(ts) // 2], "all": ts}
                    print(f"{key}: {res['us'][key]['median']:.2f} us/call (min {min(ts):.2f})", flush=True)
                else:
                    ttnn.ReadDeviceProfiler(mesh)  # drop the warm call's markers from the block (still in the log)
                    for _ in range(a.calls):
                        call(moe_route, x, T, arm)
                    ttnn.synchronize_device(mesh)
                    ttnn.ReadDeviceProfiler(mesh)
                    res["blocks"].append({"arm": arm, "rows": T, "calls": a.calls + 1})
                    print(f"{key}: zones block done", flush=True)
    finally:
        R.close_mesh(mesh)
    json.dump(res, open(a.out, "w"), indent=1)
    return 0


# ------------------------------------------------------------------------------------------------- zone table


def rt1_route_zones(path: str, plan: dict) -> dict:
    """per core and RISC, the r-*-all zones in time order are the calls in the plan's block order (each block: one warm
    call + --calls); the merge core is the one whose writer has r-wr-merge. Per (arm, rows, role, RISC, zone): median
    us over the block's measured calls (the warm call dropped)."""
    ev = collections.defaultdict(list)  # (chip, x, y, risc) -> [(t, name, type)]
    with open(path) as f:
        for r in csv.reader(f):
            if len(r) < 12 or not r[10].startswith("r-"):
                continue
            ev[(r[0], r[1], r[2], r[3])].append((int(r[5]), r[10], r[11]))
    blocks = plan["blocks"]
    order = [(b["arm"], b["rows"], i) for b in blocks for i in range(b["calls"])]
    calls = collections.defaultdict(list)  # (core key) -> [ {zone: cycles} per call in time order ]
    unpaired = 0
    for key, lst in ev.items():
        lst.sort(key=lambda e: e[0])
        stack, cur = [], None
        for t, name, typ in lst:
            if typ == "ZONE_START":
                stack.append((name, t))
                if name.endswith("-all"):
                    cur = collections.defaultdict(int)
                    cur["_start"] = t
            elif typ == "ZONE_END":
                if not stack or stack[-1][0] != name:
                    unpaired += 1
                    stack, cur = [], None
                    continue
                _, t0 = stack.pop()
                if cur is None:
                    continue
                cur[name] += t - t0
                if name.endswith("-all"):
                    calls[key].append(dict(cur))
                    cur = None
    merge_cores = {(k[0], k[1], k[2]) for k, cs in calls.items() if any("r-wr-merge" in c for c in cs)}
    ok = all(len(cs) == len(order) for cs in calls.values()) and len(merge_cores) == 1
    table = collections.defaultdict(list)
    starts = collections.defaultdict(dict)  # (call index) -> {core key: start}
    for key, cs in calls.items():
        role = "merge" if (key[0], key[1], key[2]) in merge_cores else "worker"
        for i, c in enumerate(cs[: len(order)]):
            arm, rows, j = order[i]
            starts[i][key] = c.get("_start")
            if j == 0:
                continue
            for z, v in c.items():
                if z != "_start":
                    table[(arm, rows, role, key[3], z)].append(v / MHZ)
    out = {"unpaired": unpaired, "cores": len({(k[0], k[1], k[2]) for k in calls}), "calls_per_core":
           sorted({len(cs) for cs in calls.values()}), "expected_calls": len(order), "blocks_ok": ok, "zones": {}}
    for (arm, rows, role, risc, z), v in sorted(table.items()):
        v.sort()
        # workers: the median over cores and calls; and the slowest worker per call (the merge waits for it)
        out["zones"].setdefault(f"{arm}/{rows}", {}).setdefault(f"{role}/{risc}", {})[z] = {
            "med": round(statistics.median(v), 3), "p90": round(v[int(len(v) * 0.9)], 3), "n": len(v)}
    for k, g in out["zones"].items():
        print(k)
        for rr, zs in g.items():
            print("  ", rr, " ".join(f"{z}={d['med']:.2f}" for z, d in zs.items()))
    return out


if __name__ == "__main__":
    sys.exit(main())
