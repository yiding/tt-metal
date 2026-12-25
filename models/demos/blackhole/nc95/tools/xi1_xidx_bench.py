# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""XI1: experts_idx per call on real routing (the N14 dumps), one device, as the target configuration calls it
(rows_out = the row-major live rows; the TP2 gather is not part of this program on one card).

A call = one MoE layer for `streams` lanes at depth 2: rows 0..2 (committed token + 2 drafts) of a verify step of
`streams` different dump items at the same layer (rows = 3 x streams), as card c sees it (local id = global - 256 c,
slot weight 0 off the card). Arms:
  cached    the 14 cached layers' shape: K = 128 slots per card; the per-(layer, card) hit set = the 128 local experts
            routed most often in the dumps (a static stand-in for N38's LRU state); a hit reads its slot, a miss has
            weight 0 on the device (the CPU's). DP14: 9.2 / 17.9 / 26.8 / 33.5 hit groups at 1-4 streams.
  resident  the resident layers' shape: E = 256 local experts, every on-card slot read.
Random bfp4 weights in the banked layout (the model's), random bf16 latent rows.

  --mode time   profiler off: per (arm, streams, card) --calls distinct calls captured in one trace, --reps replays,
                us per call (median); each call's output hashed (a later kernel change must reproduce them).
  --mode zones  profiler on + NC95_XIDX_ZONES=1 (kernels/xidx_zone.h): per (arm, streams, card) one warm call then
                --zcalls calls, ReadDeviceProfiler after each block; outputs hashed as in time mode.
  --parse CSV --plan zones.json   the x-* rows of profile_log_device.csv -> per-stage table (xi1_zones below).

    python models/demos/blackhole/nc95/tools/xi1_xidx_bench.py --mode time --out t.json
"""

from __future__ import annotations

import argparse
import collections
import csv
import glob
import hashlib
import json
import os
import random
import statistics
import sys
import time

import torch

K, LOCAL, SLOTS, L, H = 10, 256, 128, 768, 4096
MHZ = 1350.0
W1_UNIT, W2_UNIT = 24 * 576, 32 * 576  # bytes per w1 unit (one column, 24 tiles) / w2 unit (column m, quarter q)
ARMS = ("cached", "resident")
MARKERS_PER_RISC = 250


def _h(t) -> str:
    return hashlib.sha1(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


def load_dumps(path):
    out = []
    for f in sorted(glob.glob(os.path.join(path, "*.pt"))):
        d = torch.load(f)
        if d["ver_ids"].shape[0]:
            out.append((d["ver_ids"][:, :3].long(), d["ver_w"][:, :3].float()))
    return out


def hit_sets(dumps, card):
    """per layer: the SLOTS local experts routed most often on card `card` (rows 0..2 of every verify step) -> slot"""
    nl = dumps[0][0].shape[2]
    cnt = torch.zeros(nl, LOCAL, dtype=torch.long)
    for ids, _ in dumps:
        x = ids.permute(2, 0, 1, 3).reshape(nl, -1)  # [layer, steps*rows*k]
        on = (x // LOCAL) == card
        loc = torch.where(on, x - LOCAL * card, torch.full_like(x, LOCAL))
        for layer in range(nl):
            cnt[layer] += torch.bincount(loc[layer], minlength=LOCAL + 1)[:LOCAL]
    sets = []
    for layer in range(nl):
        top = torch.argsort(cnt[layer], descending=True, stable=True)[:SLOTS]
        m = torch.full((LOCAL,), -1, dtype=torch.long)
        m[top] = torch.arange(SLOTS)
        sets.append(m)
    return sets


def calls_for(arm, streams, dumps, n, card, rng, sets=None):
    """n calls: (ids long [S] (local id or slot), ws float [S] (0 off card / miss), layer)"""
    out = []
    nl = dumps[0][0].shape[2]
    while len(out) < n:
        layer = rng.randrange(nl)
        items = rng.sample(range(len(dumps)), streams)
        ids, ws = [], []
        for it in items:
            a_ids, a_w = dumps[it]
            s = rng.randrange(a_ids.shape[0])
            ids.append(a_ids[s, :, layer])
            ws.append(a_w[s, :, layer])
        ids, ws = torch.cat(ids).reshape(-1), torch.cat(ws).reshape(-1)
        on = (ids // LOCAL) == card
        loc = torch.where(on, ids - LOCAL * card, torch.zeros_like(ids))
        w = torch.where(on, ws, torch.zeros_like(ws))
        if arm == "cached":
            slot = sets[layer][loc]
            hit = on & (slot >= 0)
            loc = torch.where(hit, slot, torch.zeros_like(slot))
            w = torch.where(hit, ws, torch.zeros_like(ws))
        out.append((loc, w, layer))
    return out


def groups(ids, ws) -> int:
    return len(set(ids[ws != 0].tolist()))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("time", "zones"))
    ap.add_argument("--dumps", default="/data/q38fn-ws/validation/nc95-n14/dumps")
    ap.add_argument("--arms", nargs="*", default=list(ARMS), choices=ARMS)
    ap.add_argument("--streams", type=int, nargs="*", default=[1, 2, 3, 4])
    ap.add_argument("--cards", type=int, nargs="*", default=[0, 1], help="routing as card c sees it (run on one card)")
    ap.add_argument("--calls", type=int, default=64, help="time: distinct calls per (arm, streams, card)")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--zcalls", type=int, default=4, help="zones: calls per block after one warm call")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--experts", type=int, default=0, help="simulator smoke only: experts in DRAM (ids mod E)")
    ap.add_argument("--parse", help="zones: the x-* rows of a raw profile_log_device.csv")
    ap.add_argument("--plan", help="--parse: the zones run's json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.parse:
        out = xi1_zones(a.parse, json.load(open(a.plan)))
        json.dump(out, open(a.out, "w"), indent=1)
        return 0 if out["blocks_ok"] else 3
    if a.mode is None:
        ap.error("--mode or --parse")
    dumps = load_dumps(a.dumps)
    sets = {c: hit_sets(dumps, c) for c in a.cards}

    from models.demos.blackhole.nc95.tt import runtime as R

    mesh = R.open_mesh(1, trace_region_size=64 << 20)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import experts_idx
    from models.demos.blackhole.nc95.tt.fused import xlayout as XL

    g = torch.Generator().manual_seed(a.seed)
    rng = random.Random(a.seed)
    kw = dict(layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    res = {"args": vars(a), "zones_build": experts_idx.ZONES, "load_start": open("/proc/loadavg").read().split()[:3],
           "us": {}, "out": {}, "groups": {}, "blocks": []}
    t0 = time.time()

    def weights(E):
        w1 = ttnn.rand([1, E, L, H], device=mesh, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT,
                       memory_config=ttnn.DRAM_MEMORY_CONFIG, low=-0.08, high=0.08, seed=a.seed + 1)
        w2 = ttnn.rand([1, E, H, L], device=mesh, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT,
                       memory_config=ttnn.DRAM_MEMORY_CONFIG, low=-0.03, high=0.03, seed=a.seed + 2)
        w1b = XL.Banked(*XL.relayout(w1, 1, 1, 0))
        w2b = XL.Banked(*XL.relayout(w2, 1, experts_idx.Q, 0))
        ttnn.deallocate(w1)
        ttnn.deallocate(w2)
        return w1b, w2b

    try:
        for arm in a.arms:
            E = a.experts or (SLOTS if arm == "cached" else LOCAL)
            w1b, w2b = weights(E)
            print(f"{arm}: weights {time.time() - t0:.0f} s", flush=True)
            for s in a.streams:
                T = 3 * s
                for card in a.cards:
                    key = f"{arm}/{s}/{card}"
                    n = a.calls if a.mode == "time" else a.zcalls + 1
                    calls = [(ids % E, ws, layer) for ids, ws, layer in calls_for(arm, s, dumps, n, card, rng, sets[card])]
                    dev = []
                    for ids, ws, _ in calls:
                        lat = ttnn.from_torch(torch.randn(1, 1, T, L, generator=g), dtype=ttnn.bfloat16, **kw)
                        it = ttnn.from_torch(ids.view(1, 1, 1, -1).to(torch.int32), dtype=ttnn.uint16,
                                             layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                             memory_config=ttnn.DRAM_MEMORY_CONFIG)
                        wt = ttnn.from_torch(ws.view(1, 1, -1, 1), dtype=ttnn.float32, **kw)
                        dev.append((lat, it, wt))
                    nu = [groups(ids, ws) for ids, ws, _ in calls]
                    nv = [int((ws != 0).sum()) for _, ws, _ in calls]
                    res["groups"][key] = {"nu_mean": sum(nu) / len(nu), "nv_mean": sum(nv) / len(nv), "nu": nu,
                                          "nv": nv, "layers": [c[2] for c in calls]}

                    def one(x):
                        return experts_idx.run(x[0], x[1], x[2], w1b, w2b, K, 16.0, rows_out=True)

                    if a.mode == "time":
                        outs = [ttnn.to_torch(one(x)) for x in dev]  # compile + warm, and the outputs
                        res["out"][key] = _h(torch.stack(outs))
                        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                        for x in dev:
                            one(x)
                        ttnn.end_trace_capture(mesh, tid, cq_id=0)
                        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                        ts = []
                        for _ in range(a.reps):
                            ttnn.synchronize_device(mesh)
                            t1 = time.perf_counter()
                            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                            ts.append((time.perf_counter() - t1) / len(dev) * 1e6)
                        ttnn.release_trace(mesh, tid)
                        res["us"][key] = {"median": sorted(ts)[len(ts) // 2], "all": ts,
                                          "load": open("/proc/loadavg").read().split()[:3]}
                        print(f"{key}: rows {T} groups {res['groups'][key]['nu_mean']:.1f} valid "
                              f"{res['groups'][key]['nv_mean']:.1f}: {res['us'][key]['median']:.2f} us/call "
                              f"(min {min(ts):.2f})", flush=True)
                    else:
                        o = ttnn.to_torch(one(dev[0]))  # warm (compile), its markers dropped from the block
                        ttnn.synchronize_device(mesh)
                        ttnn.ReadDeviceProfiler(mesh)
                        outs = [o]
                        for x in dev[1:]:
                            outs.append(ttnn.to_torch(one(x)))
                        ttnn.synchronize_device(mesh)
                        ttnn.ReadDeviceProfiler(mesh)
                        res["out"][key] = _h(torch.stack(outs))
                        res["blocks"].append({"arm": arm, "streams": s, "rows": T, "card": card, "calls": n,
                                              "nu": nu, "nv": nv})
                        print(f"{key}: zones block done (groups {nu})", flush=True)
                    for x in dev:
                        for t in x:
                            ttnn.deallocate(t)
            for t in (w1b.t, w2b.t):
                ttnn.deallocate(t)
    finally:
        R.close_mesh(mesh)
    res["load_end"] = open("/proc/loadavg").read().split()[:3]
    res["wall_s"] = round(time.time() - t0, 1)
    json.dump(res, open(a.out, "w"), indent=1)
    return 0


# ------------------------------------------------------------------------------------------------- zone table


def _calls_per_risc(path):
    """(chip, x, y, risc) -> list of calls in time order; a call = {zone: [(t0, t1), ...]} between x-*-all markers"""
    ev = collections.defaultdict(list)
    with open(path) as f:
        for r in csv.reader(f):
            if len(r) < 12 or not r[10].startswith("x-"):
                continue
            ev[(r[0], r[1], r[2], r[3])].append((int(r[5]), r[10], r[11]))
    calls, unpaired, markers = collections.defaultdict(list), 0, collections.Counter()
    for key, lst in ev.items():
        lst.sort(key=lambda e: e[0])
        stack, cur, n = [], None, 0
        for t, name, typ in lst:
            n += 1
            if typ == "ZONE_START":
                stack.append((name, t))
                if name.endswith("-all"):
                    cur, n = collections.defaultdict(list), 1
            elif typ == "ZONE_END":
                if not stack or stack[-1][0] != name:
                    unpaired += 1
                    stack, cur = [], None
                    continue
                _, t0 = stack.pop()
                if cur is None:
                    continue
                cur[name].append((t0, t))
                if name.endswith("-all"):
                    calls[key].append(dict(cur))
                    markers[key] = max(markers[key], n)
                    cur = None
    return calls, unpaired, markers


def _span(iv):
    return sum(t1 - t0 for t0, t1 in iv)


def _overlap(iv, lo, hi):
    """cycles of intervals iv inside [lo, hi)"""
    return sum(max(0, min(t1, hi) - max(t0, lo)) for t0, t1 in iv)


def xi1_zones(path: str, plan: dict) -> dict:
    """Per call (the plan's blocks in order, each block's first call = warm, dropped) and core role:
      A = reader has x-rd-w1 zones (cores 0..63: w1 columns + w2 units), B = the other 32 (w2 only), owner = writer
      has x-wr-out (q = 0). Per-unit w1 zones are column 0's only (kernels/xidx_zone.h), x-rd-w1c = one column.
    A call is complete when every reader has nu x-rd-w2 zones and every A reader nu x-rd-w1 (plan's nu): a full
    profiler buffer drops zones without a pairing error, so the marker count alone does not show it. Per (arm/streams/card, role, RISC, zone): the per-call sum over the zone's occurrences, median
      over cores and calls (us), and its count per call.
    Derived per call (one card's global timer; per-core offsets are < 0.3 us):
      wall           first x-*-all start to last x-*-all end over every core and RISC
      w1 / w2 phase  first unit (w1: column) start to last end over every core; their bytes / span = GB/s
      h_ready        the last A core's exchange end (x-wr-xchg) - call start: the end of the A phase
      b_wait_both    B compute's wait for h (x-cp-hw): the part while its core's first w2 unit had not landed either
                     ("waiting for both inputs"), and the part with that w2 unit already in L1 (h only)
      rd_gaps        per A core reader: time between consecutive column-0 w1 units (cb_w1 full: compute behind) summed
      tail           the last B compute's h wait end to call end (B phase + sums + output)"""
    calls, unpaired, markers = _calls_per_risc(path)
    order = []
    for b in plan["blocks"]:
        for i in range(b["calls"]):
            order.append((f"{b['arm']}/{b['streams']}/{b['card']}", i, b["nu"][i], b["nv"][i]))
    cores = {(k[0], k[1], k[2]) for k in calls}
    ok = all(len(cs) == len(order) for cs in calls.values()) and unpaired == 0
    role = {}
    for c in cores:
        rd = calls.get(c + ("NCRISC",), [])
        wr = calls.get(c + ("BRISC",), [])
        a = any("x-rd-w1" in x for x in rd)
        own = any("x-wr-out" in x for x in wr)
        role[c] = ("A" if a else "B") + ("o" if own else "")
    table = collections.defaultdict(list)
    count = collections.defaultdict(list)
    derived = collections.defaultdict(lambda: collections.defaultdict(list))
    incomplete = set()
    for i, (key, j, nu, nv) in enumerate(order):
        if j == 0:
            continue
        per = {k: cs[i] for k, cs in calls.items() if i < len(cs)}
        for k, c in per.items():
            r = role[(k[0], k[1], k[2])]
            for z, iv in c.items():
                table[(key, r, k[3], z)].append(_span(iv) / MHZ)
                count[(key, r, k[3], z)].append(len(iv))
        alls = [iv[0] for c in per.values() for z, iv in c.items() if z.endswith("-all")]
        if not alls:
            continue
        t_start, t_end = min(t0 for t0, _ in alls), max(t1 for _, t1 in alls)
        d = derived[key]
        d["wall_us"].append((t_end - t_start) / MHZ)
        d["groups"].append(nu)
        for k, c in per.items():  # every unit's zone present (a full profiler buffer drops zones silently)
            if k[3] == "NCRISC" and (len(c.get("x-rd-w2", [])) != nu
                                     or ("x-rd-w1c" in c and len(c.get("x-rd-w1", [])) != nu)):
                incomplete.add((key, j))
        for tag, z, unit in (("w1", "x-rd-w1c", W1_UNIT * nu), ("w2", "x-rd-w2", W2_UNIT)):
            iv = [x for k, c in per.items() if k[3] == "NCRISC" for x in c.get(z, [])]
            if iv:  # w1: one zone per (A core, column) = nu units
                lo, hi = min(x[0] for x in iv), max(x[1] for x in iv)
                d[f"{tag}_start_us"].append((lo - t_start) / MHZ)
                d[f"{tag}_end_us"].append((hi - t_start) / MHZ)
                d[f"{tag}_gbs"].append(len(iv) * unit / ((hi - lo) / MHZ * 1e3) if hi > lo else 0.0)
        xch = [x[1] for k, c in per.items() if k[3] == "BRISC" for x in c.get("x-wr-xchg", [])]
        if xch:
            d["h_ready_us"].append((max(xch) - t_start) / MHZ)
        hw_end = []
        both, honly = [], []
        for k, c in per.items():
            if k[3] != "TRISC_0" or "x-cp-hw" not in c:
                continue
            core = (k[0], k[1], k[2])
            (h0, h1), = c["x-cp-hw"][:1]
            hw_end.append(h1)
            w2 = calls.get(core + ("NCRISC",), [])
            w2 = w2[i].get("x-rd-w2", []) if i < len(w2) else []
            first = w2[0][1] if w2 else h1
            both.append(max(0, min(h1, first) - h0) / MHZ)
            honly.append(max(0, h1 - max(h0, first)) / MHZ)
        if hw_end:
            d["b_hwait_end_us"].append((max(hw_end) - t_start) / MHZ)
            d["tail_us"].append((t_end - max(hw_end)) / MHZ)
            d["b_wait_both_us"].append(statistics.median(both))
            d["b_wait_h_only_us"].append(statistics.median(honly))
        gaps = []
        for k, c in per.items():
            if k[3] == "NCRISC" and len(c.get("x-rd-w1", [])) > 1:
                iv = sorted(c["x-rd-w1"])
                gaps.append(sum(max(0, b[0] - a_[1]) for a_, b in zip(iv, iv[1:])) / MHZ)
        if gaps:
            d["rd_w1_gaps_us"].append(statistics.median(gaps))
    out = {"unpaired": unpaired, "cores": len(cores), "roles": dict(collections.Counter(role.values())),
           "calls_per_risc": sorted({len(cs) for cs in calls.values()}), "expected_calls": len(order),
           "max_markers_per_risc_call": max(markers.values()) if markers else 0, "marker_limit": MARKERS_PER_RISC,
           "incomplete_calls": sorted(f"{k}#{j}" for k, j in incomplete), "blocks_ok": ok, "zones": {}, "derived": {}}
    out["blocks_ok"] = ok and out["max_markers_per_risc_call"] <= MARKERS_PER_RISC and not incomplete
    for (key, r, risc, z), v in sorted(table.items()):
        v = sorted(v)
        out["zones"].setdefault(key, {}).setdefault(f"{r}/{risc}", {})[z] = {
            "med": round(statistics.median(v), 3), "p90": round(v[int(len(v) * 0.9)], 3),
            "per_call": statistics.median(count[(key, r, risc, z)])}
    for key, d in derived.items():
        out["derived"][key] = {k: round(statistics.median(v), 3) for k, v in d.items()}
    for key in out["derived"]:
        print(key, json.dumps(out["derived"][key]))
    return out


if __name__ == "__main__":
    sys.exit(main())
