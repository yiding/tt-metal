# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark ``Nc95CpuMoE`` per call against the distinct missed experts M (N37), optionally ABAB against q38fn's
``Qwen38CpuMoE`` on the same box state. Port of q38fn ``cpu/bench.py`` (virtual layers over a few real layers) and
D43 ``kbench.py`` (wake + a device-segment gap before each call).

    python -m models.demos.blackhole.nc95.cpu.bench --json out.json [--q38fn] [--rows 1 3 6 12] [--misses 0 1 2 ...]
    (N38 S4: --layouts device banked --real-layers L25 L30 L57 times the expert cache's banked host images)

- Working set: ``--virtual-layers`` (28, nc95's trunk) layer slots over ``--real-layers`` real device-cache layers,
  each slot its own mapping (own page tables), so consecutive calls read different bytes far beyond the 128 MB L3.
- Rows: real nc95 decode routing from the N14 device dumps (depth-3 verify passes): R = 1 row 0 of a step (plain
  decode), R = 3 rows 0..2 (B=1 depth-2 verify), R = 6 / 12 two / four items' rows 0..2 at the same layer (B=2 / B=4
  lanes). A call at virtual layer v uses dump layer v's routing. The missed experts are M of the call's distinct
  experts, chosen uniformly; their (row, slot) pairs are the miss mask. M > distinct is resampled, else skipped.
- Each call: ``wake()``, spin ``--gap-us`` (the device's segment), then the timed ``routed`` (Python wrapper included,
  as kbench). Per point the nc95 and q38fn engines alternate in blocks (ABAB) over the same pre-drawn calls; q38fn
  gets the same ids / weights / missed experts (its layer mask = the complement, set outside the timed region) and a
  random bf16 hidden [R, 2560].
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import statistics
import time

import torch

from models.demos.blackhole.nc95.cpu.moe import Nc95CpuMoE, default_threads, expert_bytes, layer_files

DUMPS = "/data/q38fn-ws/validation/nc95-n14/dumps"
NC95_CACHE = "/data/models/nc95-cache/caches/n2-1-tp2-575bfb0129ad"
Q38_ROOT = "/data/models/qwen38-cache/caches/bf4-pairs/16734777e25681e34d99f240ec684618b16cc93f71749215832aa6929c3f078a"
NC95_CACHE_BF8 = "/data/models/nc95-cache/caches/n2-1-tp2-378cc21276b4"
Q38_EXPERT_BYTES = 2_764_800


def layout_bits(layout: str) -> int:
    return 8 if layout == "banked8" else 4


def loadavg() -> str:
    return " ".join(open("/proc/loadavg").read().split()[:3])


def stats(us):
    s = sorted(us)
    n = len(s)
    return {"n": n, "median_us": statistics.median(s), "p10_us": s[n // 10], "p90_us": s[(9 * n) // 10],
            "mean_us": sum(s) / n, "min_us": s[0]}


def load_routing(items: int, seed: int):
    """[(ver_ids [S, 3, 28, 10] int16, ver_w [S, 3, 28, 10] fp32)] of ``items`` dump files (rows 0..2 of each step)."""
    files = sorted(glob.glob(os.path.join(DUMPS, "*.pt")))
    random.Random(seed).shuffle(files)
    out = []
    for f in files:
        r = torch.load(f, weights_only=False)
        if r.get("ver_ids") is None or len(r["ver_ids"]) < 8:
            continue
        out.append((r["ver_ids"][:, :3].contiguous(), r["ver_w"][:, :3].float().contiguous()))
        if len(out) >= items:
            break
    return out


def draw_call(rng: random.Random, pool, rows: int, misses: int, layer: int, tries: int = 200):
    """(idx [R, 10] int32, w [R, 10], miss [R, 10] uint8, missed experts) or None."""
    lanes, per = (1, 1) if rows == 1 else (rows // 3, 3)
    for _ in range(tries):
        parts_i, parts_w = [], []
        for it in rng.sample(range(len(pool)), lanes):
            ids, ws = pool[it]
            s = rng.randrange(len(ids))
            parts_i.append(ids[s, :per, layer])
            parts_w.append(ws[s, :per, layer])
        idx = torch.cat(parts_i).to(torch.int32)
        w = torch.cat(parts_w)
        distinct = torch.unique(idx).tolist()
        if len(distinct) < misses:
            continue
        missed = set(rng.sample(distinct, misses))
        miss = torch.tensor([[int(e) in missed for e in row] for row in idx.tolist()], dtype=torch.uint8)
        return idx, w, miss, missed
    return None


def spin(ns):
    end = time.perf_counter_ns() + ns
    while time.perf_counter_ns() < end:
        pass


def nc95_engine(args, threads, layout="unit"):
    real = args.real_layers
    unit_major = layout == "unit"
    if layout in ("banked", "banked8"):  # N38 S4: the expert cache's banked host images (tt/banked_host)
        from models.demos.blackhole.nc95.tt import banked_host as BH

        return Nc95CpuMoE(BH.default_dir(NC95_CACHE_BF8 if layout == "banked8" else NC95_CACHE), layers=range(args.virtual_layers), threads=threads,
                          resolver=lambda v: real[v % len(real)], share_mappings=False, spin_us=args.spin_us,
                          banked=True, bits=layout_bits(layout))
    if unit_major:
        from models.demos.blackhole.nc95.cpu.cpu_cache import cpu_layer_files, default_dir

        resolver = lambda v: cpu_layer_files(default_dir(NC95_CACHE), real[v % len(real)])  # noqa: E731
    else:
        resolver = lambda v: layer_files(NC95_CACHE, real[v % len(real)])  # noqa: E731
    return Nc95CpuMoE(None, layers=range(args.virtual_layers), threads=threads, resolver=resolver,
                      share_mappings=False, spin_us=args.spin_us, unit_major=unit_major)


def q38_engine(args, threads):
    from models.demos.blackhole.qwen38_flash_next.cpu import cache_format
    from models.demos.blackhole.qwen38_flash_next.cpu.moe import Qwen38CpuMoE

    real = {l: cache_format.resolve_layer(Q38_ROOT, l) for l in args.q38_real_layers}
    keys = args.q38_real_layers
    return Qwen38CpuMoE(None, layers=range(args.virtual_layers), threads=threads, spin_us=args.spin_us,
                        resolver=lambda v: real[keys[v % len(keys)]], share_mappings=False)


def time_nc95(cpu, calls, gap_ns, lat):
    out = {}
    times = []
    for v, idx, w, miss, _ in calls:
        R = idx.shape[0]
        o = out.setdefault(R, torch.empty(R, 768))
        cpu.wake()
        spin(gap_ns)
        t0 = time.perf_counter_ns()
        cpu.routed(v, lat[:R], idx, w, miss=miss, out=o)
        times.append((time.perf_counter_ns() - t0) / 1e3)
    return times


def time_q38(cpu, calls, gap_ns, hidden):
    out = {}
    times = []
    for v, idx, w, _, missed in calls:
        R = idx.shape[0]
        o = out.setdefault(R, torch.empty(R, 2560))
        cpu.set_layer_mask(v, [e for e in range(512) if e not in missed])
        cpu.wake()
        spin(gap_ns)
        t0 = time.perf_counter_ns()
        cpu.routed(v, hidden[:R], idx, w, out=o)
        times.append((time.perf_counter_ns() - t0) / 1e3)
    return times


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", type=int, nargs="+", default=[1, 3, 6, 12])
    p.add_argument("--misses", type=int, nargs="+", default=[0, 1, 2, 3, 4, 6, 8, 12, 16, 20, 30, 40, 60])
    p.add_argument("--calls", type=int, default=100, help="calls per block (ABAB: 2 blocks per engine)")
    p.add_argument("--blocks", type=int, default=2)
    p.add_argument("--gap-us", type=float, default=100.0)
    p.add_argument("--spin-us", type=float, default=1000.0)
    p.add_argument("--threads", type=int, default=None, help="default: default_threads() under this affinity")
    p.add_argument("--virtual-layers", type=int, default=28)
    p.add_argument("--real-layers", nargs="+", default=["L5", "L30", "L57"])
    p.add_argument("--q38-real-layers", type=int, nargs="+", default=[0, 20, 40])
    p.add_argument("--q38fn", action="store_true", help="ABAB against q38fn's Qwen38CpuMoE")
    p.add_argument("--layouts", nargs="+", default=["unit"], choices=["unit", "device", "banked", "banked8"],
                   help="nc95 weight layouts to time: unit = the CPU cache (cpu_cache.py), device = the device cache, "
                        "banked = the expert cache's banked host images (N38 S4; built layers only), banked8 = the same with "
                        "bf8 experts")
    p.add_argument("--items", type=int, default=40)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--units", type=int, nargs=5, default=None, help="nc95 set_units (fine_max fw1 fw2 cw1 cw2)")
    p.add_argument("--prefetch", type=int, default=None, help="nc95 software prefetch distance (4-tile runs)")
    p.add_argument("--spans", type=int, nargs=2, default=None, help="nc95 set_spans (w1 w2)")
    p.add_argument("--widths", action="store_true", help="unit width sweep instead of the M sweep")
    p.add_argument("--configs", default=None,
                   help="width sweep configs 'fmax,fw1,fw2,cw1,cw2,s1,s2;...' (default: coarse widths x spans 2,6)")
    p.add_argument("--json", default=None)
    args = p.parse_args()

    threads = args.threads or default_threads()
    meta = {"load_before": loadavg(), "affinity": sorted(os.sched_getaffinity(0)), "threads": threads,
            "args": vars(args), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    print(json.dumps({k: v for k, v in meta.items() if k != "affinity"}), flush=True)
    pool = load_routing(args.items, args.seed)
    rng = random.Random(args.seed)
    g = torch.Generator().manual_seed(args.seed)
    lat = torch.randn(128, 768, generator=g).to(torch.bfloat16)
    hidden = torch.randn(128, 2560, generator=g).to(torch.bfloat16)
    gap = int(args.gap_us * 1e3)

    t0 = time.time()
    engines = {f"nc95_{lay}": nc95_engine(args, threads, lay) for lay in args.layouts}
    nc = next(iter(engines.values()))
    q38 = q38_engine(args, threads) if args.q38fn else None
    meta["setup_s"] = round(time.time() - t0, 1)
    if args.units:
        nc.set_units(*args.units)  # process-wide knobs
    if args.spans:
        nc.set_spans(*args.spans)
    if args.prefetch is not None:
        nc.set_prefetch(args.prefetch)

    def calls_for(R, M, n):
        out = []
        for i in range(n):
            v = rng.randrange(args.virtual_layers)
            c = draw_call(rng, pool, R, M, v)
            if c is None:
                return None
            out.append((v, *c))
        return out

    results = {}
    if args.widths:
        if args.configs:
            configs = [tuple(int(v) for v in c.split(",")) for c in args.configs.split(";")]
        else:
            configs = [(0, 1, 1, w1, w2, 2, 6) for w1 in (1, 2, 4, 8) for w2 in (1, 2, 3, 6)]
        for R in args.rows:
            for M in args.misses:
                calls = calls_for(R, M, args.calls)
                if calls is None:
                    continue
                time_nc95(nc, calls[:10], gap, lat)  # warm (first --layouts engine)
                row = {}
                for b in range(args.blocks):
                    for cfg in configs:
                        nc.set_units(*cfg[:5])
                        nc.set_spans(*cfg[5:7])
                        row.setdefault(",".join(map(str, cfg)), []).extend(time_nc95(nc, calls, gap, lat))
                res = {k: round(statistics.median(v), 1) for k, v in row.items()}
                best = min(res, key=res.get)
                results[f"R{R}_M{M}"] = {"median_us": res, "best": best, "load": loadavg()}
                print(f"R{R:2d} M{M:2d} best {best} {res[best]:.1f} us | " +
                      " | ".join(f"{k}: {v:.0f}" for k, v in res.items()) + f" | load {loadavg()}", flush=True)
    else:
        for R in args.rows:
            for M in args.misses:
                calls = calls_for(R, M, args.calls)
                if calls is None:
                    print(f"R{R} M{M}: infeasible (distinct experts < M)", flush=True)
                    continue
                for e in engines.values():
                    time_nc95(e, calls[:10], gap, lat)
                if q38 is not None:
                    time_q38(q38, calls[:10], gap, hidden)
                t = {k: [] for k in engines}
                b = []
                for _ in range(args.blocks):  # ABAB(C): every engine once per block, same calls
                    for k, e in engines.items():
                        t[k] += time_nc95(e, calls, gap, lat)
                    if q38 is not None:
                        b += time_q38(q38, calls, gap, hidden)
                pairs = sum(int(c[3].sum()) for c in calls) / len(calls)
                r = {"pairs": pairs, "load": loadavg()}
                line = f"R{R:2d} M{M:2d} pairs {pairs:5.1f}"
                for k in engines:
                    r[k] = stats(t[k])
                    line += f" | {k} med {r[k]['median_us']:7.1f} p90 {r[k]['p90_us']:7.1f}"
                    if M:
                        r[k]["GBps"] = M * 2 * expert_bytes(layout_bits(k.removeprefix("nc95_"))) / (r[k]["median_us"] * 1e3)
                        line += f" ({r[k]['GBps']:5.1f} GB/s)"
                if q38 is not None:
                    r["q38fn"] = stats(b)
                    line += f" | q38fn med {r['q38fn']['median_us']:7.1f} p90 {r['q38fn']['p90_us']:7.1f}"
                    for k in engines:
                        r[f"ratio_{k}"] = r[k]["median_us"] / r["q38fn"]["median_us"]
                        line += f" | {k}/q38 {r[f'ratio_{k}']:.2f}"
                results[f"R{R}_M{M}"] = r
                print(line + f" | load {r['load']}", flush=True)
    meta["load_after"] = loadavg()
    meta["wall_s"] = round(time.time() - t0, 1)
    print(json.dumps({"load_after": meta["load_after"], "wall_s": meta["wall_s"]}), flush=True)
    for e in engines.values():
        e.close()
    if q38 is not None:
        q38.close()
    if args.json:
        json.dump({"meta": meta, "results": results}, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
