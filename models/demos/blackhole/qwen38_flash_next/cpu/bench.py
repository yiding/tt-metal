# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Benchmark ``Qwen38CpuMoE`` on real BF4 group shards.

    python -m models.demos.blackhole.qwen38_flash_next.cpu.bench            # the note's full benchmark (~2 min)

``--layers`` real layers stand in for ``--virtual-layers`` (48) distinct ones: virtual layer v reads real layer
``layers[v % n]`` through its own mapping (own page-table entries, as distinct files would), and each call routes to
10 uniformly random experts, so consecutive layers hit different bytes and the per-token working set (480 experts,
1.33 GB) is far beyond the 128 MB L3. Sections:

- token: one decode token = ``routed`` on all virtual layers with R=1 (the plan's 48 x top-10 target);
- per-call R = 1 / 5 / 32 (R = 5 rows share 5 of their 10 experts, MTP-verify-like);
- overhead: the Python wrapper alone (R = 0) and a cache-hot R = 1 call (same experts every time);
- interference: a torch op on torch's own intra-op threads right before every call, and sleeping workers;
- rows sweep (``--rows-sweep``, default 1 5 32 128): per-call time at prefill-like row counts, routed either by a
  captured routing (``--routing-capture``: the expert-balance tool's ``captures/*.pt``, ``idx [48, S, 10]``; windows of
  consecutive rows of a random layer) or by a skewed synthetic one (per-call lognormal expert popularity, sigma 2:
  ~36 / 120 / 230 distinct experts at 5 / 32 / 128 rows, close to real routing's ~30 / 110 / 245).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import torch

from models.demos.blackhole.qwen38_flash_next.cpu import cache_format
from models.demos.blackhole.qwen38_flash_next.cpu.moe import Qwen38CpuMoE

EXPERT_BYTES = 2_764_800


def _routing(generator, rows, shared=0):
    first = torch.randperm(512, generator=generator)[:10]
    out = [first]
    for _ in range(rows - 1):
        rest = torch.randperm(512, generator=generator)
        rest = rest[~torch.isin(rest, first[:shared])][: 10 - shared]
        out.append(torch.cat([first[:shared], rest]))
    scores = torch.rand(rows, 10, generator=generator) + 0.05
    return torch.stack(out).to(torch.int32), (scores / scores.sum(1, keepdim=True)).float()


def _loadavg() -> str:
    return " ".join(open("/proc/loadavg").read().split()[:3])


def _busy(seconds: float = 1.0) -> float:
    """Fraction of all CPUs busy (any process) over ``seconds``, from /proc/stat."""

    def snap():
        v = list(map(int, open("/proc/stat").readline().split()[1:]))
        return sum(v), v[3] + v[4]

    t0, i0 = snap()
    time.sleep(seconds)
    t1, i1 = snap()
    return 1 - (i1 - i0) / max(1, t1 - t0)


def _stats(samples_s):
    samples = sorted(samples_s)
    return {
        "median_us": statistics.median(samples) * 1e6,
        "p10_us": samples[len(samples) // 10] * 1e6,
        "p90_us": samples[(9 * len(samples)) // 10] * 1e6,
        "min_us": samples[0] * 1e6,
    }


def bench_engine(cpu: Qwen38CpuMoE, virtual: int, args) -> dict:
    g = torch.Generator().manual_seed(1)
    hidden1 = torch.randn(1, 2560).to(torch.bfloat16)
    out1 = torch.empty(1, 2560)
    result = {"threads": cpu.threads}

    # one decode token over all virtual layers
    plans = [[_routing(g, 1) for _ in range(virtual)] for _ in range(args.tokens + 3)]
    token_times = []
    for t, plan in enumerate(plans):
        t0 = time.perf_counter()
        for layer, (idx, sc) in enumerate(plan):
            cpu.routed(layer, hidden1, idx, sc, out=out1)
        if t >= 3:
            token_times.append(time.perf_counter() - t0)
    tok = _stats(token_times)
    tok["GBps"] = virtual * 10 * EXPERT_BYTES / (tok["median_us"] * 1e-6) / 1e9
    result["token"] = tok

    # per call, R = 1 / 5 / 32
    for rows, shared in ((1, 0), (5, 5), (32, 0)):
        hidden = torch.randn(rows, 2560).to(torch.bfloat16)
        out = torch.empty(rows, 2560)
        times, experts = [], []
        for i in range(args.calls):
            idx, sc = _routing(g, rows, shared)
            layer = i % virtual
            t0 = time.perf_counter()
            cpu.routed(layer, hidden, idx, sc, out=out)
            times.append(time.perf_counter() - t0)
            experts.append(int(idx.unique().numel()))
        st = _stats(times)
        st["distinct_experts"] = statistics.mean(experts)
        st["GBps"] = st["distinct_experts"] * EXPERT_BYTES / (st["median_us"] * 1e-6) / 1e9
        result[f"R{rows}"] = st

    # overheads
    idx, sc = _routing(g, 1)
    empty = torch.empty(0, 2560)
    times = []
    for _ in range(2000):
        t0 = time.perf_counter()
        cpu.routed(0, hidden1[:0], idx[:0], sc[:0], out=empty)
        times.append(time.perf_counter() - t0)
    result["wrapper_R0"] = _stats(times)
    times = []
    for _ in range(500):
        t0 = time.perf_counter()
        cpu.routed(0, hidden1, idx, sc, out=out1)
        times.append(time.perf_counter() - t0)
    result["hot_R1"] = _stats(times)
    return result


def _skewed_routing(generator, rows, sigma=2.0):
    weights = torch.exp(torch.randn(512, generator=generator) * sigma)
    idx = torch.stack([torch.multinomial(weights, 10, replacement=False, generator=generator) for _ in range(rows)])
    scores = torch.rand(rows, 10, generator=generator) + 0.05
    return idx.to(torch.int32), (scores / scores.sum(1, keepdim=True)).float()


def bench_rows(cpu: Qwen38CpuMoE, virtual: int, args) -> dict:
    """Per-call time at the ``--rows-sweep`` row counts (bf16 hidden), GB/s over the distinct experts' bytes."""

    g = torch.Generator().manual_seed(3)
    capture = torch.load(args.routing_capture)["idx"] if args.routing_capture else None
    result = {}
    for rows in args.rows_sweep:
        hidden = torch.randn(rows, 2560).to(torch.bfloat16)
        out = torch.empty(rows, 2560)
        calls = max(20, min(args.calls, 4000 // rows))
        times, experts = [], []
        for i in range(calls + 3):
            if capture is not None:
                layer = int(torch.randint(0, capture.shape[0], (1,), generator=g))
                start = int(torch.randint(0, capture.shape[1] // rows, (1,), generator=g)) * rows
                idx = capture[layer, start : start + rows].to(torch.int32)
                sc = torch.rand(rows, 10, generator=g) + 0.05
                sc = (sc / sc.sum(1, keepdim=True)).float()
            else:
                idx, sc = _skewed_routing(g, rows)
            t0 = time.perf_counter()
            cpu.routed(i % virtual, hidden, idx, sc, out=out)
            if i >= 3:
                times.append(time.perf_counter() - t0)
                experts.append(int(idx.unique().numel()))
        st = _stats(times)
        st["distinct_experts"] = statistics.mean(experts)
        st["GBps"] = st["distinct_experts"] * EXPERT_BYTES / (st["median_us"] * 1e-6) / 1e9
        st["TFLOPs"] = rows * 10 * 3 * 2560 * 640 * 2 / (st["median_us"] * 1e-6) / 1e12
        result[f"R{rows}"] = st
    return result


def bench_interference(cpu: Qwen38CpuMoE, virtual: int, args) -> dict:
    """Per-call R=1 time when a torch op ran on torch's intra-op threads just before, and with sleeping workers."""

    g = torch.Generator().manual_seed(2)
    hidden1 = torch.randn(1, 2560).to(torch.bfloat16)
    out1 = torch.empty(1, 2560)
    a = torch.randn(1024, 1024)
    result = {}
    for torch_threads in args.torch_threads:
        torch.set_num_threads(torch_threads)
        times = []
        for i in range(args.calls):
            idx, sc = _routing(g, 1)
            torch.mm(a, a)
            t0 = time.perf_counter()
            cpu.routed(i % virtual, hidden1, idx, sc, out=out1)
            times.append(time.perf_counter() - t0)
        result[f"after_torch_mm_{torch_threads}t"] = _stats(times)
    # sleeping workers: spin 0, then wake() ahead of the call
    for label, spin_us, wake in (("asleep", 0.0, False), ("asleep_wake_200us_ahead", 300.0, True)):
        cpu.set_spin_us(spin_us)
        times = []
        for i in range(args.calls // 2):
            idx, sc = _routing(g, 1)
            time.sleep(0.002)
            if wake:
                cpu.wake()
                t_wake = time.perf_counter()
                while time.perf_counter() - t_wake < 200e-6:
                    pass
            t0 = time.perf_counter()
            cpu.routed(i % virtual, hidden1, idx, sc, out=out1)
            times.append(time.perf_counter() - t0)
        result[label] = _stats(times)
    cpu.set_spin_us(args.spin_us)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-root", default="/data/models/qwen38-cache/t5-fixtures")
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 47])
    parser.add_argument("--virtual-layers", type=int, default=48)
    parser.add_argument("--threads", type=int, nargs="+", default=[8, 16, 20, 24, 32, 40, 44, 46])
    parser.add_argument("--tokens", type=int, default=30)
    parser.add_argument("--calls", type=int, default=200)
    parser.add_argument("--spin-us", type=float, default=1000.0)
    parser.add_argument("--pin", action="store_true", help="pin workers (default: unpinned)")
    parser.add_argument("--prefetch", type=int, default=None, help="software prefetch distance in tile rows")
    parser.add_argument("--order", type=int, default=None, help="unit order: 0 largest first, 1 expert-major")
    parser.add_argument("--no-interference", action="store_true", help="skip the torch/sleep interference runs")
    parser.add_argument("--torch-threads", type=int, nargs="+", default=[24, 8])
    parser.add_argument("--rows-sweep", type=int, nargs="*", default=[1, 5, 32, 128])
    parser.add_argument("--routing-capture", default=None, help="captured routing (.pt with idx [48, S, 10])")
    parser.add_argument("--only-rows", action="store_true", help="only the rows sweep")
    parser.add_argument("--json", default=None)
    args = parser.parse_args()

    print(
        f"loadavg before: {_loadavg()} busy {_busy():.0%} | OMP_WAIT_POLICY={os.environ.get('OMP_WAIT_POLICY')} "
        f"torch threads {torch.get_num_threads()}",
        flush=True,
    )
    real = {layer: cache_format.resolve_layer(args.cache_root, layer) for layer in args.layers}
    resolver = lambda v: real[args.layers[v % len(args.layers)]]  # noqa: E731
    results = []
    for threads in args.threads:
        with Qwen38CpuMoE(
            None,
            layers=range(args.virtual_layers),
            threads=threads,
            pin=args.pin,
            spin_us=args.spin_us,
            resolver=resolver,
            share_mappings=False,
        ) as cpu:
            if args.prefetch is not None:
                cpu.set_prefetch(args.prefetch)
            if args.order is not None:
                cpu.set_order(args.order)
            r = {"threads": cpu.threads} if args.only_rows else bench_engine(cpu, args.virtual_layers, args)
            if args.rows_sweep:
                r["rows"] = bench_rows(cpu, args.virtual_layers, args)
            if not args.no_interference and not args.only_rows:
                r["interference"] = bench_interference(cpu, args.virtual_layers, args)
        r["pin"] = args.pin
        r["prefetch"] = args.prefetch
        r["order"] = args.order
        results.append(r)
        if args.rows_sweep:
            print(
                f"threads={threads:2d} rows sweep: "
                + " | ".join(
                    f"R{k[1:]} {v['median_us'] / 1e3:.3f} ms ({v['distinct_experts']:.0f} exp, {v['GBps']:.0f} GB/s, "
                    f"{v['TFLOPs']:.2f} TFLOP/s)"
                    for k, v in r["rows"].items()
                ),
                flush=True,
            )
        if args.only_rows:
            continue
        tok = r["token"]
        print(
            f"threads={threads:2d} token {tok['median_us'] / 1e3:6.2f} ms (p10 {tok['p10_us'] / 1e3:.2f}, "
            f"p90 {tok['p90_us'] / 1e3:.2f}) {tok['GBps']:5.1f} GB/s | R1 {r['R1']['median_us']:6.1f} us | "
            f"R5 {r['R5']['median_us']:6.1f} us ({r['R5']['distinct_experts']:.0f} exp) | "
            f"R32 {r['R32']['median_us']:7.1f} us ({r['R32']['distinct_experts']:.0f} exp, {r['R32']['GBps']:.0f} GB/s) | "
            f"wrapper {r['wrapper_R0']['median_us']:.1f} us | hot R1 {r['hot_R1']['median_us']:.1f} us",
            flush=True,
        )
        if not args.no_interference:
            print("   interference:", {k: round(v["median_us"], 1) for k, v in r["interference"].items()}, flush=True)
    print(f"loadavg after: {_loadavg()} busy {_busy():.0%}", flush=True)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
