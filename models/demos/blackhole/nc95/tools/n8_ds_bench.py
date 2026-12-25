# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N8 item 2: nc95's dense decode linears, current interleaved program vs DRAM-sharded variants at nc95's own
compute config (HiFi4, fp32 DEST, packer L1 acc), one device, trace-timed. Times the matmul alone ("mm_us") and the
whole chain the model runs (x DRAM -> L1 shard -> matmul -> DRAM, "chain_us"); output vs the current program
(bitwise / max abs) and vs a host fp32 product of the packed weight.

    python models/demos/blackhole/nc95/tools/n8_ds_bench.py --out ds.json [--shapes gdp_qkvz ...] [--variants r3w12 p3k4]
"""

import argparse
import json
import math
import os
import time

import torch

from models.demos.blackhole.nc95.tools.n6c_linear_table import SHAPES
from models.demos.blackhole.nc95.tt import runtime as R

TILE = 32


def variants(k, n, cores, dt_bytes, budget=900 * 1024):
    shard = k // TILE // cores
    ws = sorted({w for w in range(1, shard + 1) if shard % w == 0} | {shard * m for m in (2, 3, 4) if cores % m == 0})
    out = []
    for r in (1, 2, 3):
        bank = math.ceil(math.ceil(n / TILE) / (8 * r)) * r
        for w in ws:
            if w <= 12 and (bank // r) * w * 3 * dt_bytes <= budget:
                out.append(f"r{r}w{w}")
    for c in (2, 3):
        for kb in (4, 8):
            if (k // TILE) % kb == 0:
                out.append(f"p{c}k{kb}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--shapes", nargs="*")
    ap.add_argument("--variants", nargs="*")
    ap.add_argument("--rows", type=int, default=1)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--replays", type=int, default=5)
    ap.add_argument("--no-time", action="store_true")
    a = ap.parse_args()
    mesh = R.open_mesh(1, trace_region_size=64 << 20)
    import ttnn

    from models.demos.blackhole.nc95.tt import dsmm

    ck = R.compute_configs(mesh)["hifi4"]
    res = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "load": os.getloadavg(), "rows": a.rows, "results": []}

    def timed(fn):
        ttnn.deallocate(fn())
        ttnn.synchronize_device(mesh)
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        for _ in range(a.reps):
            ttnn.deallocate(fn())
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        t0 = time.perf_counter()
        for _ in range(a.replays):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        ttnn.release_trace(mesh, tid)
        return round((time.perf_counter() - t0) / (a.reps * a.replays) * 1e6, 2)

    def host(t, n):
        return ttnn.to_torch(t).float().reshape(-1, int(tuple(t.shape)[-1]))[: a.rows, :n]

    try:
        for name, k, n, dt, od, cores, calls, site in SHAPES:
            if name.startswith("head") or (a.shapes and name not in a.shapes):
                continue
            g = torch.Generator().manual_seed(len(name))
            wd, odt = getattr(ttnn, dt), getattr(ttnn, od)
            wh = torch.randn(1, 1, k, n, generator=g) * 0.02
            w = ttnn.from_torch(wh, dtype=wd, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            x = ttnn.from_torch(torch.randn(1, 1, a.rows, k, generator=g).to(torch.bfloat16), dtype=ttnn.bfloat16,
                                layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ref = ttnn.to_torch(x).float().reshape(a.rows, k) @ ttnn.to_torch(w).float().reshape(k, n)
            cur = host(ttnn.matmul(x, w, dtype=odt, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=ck), n)
            base = {"name": name, "k": k, "n": n, "dtype": dt, "calls": calls, "cores": cores}
            row = dict(base, variant="current", max_abs_vs_fp32=float((cur - ref).abs().max()))
            if not a.no_time:
                row["chain_us"] = row["mm_us"] = timed(lambda: ttnn.matmul(x, w, dtype=odt, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                                                          compute_kernel_config=ck))
            print("ROW", json.dumps(row), flush=True)
            res["results"].append(row)
            weights = {}
            for v in a.variants or variants(k, n, cores, 2048 if dt == "bfloat16" else 1088):
                plan = dsmm.Plan(k, n, cores, v)
                row = dict(base, variant=v)
                try:
                    if plan.bank_tiles not in weights:
                        weights[plan.bank_tiles] = ttnn.to_memory_config(w, plan.weight_memory_config())
                    wsd = weights[plan.bank_tiles]
                    out = host(dsmm.linear(x, wsd, plan, dtype=odt, ck=ck), n)
                    row["bitwise_vs_current"] = bool(torch.equal(out, cur))
                    row["max_abs_vs_current"] = float((out - cur).abs().max())
                    row["max_abs_vs_fp32"] = float((out - ref).abs().max())
                    if not a.no_time:
                        xs = dsmm.shard_x(x, plan)
                        row["mm_us"] = timed(lambda: ttnn.matmul(xs, wsd, program_config=plan.program_config(),
                                                                 memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                                                                 dtype=odt, compute_kernel_config=ck))
                        ttnn.deallocate(xs)
                        row["chain_us"] = timed(lambda: dsmm.linear(x, wsd, plan, dtype=odt, ck=ck))
                except Exception as e:  # noqa: BLE001 - a refused program is a result
                    row["error"] = str(e).splitlines()[0][:200]
                print("ROW", json.dumps(row), flush=True)
                res["results"].append(row)
            for t in list(weights.values()) + [w, x]:
                ttnn.deallocate(t)
    finally:
        R.close_mesh(mesh)
        res["load_end"] = os.getloadavg()
        open(a.out, "w").write(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
