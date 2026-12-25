# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N6c item-2 prep: the per-card dense linears of one B=1 nc95 decode step (TP2), their weight bytes, and timings.

    python tools/n6c_linear_table.py shapes --out shapes.json     # shape file for q38fn tools/qwen38_decode_matmul_bench
    python tools/n6c_linear_table.py table                        # analytic table (bytes, time at --gbps)
    python tools/n6c_linear_table.py time --out cur.json          # one chip: nc95's current interleaved linear
        (Ops.linear: DRAM interleaved weight, auto program, hifi4) and the two conversions a DRAM-sharded linear adds
        (activation DRAM -> L1 width shard, output L1 shard -> DRAM), trace-timed per shape
    python tools/n6c_linear_table.py merge --cur cur.json --ds ds.json   # per shape: current vs best DS variant

The DRAM-sharded variants come from q38fn's bench (read-only use): qwen38_decode_matmul_bench --shape-file shapes.json.
"""

import argparse
import json
import math
import os
import time

BANKS, TILE = 8, 32
BYTES = {"bfloat8_b": 1088 / 1024, "bfloat16": 2.0, "bfloat4_b": 576 / 1024}

# name, K, N (per card), weight dtype, out dtype, DS activation cores, calls per B=1 step (32 GDP, 8 DSA, 28 MoE,
# 4 dense FFN layers), site
SHAPES = [
    ("gdp_qkvz", 3072, 9216, "bfloat8_b", "bfloat16", 8, 32, "gdp: x @ [q|k|v|z] (col)"),
    ("gdp_db", 3072, 64, "bfloat16", "bfloat16", 8, 32, "gdp: decay|beta (col, 48 used)"),
    ("gdp_wo", 768, 3072, "bfloat8_b", "float32", 8, 32, "gdp: out (row)"),
    ("dsa_qkv", 3072, 2688, "bfloat8_b", "bfloat16", 8, 8, "dsa: q (col) | k | v | idx k (rep)"),
    ("dsa_iwq", 3072, 512, "bfloat8_b", "bfloat16", 8, 8, "dsa: indexer q (rep)"),
    ("dsa_iwp", 3072, 32, "bfloat16", "bfloat16", 8, 8, "dsa: indexer weights (rep, 4 used)"),
    ("dsa_wo", 2048, 3072, "bfloat8_b", "float32", 8, 8, "dsa: out (row)"),
    ("moe_gate", 3072, 512, "bfloat16", "float32", 8, 28, "moe: router gate (rep, fp32 out)"),
    ("moe_down", 3072, 768, "bfloat8_b", "bfloat16", 8, 28, "moe: latent down (rep)"),
    ("moe_up", 768, 3072, "bfloat8_b", "float32", 8, 28, "moe: latent up (rep)"),
    ("moe_sw1", 3072, 2048, "bfloat8_b", "bfloat16", 8, 28, "moe: shared w1 (col)"),
    ("moe_sw2", 2048, 3072, "bfloat8_b", "float32", 8, 28, "moe: shared w2 (row)"),
    ("ffn_w1", 3072, 6144, "bfloat8_b", "bfloat16", 8, 4, "dense ffn w1 (col)"),
    ("ffn_w2", 6144, 3072, "bfloat8_b", "float32", 16, 4, "dense ffn w2 (row)"),
    ("head_8192", 3072, 8192, "bfloat8_b", "float32", 32, 16, "head chunk (16 x 8192 = 131072 per card)"),
]


def weight_mb(k, n, dt):
    return k * math.ceil(n / TILE) * TILE * BYTES[dt] / 1e6


def cmd_shapes(a):
    rows = [{"name": s[0], "k": s[1], "n": s[2], "dtype": s[3], "out_dtype": s[4], "cores": s[5], "per_step": s[6]}
            for s in SHAPES]
    open(a.out, "w").write(json.dumps(rows, indent=1) + "\n")
    print(a.out)


def cmd_table(a):
    tot_mb = tot_calls = 0
    print(f"{'name':10} {'K':>5} {'N':>6} {'dtype':9} {'out':8} {'calls':>5} {'MB/call':>8} {'MB/step':>8} "
          f"{'us@' + str(a.gbps):>8} {'ms/step':>8}  site")
    for name, k, n, dt, od, cores, calls, site in SHAPES:
        mb = weight_mb(k, n, dt)
        us = mb / a.gbps * 1e3
        tot_mb += mb * calls
        tot_calls += calls
        print(f"{name:10} {k:5} {n:6} {dt:9} {od:8} {calls:5} {mb:8.2f} {mb * calls:8.1f} {us:8.1f} {us * calls / 1e3:8.3f}  {site}")
    print(f"total: {tot_calls} calls, {tot_mb:.0f} MB/step, {tot_mb / a.gbps:.2f} ms/step at {a.gbps} GB/s")


def cmd_time(a):
    import torch
    import ttnn

    from models.demos.blackhole.nc95.tt import runtime as R

    mesh = R.open_mesh(1, trace_region_size=64 << 20)  # before the q38fn bench import (it defaults QWEN38_TP to 2)
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_decode_matmul_bench as qb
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

    try:
        for name, k, n, dt, od, cores, calls, site in SHAPES:
            if a.shapes and name not in a.shapes:
                continue
            g = torch.Generator().manual_seed(len(name))
            w = ttnn.from_torch(torch.randn(1, 1, k, n, generator=g) * 0.02, dtype=getattr(ttnn, dt), layout=ttnn.TILE_LAYOUT,
                                device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            x = ttnn.from_torch(torch.randn(1, 1, a.rows, k, generator=g).to(torch.bfloat16), dtype=ttnn.bfloat16,
                                layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            odt = getattr(ttnn, od)
            row = {"name": name, "k": k, "n": n, "dtype": dt, "calls": calls, "mb": round(weight_mb(k, n, dt), 3)}
            row["cur_us"] = timed(lambda: ttnn.matmul(x, w, dtype=odt, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=ck))
            row["cur_gbps"] = round(row["mb"] / row["cur_us"] * 1e3, 1)
            shp = qb.Shape(name, k, n, getattr(ttnn, dt), cores, odt, calls)
            amc = qb.activation_memory_config(shp)
            row["to_shard_us"] = timed(lambda: ttnn.to_memory_config(x, amc))
            npad = math.ceil(n / (TILE * cores)) * TILE * cores
            ys = ttnn.to_memory_config(ttnn.from_torch(torch.zeros(1, 1, a.rows, npad), dtype=odt, layout=ttnn.TILE_LAYOUT,
                                                       device=mesh), ttnn.create_sharded_memory_config(
                (TILE, npad // cores), qb.activation_memory_config(qb.Shape(name, npad, n, None, cores, None, 0)).shard_spec.grid,
                ttnn.ShardStrategy.WIDTH, ttnn.ShardOrientation.ROW_MAJOR, use_height_and_width_as_shard_shape=True))
            row["to_dram_us"] = timed(lambda: ttnn.to_memory_config(ys, ttnn.DRAM_MEMORY_CONFIG))
            print("ROW", json.dumps(row), flush=True)
            res["results"].append(row)
            for t in (w, x, ys):
                ttnn.deallocate(t)
    finally:
        R.close_mesh(mesh)
        res["load_end"] = os.getloadavg()
        if a.out:
            open(a.out, "w").write(json.dumps(res, indent=1) + "\n")


def cmd_merge(a):
    cur = {r["name"]: r for r in json.load(open(a.cur))["results"]}
    ds = {}
    for r in json.load(open(a.ds))["results"]:
        if "us" in r and not r.get("error"):
            if r["shape"] not in ds or r["us"] < ds[r["shape"]]["us"]:
                ds[r["shape"]] = r
    tot_cur = tot_new = 0.0
    print(f"{'name':10} {'calls':>5} {'MB':>6} {'cur us':>7} {'GB/s':>6} {'DS best':>10} {'us':>6} {'GB/s':>6} {'+conv':>6} "
          f"{'saved ms/step':>13}")
    for name, k, n, dt, od, cores, calls, site in SHAPES:
        c, d = cur.get(name), ds.get(name)
        if not c:
            continue
        conv = c["to_shard_us"] + c["to_dram_us"]
        new = min(c["cur_us"], d["us"] + conv) if d else c["cur_us"]
        tot_cur += c["cur_us"] * calls
        tot_new += new * calls
        print(f"{name:10} {calls:5} {c['mb']:6.2f} {c['cur_us']:7.1f} {c['cur_gbps']:6.0f} "
              f"{(d['variant'] if d else '-'):>10} {(d['us'] if d else 0):6.1f} {(d['gbps'] if d else 0):6.0f} {conv:6.1f} "
              f"{(c['cur_us'] - new) * calls / 1e3:13.3f}")
    print(f"total: current {tot_cur / 1e3:.2f} ms/step, best (DS + conversions where faster) {tot_new / 1e3:.2f} ms/step")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("shapes")
    p.add_argument("--out", required=True)
    p = sp.add_parser("table")
    p.add_argument("--gbps", type=float, default=450.0)
    p = sp.add_parser("time")
    p.add_argument("--out")
    p.add_argument("--shapes", nargs="*")
    p.add_argument("--rows", type=int, default=1)
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--replays", type=int, default=5)
    p = sp.add_parser("merge")
    p.add_argument("--cur", required=True)
    p.add_argument("--ds", required=True)
    a = ap.parse_args()
    {"shapes": cmd_shapes, "table": cmd_table, "time": cmd_time, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    main()
