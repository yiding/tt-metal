# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N11 item 5b: the per-card LM head [3072, 131072] bf8 -> fp32 logits, current interleaved ttnn.matmul vs
DRAM-sharded plans (tt/dsmm), traced times and bitwise / max differences vs the current program, rows 1..4.
One device (one card's head).

    python models/demos/blackhole/nc95/tools/n11_head_bench.py --out head.json
"""

import argparse
import json
import os
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3])
    ap.add_argument("--plans", nargs="*", default=["32:r1w3", "32:r3w3", "32:p3k4", "48:r1w2", "48:r3w2", "96:r1w1", "96:r3w1",
                                                    "16:r3w6", "16:p3k4"])
    ap.add_argument("--n", type=int, default=131072)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--replays", type=int, default=5)
    a = ap.parse_args()
    mesh = R.open_mesh(1, trace_region_size=64 << 20)
    import ttnn

    from models.demos.blackhole.nc95.tt import dsmm

    ck = R.compute_configs(mesh)["hifi4"]
    k, n = 3072, a.n
    res = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "load": os.getloadavg(), "results": []}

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
        g = torch.Generator().manual_seed(1)
        w = ttnn.from_torch(torch.randn(1, 1, k, n, generator=g) * 0.02, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT,
                            device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for T in a.rows:
            x = ttnn.from_torch(torch.randn(1, 1, T, k, generator=g).to(torch.bfloat16), dtype=ttnn.bfloat16,
                                layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            cur_f = lambda: ttnn.matmul(x, w, dtype=ttnn.float32, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=ck)  # noqa: E731
            cur = ttnn.to_torch(cur_f()).float().reshape(T, -1)[:, :n]
            row = {"rows": T, "plan": "current", "us": timed(cur_f)}
            print("ROW", json.dumps(row), flush=True)
            res["results"].append(row)
            for spec in a.plans:
                c, v = spec.split(":")
                plan = dsmm.Plan(k, n, int(c), v)
                row = {"rows": T, "plan": spec}
                try:
                    wsd = ttnn.to_memory_config(w, plan.weight_memory_config())
                    f = lambda: dsmm.linear(x, wsd, plan, dtype=ttnn.float32, ck=ck)  # noqa: E731
                    out = ttnn.to_torch(f()).float().reshape(T, -1)[:, :n]
                    row["bitwise_vs_current"] = bool(torch.equal(out, cur))
                    row["max_abs_vs_current"] = float((out - cur).abs().max())
                    row["argmax_same"] = bool(torch.equal(out.argmax(-1), cur.argmax(-1)))
                    row["us"] = timed(f)
                    ttnn.deallocate(wsd)
                except Exception as e:  # noqa: BLE001 - a refused program is a result
                    row["error"] = str(e).splitlines()[0][:200]
                print("ROW", json.dumps(row), flush=True)
                res["results"].append(row)
            ttnn.deallocate(x)
    finally:
        R.close_mesh(mesh)
        res["load_end"] = os.getloadavg()
        open(a.out, "w").write(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
