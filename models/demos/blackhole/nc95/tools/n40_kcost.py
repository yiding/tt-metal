# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N40 kernel cost: device time per moe_route call (profiler off) for the single-core form and the multi-core form
at each core count, dense weights on / off, at each row count: wall time of a captured trace of --n back-to-back
calls / n (n17_kcost's method). Cores 1 = run_single.

    python models/demos/blackhole/nc95/tools/n40_kcost.py --rows 1 3 6 --cores 1 4 8 16 --out kcost.json
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3, 6, 16])
    ap.add_argument("--cores", type=int, nargs="*", default=[1, 4, 8, 16])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1, trace_region_size=64 << 20)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import moe_route as MR

    g = torch.Generator().manual_seed(3)
    E, k, EA = 256, 10, 512
    res = {"args": vars(a), "us": {}}
    try:
        bias = MR.replicate_rows(torch.randn(EA, generator=g) * 0.1, mesh)
        off = MR.card_offsets(mesh, 1, E)
        for T in a.rows:
            lg = ttnn.from_torch(torch.randn(1, 1, T, EA, generator=g), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                 device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            for C in a.cores:
                for dense in ((True,) if C == 1 else (False, True)):
                    def f():
                        if C == 1:
                            return MR.run_single(lg, bias, off, k=k, e_local=E, scale=2.5)
                        return MR.run_mc(lg, bias, off, k=k, e_local=E, scale=2.5, dense=dense, C=C)

                    f()  # compile
                    ttnn.synchronize_device(mesh)
                    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                    outs = [f() for _ in range(a.n)]
                    ttnn.end_trace_capture(mesh, tid, cq_id=0)
                    ts = []
                    for _ in range(a.reps):
                        ttnn.synchronize_device(mesh)
                        t0 = time.perf_counter()
                        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                        ts.append((time.perf_counter() - t0) / a.n * 1e6)
                    ttnn.release_trace(mesh, tid)
                    del outs
                    us = sorted(ts)[len(ts) // 2]
                    key = f"c{C}{'d' if dense and C > 1 else ''}/{T}"
                    res["us"][key] = {"median": us, "all": ts}
                    print(f"cores {C} dense {int(dense)} rows {T}: {us:.2f} us/call (min {min(ts):.2f})", flush=True)
            ttnn.deallocate(lg)
    finally:
        R.close_mesh(mesh)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
