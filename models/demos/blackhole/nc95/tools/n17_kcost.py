# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N17 kernel cost: device time per call of moe_route.run, resid.norm (D = 768) and ln.run (D = 1024) at each row
count, from a captured trace of --n back-to-back calls (wall time of execute_trace / n). Run once per workspace
(base vs fix) and diff.

    python models/demos/blackhole/nc95/tools/n17_kcost.py --rows 1 3 4 6 --out kcost.json
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3, 4, 6])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1, trace_region_size=64 << 20)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import ln, moe_route, resid

    g = torch.Generator().manual_seed(3)
    E, k, EA, L, D2 = 16, 10, 512, 768, 1024
    DR = ttnn.DRAM_MEMORY_CONFIG
    res = {"args": vars(a), "us": {}}

    def dev(x, dtype=ttnn.float32):
        return ttnn.from_torch(x.reshape(1, 1, *x.shape), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh,
                               memory_config=DR)

    try:
        bias = moe_route.replicate_rows(torch.randn(EA, generator=g) * 0.1, mesh)
        off = moe_route.card_offsets(mesh, 1, E)
        nw = resid.replicate_rows(1 + 0.1 * torch.randn(L, generator=g), mesh)
        lw = resid.replicate_rows(1 + 0.1 * torch.randn(D2, generator=g), mesh)
        lb = resid.replicate_rows(0.1 * torch.randn(D2, generator=g), mesh)
        for T in a.rows:
            lg = dev(torch.randn(T, EA, generator=g))
            x = dev(torch.randn(T, L, generator=g))
            xl = dev(torch.randn(T, D2, generator=g))
            ops = {
                "moe_route": lambda: moe_route.run(lg, bias, off, k=k, e_local=E, scale=2.5),
                "resid_norm": lambda: resid.norm(x, nw),
                "ln": lambda: ln.run(xl, lw, lb, 1e-6),
            }
            for name, f in ops.items():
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
                res["us"][f"{name}/{T}"] = {"median": us, "all": ts}
                print(f"{name} rows {T}: {us:.2f} us/call (min {min(ts):.2f})", flush=True)
    finally:
        R.close_mesh(mesh)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
