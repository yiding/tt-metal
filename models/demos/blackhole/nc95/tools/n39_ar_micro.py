# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N39 step 0: ttnn.all_gather (dim 0, TP2) of an fp32 [1, 1, R, N] partial in today's TILE form vs ROW_MAJOR live
rows (and RM rows re-viewed as 1024-wide pages), per call, from a captured trace of --n back-to-back gathers (wall of
execute_trace / n, profiler off). Each form is checked bitwise against the host concatenation first.

    python models/demos/blackhole/nc95/tools/n39_ar_micro.py --rows 1 3 6 --widths 768 3072 --out micro.json
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3, 6])
    ap.add_argument("--widths", type=int, nargs="*", default=[768, 3072])
    ap.add_argument("--forms", nargs="*", default=["tile", "rm", "rm1k"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(2, trace_region_size=64 << 20)
    import ttnn

    cc = R.collectives()
    DR = ttnn.DRAM_MEMORY_CONFIG
    g = torch.Generator().manual_seed(39)
    res = {"args": vars(a), "us": {}, "bitwise": {}}
    try:
        for N in a.widths:
            for T in a.rows:
                parts = [torch.randn(1, 1, T, N, generator=g) for _ in range(2)]
                for form in a.forms:
                    key = f"{form}_N{N}_R{T}"
                    if form == "rm1k":
                        if (T * N) % 1024:
                            continue
                        hp = [p.reshape(1, 1, T * N // 1024, 1024) for p in parts]
                    else:
                        hp = parts
                    lay = ttnn.TILE_LAYOUT if form == "tile" else ttnn.ROW_MAJOR_LAYOUT
                    x = ttnn.from_torch(torch.cat(hp, dim=-1), dtype=ttnn.float32, layout=lay, device=mesh,
                                        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=3), memory_config=DR)

                    def f():
                        return cc.all_gather(x, dim=0, memory_config=DR)

                    y = f()
                    want = torch.cat(hp, dim=0)
                    got = [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(y)]
                    ok = all(tuple(t.shape) == tuple(want.shape) and torch.equal(t, want) for t in got)
                    res["bitwise"][key] = ok
                    ttnn.deallocate(y)
                    ttnn.synchronize_device(mesh)
                    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                    outs = [f() for _ in range(a.n)]
                    ttnn.end_trace_capture(mesh, tid, cq_id=0)
                    ts = []
                    for _ in range(a.reps):
                        t0 = time.perf_counter()
                        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                        ts.append((time.perf_counter() - t0) / a.n * 1e6)
                    ttnn.release_trace(mesh, tid)
                    for o in outs:
                        ttnn.deallocate(o)
                    ttnn.deallocate(x)
                    ts.sort()
                    res["us"][key] = {"median": ts[len(ts) // 2], "min": ts[0], "all": ts}
                    print(f"{key:18s} bitwise={ok} us/call median {ts[len(ts) // 2]:.2f} min {ts[0]:.2f}", flush=True)
    finally:
        R.close_mesh(mesh)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
