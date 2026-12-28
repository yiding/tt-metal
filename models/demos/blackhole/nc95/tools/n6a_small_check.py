# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N6a check: the MoE small fused programs (tt/fused/relu2, resid.norm) against the composed
ops on random inputs (one device; simulator or card), with optional traced timings.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n6a_small_check.py
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 4])
    ap.add_argument("--parts", nargs="*", default=["relu2", "norm"])
    ap.add_argument("--time", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1, trace_region_size=(32 << 20) if a.time else 0)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import relu2, resid
    from models.demos.blackhole.nc95.tt.ops import Ops

    ops = Ops(mesh)
    g = torch.Generator().manual_seed(2)
    H, L, clamp = 4096, 768, 16.0
    res = []

    def dev(x, dtype):
        return ttnn.from_torch(x.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh)

    def host(x):
        return ttnn.to_torch(x).float()

    def timed(fn):
        fn()
        ttnn.synchronize_device(mesh)
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        for _ in range(a.time):
            fn()
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        t0 = time.perf_counter()
        for _ in range(5):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        ttnn.release_trace(mesh, tid)
        return round((time.perf_counter() - t0) / (5 * a.time) * 1e6, 1)

    try:
        for T in a.rows:
            for part in a.parts:
                r_ = {"rows": T, "part": part}
                if part == "relu2":
                    x = dev(torch.randn(1, 1, T, H, generator=g) * 20, ttnn.bfloat16)
                    f = lambda: relu2.run(x, clamp)  # noqa: E731
                    c = lambda: ops.bf16(Ops.relu2(x, clamp))  # noqa: E731
                    xf, xc = host(f()), host(c())
                elif part == "norm":
                    acc = dev(torch.randn(1, 1, T, L, generator=g) * 3, ttnn.float32)
                    wv = 1 + 0.1 * torch.randn(L, generator=g)
                    w_d = ttnn.from_torch(wv.reshape(1, 1, 1, L), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh)
                    w_r = resid.replicate_rows(wv, mesh)
                    f = lambda: resid.norm(acc, w_r)  # noqa: E731
                    c = lambda: ops.bf16(ops.rms(ops.f32(ops.bf16(acc)), w_d))  # noqa: E731
                    xf, xc = host(f()), host(c())
                r_["equal_frac"] = float((xf == xc).float().mean())
                r_["maxdiff"] = float((xf - xc).abs().max())
                if a.time:
                    r_["fused_us"] = timed(f)
                    r_["composed_us"] = timed(c)
                print(json.dumps(r_), flush=True)
                res.append(r_)
    finally:
        R.close_mesh(mesh)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
