# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N11 item 3 check: tt/fused/ln against the composed Ops.layer_norm (+ bf16 rounding, what the consumers do) and an
fp64 reference, on bf16 rows (the DSA indexer's inputs: D 3072 and 128); optional traced times. One device.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n11_ln_check.py
"""

import argparse
import json
import sys
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 4, 16])
    ap.add_argument("--widths", type=int, nargs="*", default=[3072, 128])
    ap.add_argument("--time", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1, trace_region_size=(32 << 20) if a.time else 0)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import ln, resid
    from models.demos.blackhole.nc95.tt.ops import Ops

    ops = Ops(mesh)
    g = torch.Generator().manual_seed(9)
    kw = dict(layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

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

    res, ok = [], True
    eps = 1e-6
    try:
        for W in a.widths:
            for T in a.rows:
                xh = (torch.randn(1, 1, T, W, generator=g) * 2 + 0.3).bfloat16().float()
                wh = torch.rand(W, generator=g) + 0.5
                bh = torch.randn(W, generator=g) * 0.1
                x = ttnn.from_torch(xh, dtype=ttnn.bfloat16, **kw)
                w = ttnn.from_torch(wh.view(1, 1, 1, W), dtype=ttnn.float32, **kw)
                b = ttnn.from_torch(bh.view(1, 1, 1, W), dtype=ttnn.float32, **kw)
                wr, br = resid.replicate_rows(wh, mesh), resid.replicate_rows(bh, mesh)
                xd = xh.double()
                mu = xd.mean(-1, keepdim=True)
                ref = (xd - mu) / torch.sqrt(((xd - mu) ** 2).mean(-1, keepdim=True) + eps) * wh.double() + bh.double()
                f = lambda: ln.run(x, wr, br, eps)  # noqa: E731
                c = lambda: ops.bf16(ops.layer_norm(x, w, b, eps))  # noqa: E731
                yf = ttnn.to_torch(f()).double()
                yc = ttnn.to_torch(c()).double()
                ulp = (yc.abs().clamp_min(1e-30).log2().floor() - 7).exp2()  # one bf16 ulp at the composed value
                row = {"W": W, "rows": T,
                       "equal_frac_vs_composed": float((yf == yc).double().mean()),
                       "max_ulp_vs_composed": float(((yf - yc).abs() / ulp).max()),
                       "err_fused": float((yf - ref).abs().max()), "err_composed": float((yc - ref).abs().max())}
                if a.time:
                    row["fused_us"], row["composed_us"] = timed(f), timed(c)
                ok &= row["max_ulp_vs_composed"] <= 1.0
                print(json.dumps(row), flush=True)
                res.append(row)
    finally:
        R.close_mesh(mesh)
    print("PASS (<= 1 bf16 ulp vs composed)" if ok else "FAIL", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
