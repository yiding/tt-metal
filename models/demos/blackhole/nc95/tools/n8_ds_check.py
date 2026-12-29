# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N8 item 2 check: Ops.linear on weights relaid by dsmm (tt/dsmm.PLANS) against the same weights interleaved, for
every planned (K, N, dtype), at decode rows (DRAM-sharded program; with and without a shared activation shard) and at
prefill rows (interleaved copy). One device; simulator or card.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n8_ds_check.py
"""

import argparse
import json
import sys

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 4, 40])
    ap.add_argument("--only", nargs="*", help="K,N,dtype keys, e.g. 3072,64,bf16")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt import dsmm
    from models.demos.blackhole.nc95.tt.ops import Ops

    ops = Ops(mesh)
    g = torch.Generator().manual_seed(7)
    ok = True
    try:
        for (k, n, dt), plan in dsmm.PLANS.items():
            if a.only and f"{k},{n},{dt}" not in a.only:
                continue
            tdt = {"bf8": ttnn.bfloat8_b, "bf16": ttnn.bfloat16}[dt]
            wh = torch.randn(1, 1, k, n, generator=g) * 0.02
            mk = lambda: ttnn.from_torch(wh, dtype=tdt, layout=ttnn.TILE_LAYOUT, device=mesh,  # noqa: E731
                                         memory_config=ttnn.DRAM_MEMORY_CONFIG)
            W = {"ds": mk()}
            wi = mk()
            assert ops.ds.relayout(W, ["ds"]) == ["ds"]
            for T in a.rows:
                if plan.spread and T <= 32:  # only tt/fused/linears reads it then (tools/linears_rust_check.py)
                    continue
                x = ttnn.from_torch(torch.randn(1, 1, T, k, generator=g), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                    device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                for od in (ttnn.bfloat16, ttnn.float32):
                    ref = ttnn.to_torch(ops.linear(x, wi, dtype=od)).float()
                    got = ops.linear(x, W["ds"], dtype=od)
                    shape_ok = tuple(got.shape) == (1, 1, T, n) and got.memory_config() == ttnn.DRAM_MEMORY_CONFIG
                    got = ttnn.to_torch(got).float()
                    xs = ops.ds_shard(x, W["ds"])
                    got2 = ttnn.to_torch(ops.linear(x, W["ds"], dtype=od, xs=xs)).float()
                    if xs is not None:
                        ttnn.deallocate(xs)
                    d = float((got - ref).abs().max())
                    rel = d / max(float(ref.abs().max()), 1e-30)
                    r = {"k": k, "n": n, "dtype": dt, "variant": plan.variant, "rows": T, "out": str(od).split(".")[-1],
                         "shape_ok": shape_ok, "bitwise": bool(torch.equal(got, ref)), "max_rel": rel,
                         "shared_same": bool(torch.equal(got, got2))}
                    # fp32 out: accumulation-order ulps; bf16 out: at most a one-ulp rounding flip (2^-8 relative)
                    ok &= shape_ok and r["shared_same"] and rel < (1e-5 if od == ttnn.float32 else 2 ** -7)
                    print(json.dumps(r), flush=True)
    finally:
        R.close_mesh(mesh)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
