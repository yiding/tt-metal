# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N6a check: the MoE small fused programs (tt/fused/relu2 plain + gather, slot_sum, resid.norm) against the composed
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
    ap.add_argument("--parts", nargs="*", default=["relu2", "relu2g", "slotsum", "norm"])
    ap.add_argument("--time", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1, trace_region_size=(32 << 20) if a.time else 0)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import relu2, resid, slot_sum
    from models.demos.blackhole.nc95.tt.ops import Ops

    ops = Ops(mesh)
    g = torch.Generator().manual_seed(2)
    k, H, L, clamp = 10, 4096, 768, 16.0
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
            S = k * T
            for part in a.parts:
                r_ = {"rows": T, "part": part}
                if part == "relu2":
                    x = dev(torch.randn(1, 1, T, H, generator=g) * 20, ttnn.bfloat16)
                    f = lambda: relu2.run(x, clamp)  # noqa: E731
                    c = lambda: ops.bf16(Ops.relu2(x, clamp))  # noqa: E731
                    xf, xc = host(f()), host(c())
                elif part == "relu2g":
                    x = dev(torch.randn(1, S, 1, H, generator=g) * 20, ttnn.bfloat16)
                    f = lambda: relu2.run(x, clamp, gather=True)  # noqa: E731

                    def c():
                        return ttnn.reshape(ops.bf16(Ops.relu2(ttnn.reshape(x, (1, 1, S, H)), clamp)), (1, S, 1, H))
                    xf, xc = host(f()), host(c())
                elif part == "slotsum":
                    o = dev(torch.randn(1, S, 1, L, generator=g), ttnn.float32)
                    w = dev(torch.rand(1, 1, S, 1, generator=g), ttnn.float32)
                    f = lambda: slot_sum.run(o, w, k)  # noqa: E731

                    def c():
                        p = ttnn.multiply(ttnn.reshape(o, (1, 1, S, L)), w)
                        if T == 1:
                            return ttnn.sum(p, dim=2, keepdim=True, compute_kernel_config=ops.ck["hifi4"])
                        p = ttnn.reshape(p, (1, T, k, L))
                        return ttnn.reshape(ttnn.sum(p, dim=2, keepdim=True, compute_kernel_config=ops.ck["hifi4"]), (1, 1, T, L))
                    xf, xc = host(f()), host(c())
                    ref = (host(o).double().reshape(T, k, L) * host(w).double().reshape(T, k, 1)).sum(1).reshape(1, 1, T, L)
                    r_["err_fused"] = float((xf.double() - ref).abs().max())
                    r_["err_composed"] = float((xc.double() - ref).abs().max())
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
                if part == "relu2g":  # only row 0 of each slot's tile is defined
                    r_["equal_frac"] = float((xf[:, :, 0] == xc[:, :, 0]).float().mean())
                    r_["maxdiff"] = float((xf[:, :, 0] - xc[:, :, 0]).abs().max())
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
