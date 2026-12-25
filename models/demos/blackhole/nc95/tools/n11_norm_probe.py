# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N11 item 3 probe: native ttnn.layer_norm / ttnn.rms_norm (one program) vs the composed Ops.layer_norm / Ops.rms on
fp32 rows, against an fp64 reference, at several compute configs; optional traced times. One device.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n11_norm_probe.py
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 4])
    ap.add_argument("--widths", type=int, nargs="*", default=[3072, 128])
    ap.add_argument("--time", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1, trace_region_size=(32 << 20) if a.time else 0)
    import ttnn

    from models.demos.blackhole.nc95.tt.ops import Ops

    ops = Ops(mesh)
    g = torch.Generator().manual_seed(7)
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

    cfgs = {"hifi4_fp32": ttnn.init_device_compute_kernel_config(mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                                    math_approx_mode=False, fp32_dest_acc_en=True,
                                                                    packer_l1_acc=False)}
    res = []
    try:
        for W in a.widths:
            for T in a.rows:
                xh = torch.randn(1, 1, T, W, generator=g) * 3 + 0.5
                wh = torch.rand(1, 1, 1, W, generator=g) + 0.5
                bh = torch.randn(1, 1, 1, W, generator=g) * 0.1
                x = ttnn.from_torch(xh, dtype=ttnn.float32, **kw)
                w = ttnn.from_torch(wh, dtype=ttnn.float32, **kw)
                b = ttnn.from_torch(bh, dtype=ttnn.float32, **kw)
                # row-major [W/32, 32] weight layout the native norms take
                wr = ttnn.from_torch(wh.reshape(1, 1, W // 32, 32), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                     device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                br = ttnn.from_torch(bh.reshape(1, 1, W // 32, 32), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                     device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                xd = xh.double()
                mu = xd.mean(-1, keepdim=True)
                var = ((xd - mu) ** 2).mean(-1, keepdim=True)
                ln_ref = (xd - mu) / torch.sqrt(var + 1e-6) * wh.double() + bh.double()
                rms_ref = xd / torch.sqrt((xd * xd).mean(-1, keepdim=True) + 1e-5) * wh.double()
                arms = {
                    "ln_composed": (lambda: ops.layer_norm(x, w, b, 1e-6), ln_ref),
                    "rms_composed": (lambda: ops.rms(x, w, 1e-5), rms_ref),
                }
                for cn, ck in cfgs.items():
                    arms[f"ln_native_{cn}"] = (lambda ck=ck: ttnn.layer_norm(x, epsilon=1e-6, weight=wr, bias=br,
                                                                             compute_kernel_config=ck), ln_ref)
                    arms[f"rms_native_{cn}"] = (lambda ck=ck: ttnn.rms_norm(x, epsilon=1e-5, weight=wr,
                                                                            compute_kernel_config=ck), rms_ref)
                for name, (fn, ref) in arms.items():
                    row = {"W": W, "rows": T, "arm": name}
                    try:
                        y = ttnn.to_torch(fn()).double()
                        row["maxabs_err"] = float((y - ref).abs().max())
                        row["maxrel_err"] = float(((y - ref).abs() / ref.abs().clamp_min(1e-3)).max())
                        if a.time:
                            row["us"] = timed(fn)
                    except Exception as e:  # noqa: BLE001
                        row["error"] = str(e)[:300]
                    print(json.dumps(row), flush=True)
                    res.append(row)
    finally:
        R.close_mesh(mesh)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
