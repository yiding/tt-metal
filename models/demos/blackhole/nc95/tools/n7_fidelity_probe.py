# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N7 probe (simulator): is a bf16 x bfp4_b matmul at LoFi / HiFi2 / HiFi3 bitwise equal to HiFi4 (fp32 DEST)?
The routed-expert matmuls run HiFi4 today; with 3-bit weight mantissas the lower fidelity phases may add nothing.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n7_fidelity_probe.py
"""

import json
import sys

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "/dev/stdout"
    mesh = R.open_mesh(1)
    import ttnn

    res = {}
    try:
        g = torch.Generator().manual_seed(0)
        M, K, N = 64, 768, 256
        a = torch.randn(M, K, generator=g).bfloat16()
        w = (torch.randn(K, N, generator=g) * 0.05)
        for wdt_name, wdt in (("bf4", ttnn.bfloat4_b), ("bf8", ttnn.bfloat8_b)):
            ad = R.upload(mesh, a.view(1, 1, M, K), dtype=ttnn.bfloat16)
            wd = R.upload(mesh, w.view(1, 1, K, N), dtype=wdt)
            wq = R.to_host(wd, mesh).view(K, N)  # dequantized weights
            exact = a.double() @ wq.double()
            outs = {}
            for fid in ("LoFi", "HiFi2", "HiFi3", "HiFi4"):
                ck = ttnn.init_device_compute_kernel_config(mesh.arch(), math_fidelity=getattr(ttnn.MathFidelity, fid),
                                                            fp32_dest_acc_en=True, packer_l1_acc=False, math_approx_mode=False)
                o = R.to_host(ttnn.matmul(ad, wd, dtype=ttnn.float32, compute_kernel_config=ck), mesh).view(M, N)
                outs[fid] = o
            r = {}
            for fid, o in outs.items():
                r[fid] = {"equal_hifi4": bool(torch.equal(o, outs["HiFi4"])),
                          "maxabs_vs_hifi4": (o - outs["HiFi4"]).abs().max().item(),
                          "rel_vs_exact": ((o.double() - exact).norm() / exact.norm()).item()}
            res[wdt_name] = r
            print(wdt_name, json.dumps(r), flush=True)
    finally:
        json.dump(res, open(out, "w"), indent=1)
        R.close_mesh(mesh)


if __name__ == "__main__":
    main()
