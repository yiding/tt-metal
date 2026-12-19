# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N7 probe (simulator): the grouped-MoE prefill sparse_matmul (indexed mode, bfp4_b experts, the N4 configs) at HiFi3 vs
HiFi4: bitwise? (A plain bf16 x bfp4_b matmul is: tools/n7_fidelity_probe.py.)

    TT_METAL_SIMULATOR=... python models/demos/blackhole/nc95/tools/n7_sparse_fid_probe.py
"""

import json

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt import moe as M

    try:
        g = torch.Generator().manual_seed(0)
        E, NB, Mr, K, N = 4, 2, 32, 768, 256
        a = torch.randn(1, NB, Mr, K, generator=g).bfloat16()
        w = torch.randn(1, E, K, N, generator=g) * 0.05
        ad = R.upload(mesh, a, dtype=ttnn.bfloat16)
        wd = R.upload(mesh, w, dtype=ttnn.bfloat4_b)
        ids = ttnn.from_torch(torch.tensor([[[[3, 1]]]], dtype=torch.int32), dtype=ttnn.uint16,
                              layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh)
        spd = ttnn.from_torch(torch.ones(1, 1, 1, E, dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                              layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh)
        cfg = M._sparse_cfg(Mr, N, 8)
        outs = {}
        for fid in ("HiFi2", "HiFi3", "HiFi4"):
            ck = ttnn.init_device_compute_kernel_config(mesh.arch(), math_fidelity=getattr(ttnn.MathFidelity, fid),
                                                        fp32_dest_acc_en=True, packer_l1_acc=True, math_approx_mode=False)
            o = ttnn.sparse_matmul(ad, wd, sparsity=spd, indices=ids, is_input_a_sparse=True, is_input_b_sparse=True,
                                   program_config=cfg, compute_kernel_config=ck, dtype=ttnn.float32,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG)
            outs[fid] = R.to_host(o, mesh)
        r = {f: {"equal_hifi4": bool(torch.equal(o, outs["HiFi4"])), "maxabs": float((o - outs["HiFi4"]).abs().max())}
             for f, o in outs.items()}
        print(json.dumps(r), flush=True)
    finally:
        R.close_mesh(mesh)


if __name__ == "__main__":
    main()
