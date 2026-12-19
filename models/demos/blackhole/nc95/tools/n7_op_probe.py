# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N7 probe (simulator): which DSA prefill core ops run on the simulator. One op per process (a simulator
UnsupportedFunctionality ends the process).

    TT_METAL_SIMULATOR=... python models/demos/blackhole/nc95/tools/n7_op_probe.py {score|topk|sdpa}
"""

import sys

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    stage = sys.argv[1]
    mesh = R.open_mesh(1)
    import ttnn

    try:
        g = torch.Generator().manual_seed(0)
        up = lambda x, dt=ttnn.bfloat16, lay=ttnn.TILE_LAYOUT: R.upload(mesh, x, dtype=dt, layout=lay)  # noqa: E731
        T, W, k = 32, 512, 256
        if stage == "score":
            ck = ttnn.init_device_compute_kernel_config(mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                        fp32_dest_acc_en=False, packer_l1_acc=False)
            sc = ttnn.experimental.indexer_score_dsa(up(torch.randn(1, 4, T, 128)), up(torch.randn(1, 1, W, 128)),
                                                     up(torch.randn(1, 1, T, 4) * 0.05), chunk_start_idx=288,
                                                     compute_kernel_config=ck, seq_shard_axes=[0])
            print("score ok", tuple(sc.shape), sc.dtype, sc.layout, flush=True)
        elif stage == "topk":
            x = up(torch.randn(1, 1, T, W), lay=ttnn.ROW_MAJOR_LAYOUT)
            i = ttnn.experimental.topk_large_indices(x, k=k)
            print("topk ok", tuple(i.shape), flush=True)
        elif stage == "sdpa":
            q = up(torch.randn(1, 16, T, 512), lay=ttnn.ROW_MAJOR_LAYOUT)
            kv = up(torch.randn(1, 1, W, 512), lay=ttnn.ROW_MAJOR_LAYOUT)
            idx = up(torch.randint(0, W, (1, 1, T, k), dtype=torch.int32), dt=ttnn.uint32, lay=ttnn.ROW_MAJOR_LAYOUT)
            ck = ttnn.init_device_compute_kernel_config(mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                        fp32_dest_acc_en=True, packer_l1_acc=False)
            o = ttnn.transformer.sparse_sdpa(q, kv, idx, 256, kv_format=ttnn.transformer.SparseKVFormat.BF16,
                                             scale=1 / 16, k_chunk_size=32, compute_kernel_config=ck, qk_start_dim=256)
            print("sdpa ok", tuple(o.shape), flush=True)
    finally:
        R.close_mesh(mesh)


if __name__ == "__main__":
    main()
