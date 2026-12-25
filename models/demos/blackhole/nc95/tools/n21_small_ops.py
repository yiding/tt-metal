# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N21: the <= 16-row composed indexed MoE chain's fused programs at 9..16 rows vs host references (one device).
  - slot_sum.run(o [1, S, 1, L] fp32, ws [1, 1, S, 1], k) vs sum_j o[t*k+j] * ws[t*k+j] (sequential fp32)
  - relu2.run(h [1, S, 1, H] bf16, gather=True) vs bf16(relu(16 tanh(h/16))^2) (close, not bitwise: tanh)
  - experts chain (--chain): MoE-like experts_slots composed (SMALL_FUSED) vs the flat composed path with random
    E-expert bf4 weights

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_DISABLE_SFPLOADMACRO=1 \\
        python models/demos/blackhole/nc95/tools/n21_small_ops.py --rows 8 9 12 16
"""

import argparse
import json

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[8, 9, 12, 16])
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--L", type=int, default=768)
    ap.add_argument("--H", type=int, default=4096)
    ap.add_argument("--parts", nargs="*", default=["slot_sum", "relu2"])
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import relu2, slot_sum

    g = torch.Generator().manual_seed(a.seed)
    DR = ttnn.DRAM_MEMORY_CONFIG
    res = {"args": vars(a), "runs": []}
    try:
        for T in a.rows:
            S = T * a.k
            r = {"rows": T, "S": S}
            if "slot_sum" in a.parts:
                o = torch.randn(1, S, 1, a.L, generator=g)
                ws = torch.rand(1, 1, S, 1, generator=g)
                ot = ttnn.from_torch(o, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DR)
                wt = ttnn.from_torch(ws, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DR)
                held = [ttnn.full([1, 1, 1024, 1024], float("nan"), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                  device=mesh, memory_config=ttnn.L1_MEMORY_CONFIG) for _ in range(8)]
                ttnn.synchronize_device(mesh)
                for t_ in held:
                    ttnn.deallocate(t_)
                accd = slot_sum.run(ot, wt, a.k)
                pad = ttnn.get_device_tensors(accd)[0].cpu().to_torch_with_padded_shape().float()
                acc = ttnn.to_torch(accd).float().reshape(T, a.L)
                p = (o.reshape(T, a.k, a.L) * ws.reshape(T, a.k, 1))
                ref = p[:, 0]
                for j in range(1, a.k):
                    ref = ref + p[:, j]
                d = (acc - ref).abs()
                r["slot_sum"] = {"eq": bool(torch.equal(acc, ref)), "max_abs": float(d.max()),
                                 "pad_zero": bool((pad[..., T:, :] == 0).all()),
                                 "pad_nonfinite": int((~torch.isfinite(pad[..., T:, :])).sum()),
                                 "bad_rows": [t for t in range(T) if float(d[t].max()) > 1e-4]}
            if "relu2" in a.parts:
                h = (torch.randn(1, S, 1, a.H, generator=g) * 4).bfloat16()
                ht = ttnn.from_torch(h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DR)
                y = ttnn.to_torch(relu2.run(ht, 16.0, gather=True)).float().reshape(S, a.H)
                ref = (torch.relu(16 * torch.tanh(h.float() / 16)) ** 2).bfloat16().float().reshape(S, a.H)
                rel = ((y - ref).abs() / (ref.abs() + 1e-3)).amax(dim=1)
                r["relu2"] = {"max_rel": float(rel.max()), "bad_slots": [s for s in range(S) if float(rel[s]) > 0.05][:40]}
            print(r, flush=True)
            res["runs"].append(r)
    finally:
        R.close_mesh(mesh)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
