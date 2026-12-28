# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N21: MoELayer.experts_slots at 9..16 rows (and 8 / 17 for reference), random bf4 experts (E local), the paths:
  small  = SMALL_FUSED composed chain (sparse_matmul indexed + relu2.run gather + sparse_matmul + slot_sum)
  flat   = the flat composed chain (SMALL_FUSED off: Ops.relu2 + multiply + ttnn.sum)
  pieces = experts_idx on 8-row pieces
  host   = fp32 torch reference (bf16 activations as the device rounds them)
Optionally (--dirty) NaN in free L1 before every call. Reports per row the max abs error vs host.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_DISABLE_SFPLOADMACRO=1 \\
        python models/demos/blackhole/nc95/tools/n21_chain_check.py --rows 8 9 12 16
"""

import argparse
import json
import types

import torch

from models.demos.blackhole.nc95.tools.common import banked_experts
from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[8, 9, 12, 16])
    ap.add_argument("--experts", type=int, default=32)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--dirty", action="store_true")
    ap.add_argument("--dirty-dram-gb", type=float, default=0.0, help="also fill (and free) this much DRAM with NaN")
    ap.add_argument("--paths", nargs="*", default=["small", "flat", "pieces"])
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt import moe as M
    from models.demos.blackhole.nc95.tt.ops import Ops

    g = torch.Generator().manual_seed(a.seed)
    E, k, H, L = a.experts, a.k, 4096, 768
    DR = ttnn.DRAM_MEMORY_CONFIG
    ops = Ops(mesh)
    w1h = torch.randn(1, E, L, H, generator=g) * 0.05
    w2h = torch.randn(1, E, H, L, generator=g) * 0.02
    w1 = ttnn.from_torch(w1h, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DR)
    w2 = ttnn.from_torch(w2h, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DR)
    w1q = ttnn.to_torch(w1).float()
    w2q = ttnn.to_torch(w2).float()
    m = object.__new__(M.MoELayer)
    m.ops, m.k, m.E, m.w1, m.w2, m.cfg, m.banked = ops, k, E, w1, w2, {}, False
    m.d = types.SimpleNamespace(expert_hidden=H, latent=L, relu2_clamp=16.0)
    m.eck = ops.ck["hifi4"]
    m._spd = ttnn.from_torch(torch.ones(1, 1, 1, E, dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                             layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh)

    def dirty_l1():
        if not a.dirty:
            return
        held, rows_ = [], 2048
        while rows_ >= 32:
            try:
                held.append(ttnn.full([1, 1, rows_, 1024], float("nan"), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                      device=mesh, memory_config=ttnn.L1_MEMORY_CONFIG))
            except Exception:
                rows_ //= 2
        n = int(a.dirty_dram_gb * (1 << 30) / (1024 * 1024 * 4))
        for _ in range(n):
            held.append(ttnn.full([1, 1, 1024, 1024], float("nan"), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                  device=mesh, memory_config=DR))
        ttnn.synchronize_device(mesh)
        for t in held:
            ttnn.deallocate(t)

    res = {"args": vars(a), "runs": []}
    try:
        for T in a.rows:
            S = T * k
            lat = torch.randn(1, 1, T, L, generator=g).bfloat16()
            ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)]).reshape(-1)
            wv = torch.rand(S, generator=g) * (torch.rand(S, generator=g) > 0.3)
            # host: bf16 h after relu2, fp32 accumulation
            x = lat.float().reshape(T, L)
            ref = torch.zeros(T, L)
            for t in range(T):
                for j in range(k):
                    e = int(ids[t * k + j])
                    h = (x[t] @ w1q[0, e]).bfloat16().float()
                    h = (torch.relu(16 * torch.tanh(h / 16)) ** 2).bfloat16().float()
                    ref[t] += (h @ w2q[0, e]) * wv[t * k + j]
            lt = ttnn.from_torch(lat, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DR)
            it = ttnn.from_torch(ids.to(torch.int32).reshape(1, 1, 1, S), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                 device=mesh, memory_config=DR)
            wt = ttnn.from_torch(wv.reshape(1, 1, S, 1), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                                 memory_config=DR)
            r = {"rows": T}
            scale = float(ref.abs().max())
            for p in a.paths:
                M.SMALL_FUSED = p == "small"
                M.EXPERTS_FUSED = p == "pieces"
                dirty_l1()
                if p == "pieces":
                    from models.demos.blackhole.nc95.tt.fused import experts_idx

                    b1, b2 = banked_experts(w1, w2)
                    outs = []
                    for r0 in range(0, T, 8):
                        r1 = min(T, r0 + 8)
                        outs.append(ttnn.to_torch(experts_idx.run(
                            ttnn.slice(lt, [0, 0, r0, 0], [1, 1, r1, L]), ttnn.slice(it, [0, 0, 0, r0 * k], [1, 1, 1, r1 * k]),
                            ttnn.slice(wt, [0, 0, r0 * k, 0], [1, 1, r1 * k, 1]), b1, b2, k, 16.0)).float().reshape(-1, L))
                    o = torch.cat(outs)
                else:
                    o = ttnn.to_torch(m.experts_slots(lt, it, wt)).float().reshape(T, L)
                err = ((o - ref).abs().amax(dim=1) / scale)
                r[p] = {"max_rel": float(err.nan_to_num(1e9).max()), "row_rel": [round(float(v), 4) for v in err.nan_to_num(1e9)]}
            print(r, flush=True)
            res["runs"].append(r)
    finally:
        R.close_mesh(mesh)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
