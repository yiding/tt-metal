# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N43 stage 0: decode sparse attention as one core op call (ttnn.transformer.sparse_sdpa with key splits, q38fn's
decode form) vs today's composed chain (dsa_select.gather_packed + fp32 QK / scale / mask / softmax / PV) vs a torch
fp64 reference, one device, random data.

Per R (rows) and logit sharpness s (std of the scaled scores q.k/16): max abs / relative-norm error of each path vs
fp64, the bf16-rounded fp64 output's own error (one rounding: the floor), and new vs old.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_DISABLE_SFPLOADMACRO=1 \\
        python models/demos/blackhole/nc95/tools/n43_sdpa_probe.py --out /tmp/n43/probe.json
"""

import argparse
import json

import torch

from models.demos.blackhole.nc95.tt import runtime as RT

TOPK, HD, HQ, SENT = 2048, 256, 8, 0xFFFFFFFF


def errs(x, ref):
    d = (x.double() - ref).abs()
    return {"max_abs": float(d.max()), "rel_norm": float(d.norm() / ref.norm()), "max_rel": float((d / ref.abs().clamp_min(1e-3)).max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3])
    ap.add_argument("--sharp", type=float, nargs="*", default=[1.0, 4.0])
    ap.add_argument("--splits", type=int, nargs="*", default=[16])
    ap.add_argument("--smax", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--skip-old", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = RT.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import dsa_select as DS

    DR = ttnn.DRAM_MEMORY_CONFIG
    ck = RT.compute_configs(mesh)["hifi4"]
    sck = ttnn.init_device_compute_kernel_config(mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                 math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False)
    g = torch.Generator().manual_seed(a.seed)
    k = torch.randn(a.smax, HD, generator=g).bfloat16()
    v = torch.randn(a.smax, HD, generator=g).bfloat16()
    kvp = ttnn.from_torch(torch.cat([v, k], -1).view(1, 1, a.smax, 2 * HD), dtype=ttnn.bfloat16,
                          layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DR)
    res = {"args": vars(a), "runs": []}
    try:
        for R in a.rows:
            idx = torch.stack([torch.randperm(a.smax, generator=g)[:TOPK] for _ in range(R)])
            if R >= 2:
                idx[1, 1500:] = SENT  # a row with fewer than 2048 keys (sentinel tail)
            it = ttnn.from_torch((idx & 0xFFFFFFFF).view(1, 1, R, TOPK), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                 device=mesh, memory_config=DR)
            for s in a.sharp:
                # scaled score std = s: q.k / 16 with unit k entries -> q entries of std 16 s / sqrt(256) = s
                q = (torch.randn(R, HQ, HD, generator=g) * s).bfloat16()
                # fp64 reference
                ref = torch.zeros(R, HQ, HD, dtype=torch.float64)
                for r in range(R):
                    sel = idx[r][idx[r] != SENT]
                    sc = q[r].double() @ k[sel].double().T / 16.0
                    p = torch.softmax(sc, -1)
                    ref[r] = p @ v[sel].double()
                run = {"R": R, "sharp": s, "bf16_floor": errs(ref.bfloat16(), ref)}
                # old: the composed chain (attend_selected)
                if not a.skip_old:
                    qt = ttnn.from_torch(q.reshape(1, 1, R, HQ * HD), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                         device=mesh, memory_config=DR)
                    kg, vg, km = DS.gather_packed(it, kvp)
                    qb = ttnn.reshape(qt, (1, R, HQ, HD))
                    sc = ttnn.matmul(qb, kg, transpose_b=True, dtype=ttnn.float32, memory_config=DR, compute_kernel_config=ck)
                    sc = ttnn.add(ttnn.multiply(sc, HD**-0.5), km)
                    p = ttnn.softmax(sc, dim=-1, numeric_stable=True, compute_kernel_config=ck)
                    o = ttnn.matmul(p, vg, dtype=ttnn.float32, memory_config=DR, compute_kernel_config=ck)
                    old = ttnn.to_torch(ttnn.typecast(o, ttnn.bfloat16)).reshape(R, HQ, HD)
                    run["old"] = errs(old, ref)
                for S in a.splits:
                    qh = torch.zeros(1, 32, R, 2 * HD).bfloat16()
                    qh[0, :HQ, :, HD:] = q.permute(1, 0, 2)
                    qr = ttnn.from_torch(qh, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DR)
                    o = ttnn.transformer.sparse_sdpa(qr, kvp, it, HD, kv_format=ttnn.transformer.SparseKVFormat.BF16,
                                                     scale=HD**-0.5, k_chunk_size=32, compute_kernel_config=sck,
                                                     num_key_splits=S if S > 1 else None, qk_start_dim=HD)
                    new = ttnn.to_torch(o)[0, :HQ].permute(1, 0, 2)  # [R, HQ, 256]
                    run[f"new_s{S}"] = errs(new, ref)
                    if "old" in run:
                        run[f"new_s{S}_vs_old"] = errs(new, old.double())
                res["runs"].append(run)
                print(json.dumps(run), flush=True)
    finally:
        RT.close_mesh(mesh)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
