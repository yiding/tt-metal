# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N30 stage 0: prefill sparse_sdpa over the whole persistent packed [V | K] cache [1, 1, Smax, 512] vs today's packed
copy of the first W rows [1, 1, W, 512], bitwise, one device.

Arms (same q, idx, kv_valid_rows = kv_end):
  ref   kv = rows < W (zeros past kv_end, as the fresh tile caches), kv_l1_stage_rows = S (prefill_select's value)
  full  kv = all Smax rows, rows >= kv_end garbage (NaN / large), kv_l1_stage_rows = S (staging rows per core follow
        min(S, Smax) instead of min(S, W): a different program when W < S)
  cap   as full, kv_l1_stage_rows = min(S, W) (the same staging program as ref)
  nost  ref / full without staging (no kv_l1_stage_rows)

idx: per row at position p, the causal keys 0..p (all of them, shuffled, when p < 2048; else a random 2048-subset),
then 0xFFFFFFFF sentinels (topk_large_indices' convention: valid entries first).

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_DISABLE_SFPLOADMACRO=1 \\
        python models/demos/blackhole/nc95/tools/n30_sparse_kv_check.py
"""

import argparse
import json

import torch

from models.demos.blackhole.nc95.tt import runtime as R

TOPK = 2048
SENT = 0xFFFFFFFF


def make_idx(pos, T, Tp, g):
    rows = []
    for t in range(Tp):
        p = pos + min(t, T - 1)  # padding rows repeat the last row's selection (their output is dropped)
        n = p + 1
        if n <= TOPK:
            sel = torch.randperm(n, generator=g)
        else:
            sel = torch.randperm(n, generator=g)[:TOPK]
        r = torch.full((TOPK,), SENT, dtype=torch.int64)
        r[: sel.numel()] = sel
        rows.append(r)
    return torch.stack(rows).reshape(1, 1, Tp, TOPK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smax", type=int, default=6144)
    # (pos, T, W): chunk start, real rows, key width (prefill_keys-like)
    ap.add_argument("--cases", nargs="*", default=["0:64:2048", "2048:96:4096", "4032:40:4096"])
    ap.add_argument("--stage-kb", type=int, default=1152)
    ap.add_argument("--hq", type=int, default=8)
    ap.add_argument("--seed", type=int, default=30)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    hd = 256
    g = torch.Generator().manual_seed(a.seed)
    DR = ttnn.DRAM_MEMORY_CONFIG
    arch = mesh.arch()
    sck = ttnn.init_device_compute_kernel_config(arch, math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                                 fp32_dest_acc_en=True, packer_l1_acc=False)
    grid = mesh.compute_with_storage_grid_size()
    S = (a.stage_kb * 1024 // (2 * 2 * hd)) * int(grid.x) * int(grid.y)
    rm = lambda x, dt=ttnn.bfloat16: ttnn.from_torch(x, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DR)  # noqa: E731
    bits = lambda t: ttnn.to_torch(t).contiguous().view(torch.int16)  # noqa: E731
    res, ok = {"args": vars(a), "stage_rows": S, "runs": []}, True
    try:
        for c in a.cases:
            pos, T, W = (int(x) for x in c.split(":"))
            Tp = -(-T // 32) * 32
            kv_end = pos + T
            assert W <= a.smax and kv_end <= W
            live = torch.randn(1, 1, kv_end, 2 * hd, generator=g).bfloat16()
            ref_kv = torch.zeros(1, 1, W, 2 * hd).bfloat16()
            ref_kv[:, :, :kv_end] = live
            full_kv = torch.randn(1, 1, a.smax, 2 * hd, generator=g).bfloat16() * 1e4
            full_kv[:, :, kv_end::7] = float("nan")
            full_kv[:, :, :kv_end] = live
            q = torch.randn(1, a.hq, Tp, hd, generator=g).bfloat16()
            qh = torch.cat([torch.zeros_like(q), q], -1)
            qh = torch.cat([qh, torch.zeros(1, 16 - a.hq, Tp, 2 * hd).bfloat16()], 1)
            idx = make_idx(pos, T, Tp, g)
            qt, it = rm(qh), rm(idx & 0xFFFFFFFF, ttnn.uint32)
            rkv, fkv = rm(ref_kv), rm(full_kv)

            def run(kv, stage):
                kw = {"kv_l1_stage_rows": stage, "kv_valid_rows": kv_end} if stage else {}
                o = ttnn.transformer.sparse_sdpa(qt, kv, it, hd, kv_format=ttnn.transformer.SparseKVFormat.BF16,
                                                 scale=hd**-0.5, k_chunk_size=32, compute_kernel_config=sck,
                                                 qk_start_dim=hd, **kw)
                return bits(o)[:, : a.hq, :T]

            ref = run(rkv, S)
            arms = {"full": run(fkv, S), "cap": run(fkv, min(S, W)), "nost_ref": run(rkv, 0), "nost_full": run(fkv, 0)}
            r = {"pos": pos, "T": T, "W": W, "kv_end": kv_end}
            fin = bool(torch.isfinite(ref.view(torch.bfloat16).float()).all())
            r["ref_finite"] = fin
            ok &= fin
            for k, v in arms.items():
                same = bool(torch.equal(ref, v))
                r[k] = same
                if not same:
                    r[k + "_ndiff"] = int((ref != v).sum())
                if k in ("full", "cap"):
                    ok &= same
            res["runs"].append(r)
            print(json.dumps(r), flush=True)
    finally:
        R.close_mesh(mesh)
    res["all_bitwise"] = ok
    print("all_bitwise", ok, flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
