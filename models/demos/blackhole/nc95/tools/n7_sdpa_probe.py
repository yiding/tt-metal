# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N7 probe (simulator): sparse_sdpa numerics in the nc95 prefill form ([0 | q] x [V | K], qk_start_dim 256, 16
heads) against fp32 attention, and against emulations of bf16 rounding points (scores, P, output), to see which
rounding sets its error.

    TT_METAL_SIMULATOR=... TT_METAL_DISABLE_SFPLOADMACRO=1 python .../n7_sdpa_probe.py
"""

import json

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    mesh = R.open_mesh(1)
    import ttnn

    try:
        g = torch.Generator().manual_seed(1)
        import sys

        T, W, k, hd = 32, int(sys.argv[1]) if len(sys.argv) > 1 else 512, int(sys.argv[2]) if len(sys.argv) > 2 else 256, 256
        q = torch.randn(T, 16, hd, generator=g).bfloat16()
        Kc = torch.randn(W, hd, generator=g).bfloat16()
        Vc = torch.randn(W, hd, generator=g).bfloat16()
        idx = torch.stack([torch.randperm(W, generator=g)[:k] for _ in range(T)])
        up = lambda x, dt=ttnn.bfloat16: R.upload(mesh, x, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT)  # noqa: E731
        qd = up(torch.cat([torch.zeros_like(q), q], -1).permute(1, 0, 2).contiguous().view(1, 16, T, 2 * hd))
        kv = up(torch.cat([Vc, Kc], -1).view(1, 1, W, 2 * hd))
        idd = up(idx.to(torch.int32).view(1, 1, T, k), ttnn.uint32)
        res = {}
        for fid in ("HiFi4", "HiFi2"):
            ck = ttnn.init_device_compute_kernel_config(mesh.arch(), math_fidelity=getattr(ttnn.MathFidelity, fid),
                                                        fp32_dest_acc_en=True, packer_l1_acc=False, math_approx_mode=False)
            o = ttnn.transformer.sparse_sdpa(qd, kv, idd, hd, kv_format=ttnn.transformer.SparseKVFormat.BF16,
                                             scale=hd**-0.5, k_chunk_size=32, compute_kernel_config=ck, qk_start_dim=hd)
            res[fid] = R.to_host(o, mesh).view(16, T, hd).permute(1, 0, 2)
        ks, vs = Kc[idx].float(), Vc[idx].float()  # [T, k, hd]
        s = torch.einsum("thd,tkd->thk", q.float(), ks) * hd**-0.5
        ref = torch.einsum("thk,tkd->thd", s.softmax(-1), vs)
        bf = lambda x: x.bfloat16().float()  # noqa: E731
        emu = {"P_bf16": torch.einsum("thk,tkd->thd", bf(s.softmax(-1)), vs),
               "S_bf16": torch.einsum("thk,tkd->thd", bf(s).softmax(-1), vs),
               "out_bf16": bf(ref)}
        p = s.softmax(-1)
        m = s.max(-1, keepdim=True).values
        e = bf((s - m).exp())
        emu["E_bf16_norm_after"] = torch.einsum("thk,tkd->thd", e, vs) / e.sum(-1, keepdim=True)
        rel = lambda a, b: float((a - b).norm() / b.norm())  # noqa: E731
        out = {}
        for fid, o in res.items():
            out[fid] = {"rel_vs_fp32": rel(o, ref), "maxabs": float((o - ref).abs().max()),
                        **{f"rel_vs_{n}": rel(o, x) for n, x in emu.items()}}
        out["emu_rel_vs_fp32"] = {n: rel(x, ref) for n, x in emu.items()}
        out["ref_absmean"] = float(ref.abs().mean())
        print(json.dumps(out, indent=1), flush=True)
    finally:
        R.close_mesh(mesh)


if __name__ == "__main__":
    main()
