# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N26: tt/fused/dsa_glue vs the composed ttnn chains of DSALayer._sparse_inputs / prefill_select's output, bitwise,
one device. q [1, 1, Tp, hq*256] -> [0 | q] RM [1, 16, Tp, 512]; cache v / k [1, 1, smax, 256] -> [V | K] RM
[1, 1, W, 512]; o RM [1, 16, n, 256] -> TILE [1, 1, Tp, hq*256] (two row chunks).

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_DISABLE_SFPLOADMACRO=1 \\
        python models/demos/blackhole/nc95/tools/n26_dsa_glue_check.py --tp 64 --w 128
"""

import argparse
import json

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", type=int, nargs="*", default=[64, 96])
    ap.add_argument("--w", type=int, default=128)
    ap.add_argument("--smax", type=int, default=256)
    ap.add_argument("--hq", type=int, default=8)
    ap.add_argument("--cores", type=int, nargs="*", default=[110, 7])
    ap.add_argument("--seed", type=int, default=26)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import dsa_glue as G

    g = torch.Generator().manual_seed(a.seed)
    DR = ttnn.DRAM_MEMORY_CONFIG
    hq, hd = a.hq, 256
    bits = lambda t: ttnn.to_torch(t).view(torch.int16)  # noqa: E731
    res = {"args": vars(a), "runs": []}
    ok = True
    try:
        for Tp in a.tp:
            q = torch.randn(1, 1, Tp, hq * hd, generator=g).bfloat16()
            qt = ttnn.from_torch(q, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DR)
            # composed (DSALayer._sparse_inputs)
            qh = ttnn.permute(ttnn.reshape(qt, (1, Tp, hq, hd)), (0, 2, 1, 3))
            qh = ttnn.concat([ttnn.zeros_like(qh), qh], dim=-1)
            qh = ttnn.pad(qh, [(0, 0), (0, 16 - hq), (0, 0), (0, 0)], 0.0)
            ref_q = bits(ttnn.to_layout(qh, ttnn.ROW_MAJOR_LAYOUT))
            o = torch.randn(1, 16, Tp, hd, generator=g).bfloat16()
            ot = ttnn.from_torch(o, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DR)
            ref_o = ttnn.to_layout(ttnn.slice(ot, [0, 0, 0, 0], [1, hq, Tp, hd]), ttnn.TILE_LAYOUT)
            ref_o = bits(ttnn.reshape(ttnn.permute(ref_o, (0, 2, 1, 3)), (1, 1, Tp, hq * hd)))
            for c in a.cores:
                got_q = bits(G.q_pack(qt, hq, cores=c))
                out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, Tp, hq * hd]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, DR)
                h = Tp // 2 // 32 * 32 or Tp
                for r0, r1 in ((0, h), (h, Tp)) if h < Tp else ((0, Tp),):
                    G.o_unpack(ttnn.slice(ot, [0, 0, r0, 0], [1, 16, r1, hd]), out, r0, hq, cores=c)
                got_o = bits(out)
                r = {"Tp": Tp, "cores": c, "q_pack": bool(torch.equal(got_q, ref_q)), "o_unpack": bool(torch.equal(got_o, ref_o))}
                ok &= r["q_pack"] and r["o_unpack"]
                res["runs"].append(r)
                print(json.dumps(r), flush=True)
        k = torch.randn(1, 1, a.smax, hd, generator=g).bfloat16()
        v = torch.randn(1, 1, a.smax, hd, generator=g).bfloat16()
        kt = ttnn.from_torch(k, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DR)
        vt = ttnn.from_torch(v, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DR)
        W = a.w
        sl = lambda t: ttnn.slice(t, [0, 0, 0, 0], [1, 1, W, hd])  # noqa: E731
        ref_kv = bits(ttnn.to_layout(ttnn.concat([sl(vt), sl(kt)], dim=-1), ttnn.ROW_MAJOR_LAYOUT))
        for c in a.cores:
            got = bits(G.kv_pack(kt, vt, W, cores=c))
            r = {"W": W, "cores": c, "kv_pack": bool(torch.equal(got, ref_kv))}
            ok &= r["kv_pack"]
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
