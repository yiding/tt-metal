# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N30 stage 0 / 1b: the DSA attention PV matmul with an explicit multi-core program config (output tiles spread over
cores, K never split) vs the default (8 cores), bitwise, one device.

select path: p fp32 [1, R, Hq, 2048] x vg bf16 [1, R, 2048, 256]
dense path:  p fp32 [1, Hq, c, Sp]   x V  bf16 [1, 1, Sp, 256] (V broadcast over heads)

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_DISABLE_SFPLOADMACRO=1 \\
        python models/demos/blackhole/nc95/tools/n30_pv_config_check.py
"""

import argparse
import json
import sys

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3])
    ap.add_argument("--sp", type=int, nargs="*", default=[256, 2048])
    ap.add_argument("--keys", type=int, default=2048)
    ap.add_argument("--hq", type=int, default=8)
    ap.add_argument("--seed", type=int, default=30)
    ap.add_argument("--kb", type=int, nargs="*", default=[2])
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt import attn_mm

    ck = R.compute_configs(mesh)["hifi4"]
    DR = ttnn.DRAM_MEMORY_CONFIG
    g = torch.Generator().manual_seed(a.seed)
    dev = lambda x, dt: ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DR)  # noqa: E731
    bits = lambda t: ttnn.to_torch(t).contiguous().view(torch.int32)  # noqa: E731
    res, ok = {"args": vars(a), "runs": []}, True
    try:
        cases = [("select", r, a.keys) for r in a.rows] + [("dense", r, sp) for r in a.rows for sp in a.sp]
        for kind, r, keys in cases:
            if kind == "select":
                p = torch.softmax(torch.randn(1, r, a.hq, keys, generator=g), -1)
                v = torch.randn(1, r, keys, 256, generator=g).bfloat16()
            else:
                p = torch.softmax(torch.randn(1, a.hq, r, keys, generator=g), -1)
                v = torch.randn(1, 1, keys, 256, generator=g).bfloat16()
            pt, vt = dev(p, ttnn.float32), dev(v, ttnn.bfloat16)
            ref = ttnn.matmul(pt, vt, dtype=ttnn.float32, memory_config=DR, compute_kernel_config=ck)
            gold = (p.double() @ v.double()).float()
            rb = bits(ref)
            for kb in a.kb:
                attn_mm.IN0_BLOCK_W = kb
                got = attn_mm.pv(pt, vt, ck)
                gb = bits(got)
                same = bool(torch.equal(rb, gb))
                ndiff = int((rb != gb).sum())
                err = (ttnn.to_torch(got).float() - gold).abs().max().item()
                ref_err = (ttnn.to_torch(ref).float() - gold).abs().max().item()
                ok &= same
                run = {"kind": kind, "rows": r, "keys": keys, "kb": kb, "bitwise": same, "ndiff": ndiff,
                       "max_ulp": int((rb - gb).abs().max()), "max_abs_vs_fp64": err, "ref_max_abs_vs_fp64": ref_err,
                       "config": attn_mm.describe(pt, vt) is not None}
                res["runs"].append(run)
                print(json.dumps(run), flush=True)
    finally:
        ttnn.close_mesh_device(mesh)
    res["ok"] = ok
    print("ALL BITWISE" if ok else "MISMATCH")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
