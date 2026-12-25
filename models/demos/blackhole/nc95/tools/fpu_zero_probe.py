# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Zero times non-finite on the device (card or simulator, one device): does a coefficient of exactly 0 keep a
non-finite (or 3e38) value out of a result? Per case, X holds clean values in rows / columns 0..2 and a planted value
in the rest; the same op runs on X with zero there (the clean run); the case passes when the live part of the output is
bitwise equal to the clean run's (and, for the elementwise ops, 0 x planted is exactly 0).

  mm_a    out = M @ X, X the second matmul operand (SrcA), garbage in X rows >= 3, M columns >= 3 zero
  mm_b    out = X @ N, X the first matmul operand (SrcB), garbage in X columns >= 3, N rows >= 3 zero
  mm_b16  as mm_b with live columns 0..15 and garbage in 16..31 (other face: a BFP block never mixes live and garbage)
  mul     ttnn.multiply(X, mask), mask rows >= 3 zero (binary_ng: SFPU mul; for 16-bit dest it forces 0 x y = 0)
  mul_fpu the same with fast_and_approximate_mode=True (FPU ELWMUL)
  sub_mul ttnn.multiply(ttnn.subtract(X, X), mask): the gdp_step leak's shape ((v - vread) x 0-mask), inf - inf = NaN

over X dtype (bf16, bfp8_b, fp32), math fidelity (LoFi, HiFi4), fp32 dest accumulation (on / off) and planted value
(+inf, -inf, NaN, bf16 0xFFFF, 3e38). Also prints what X actually holds after the dtype conversion, and whether X's
stored live values are bitwise the clean run's (live_in_bitwise: false = the storage format, not the math, moved them).
The fidelity / dest grid applies to the matmuls only (ttnn.multiply takes no compute config here).

    python models/demos/blackhole/nc95/tools/fpu_zero_probe.py --out x.json
"""

import argparse
import itertools
import json
import sys

import torch

from models.demos.blackhole.nc95.tt import runtime as R

PLANTS = {"+inf": float("inf"), "-inf": float("-inf"), "nan": float("nan"), "ffff": "ffff", "3e38": 3.0e38}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ops", nargs="*", default=["mm_a", "mm_b", "mm_b16", "mul", "mul_fpu", "sub_mul"])
    ap.add_argument("--dtypes", nargs="*", default=["bf16", "bfp8_b", "fp32"])
    ap.add_argument("--fid", nargs="*", default=["lofi", "hifi4"])
    ap.add_argument("--dest32", nargs="*", type=int, default=[0, 1])
    ap.add_argument("--plants", nargs="*", default=list(PLANTS))
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    DT = {"bf16": ttnn.bfloat16, "bfp8_b": ttnn.bfloat8_b, "fp32": ttnn.float32}
    FID = {"lofi": ttnn.MathFidelity.LoFi, "hifi4": ttnn.MathFidelity.HiFi4}
    g = torch.Generator().manual_seed(3)
    live = 3

    def dev(x, dt):
        return ttnn.from_torch(x.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=mesh,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def host(t):
        return ttnn.to_torch(t).float()

    def planted(shape, rows: bool, plant, nl=live):
        """[32, 64] (rows) or [64, 32] (columns): live part random, the rest planted (or 0 for plant None)"""
        x = torch.randn(*shape, generator=g)
        pad = (slice(nl, None), slice(None)) if rows else (slice(None), slice(nl, None))
        if plant is None:
            x[pad] = 0.0
        elif plant == "ffff":
            v = torch.tensor([-1], dtype=torch.int16).view(torch.bfloat16).float()  # 0xFFFF: a NaN bit pattern
            x[pad] = v
        else:
            x[pad] = plant
        return x

    res, n_bad = {"cases": []}, 0
    try:
        for op, dtn, fid, d32, pn in itertools.product(a.ops, a.dtypes, a.fid, a.dest32, a.plants):
            ck = ttnn.init_device_compute_kernel_config(mesh.arch(), math_fidelity=FID[fid], fp32_dest_acc_en=bool(d32),
                                                        packer_l1_acc=False, math_approx_mode=False)
            dt = DT[dtn]
            gs = g.get_state()
            outs = {}
            held = {}
            for plant in (None, PLANTS[pn]):
                g.set_state(gs)  # the same live values in both runs
                if op == "mm_a":
                    X = planted((32, 64), True, plant)
                    M = torch.zeros(32, 32)
                    M[torch.arange(32), torch.arange(32) % live] = 1.0  # rows pick X rows 0..2 only
                    Xd = dev(X.reshape(1, 1, 32, 64), dt)
                    o = ttnn.matmul(dev(M.reshape(1, 1, 32, 32), ttnn.bfloat16), Xd, compute_kernel_config=ck)
                    live_out = host(o)[0, 0]
                elif op in ("mm_b", "mm_b16"):
                    X = planted((64, 32), False, plant, 16 if op == "mm_b16" else live)
                    N = torch.zeros(32, 32)
                    nl = 16 if op == "mm_b16" else live
                    N[torch.arange(32) % nl, torch.arange(32)] = 1.0  # columns pick X columns 0..nl-1 only
                    Xd = dev(X.reshape(1, 1, 64, 32), dt)
                    o = ttnn.matmul(Xd, dev(N.reshape(1, 1, 32, 32), ttnn.bfloat16), compute_kernel_config=ck)
                    live_out = host(o)[0, 0]
                else:
                    X = planted((32, 64), True, plant)
                    mask = torch.zeros(32, 64)
                    mask[:live] = 1.0
                    Xd = dev(X.reshape(1, 1, 32, 64), dt)
                    Md = dev(mask.reshape(1, 1, 32, 64), dt)
                    src = ttnn.subtract(Xd, Xd) if op == "sub_mul" else Xd
                    if op == "mul_fpu":  # the FPU ELWMUL path (binary_ng picks it only in fast-approximate mode)
                        o = ttnn.multiply(src, Md, fast_and_approximate_mode=True)
                    else:
                        o = ttnn.multiply(src, Md)
                    live_out = host(o)[0, 0]
                outs[plant is None] = live_out
                held[plant is None] = host(Xd)[0, 0]
            clean, dirty = outs[True], outs[False]
            if op.startswith("mm_"):
                lv_c, lv_d = clean, dirty  # every output element is a live result (padding has 0 coefficients)
            else:
                lv_c, lv_d = clean[:live], dirty[:live]  # rows < 3 live; rows >= 3 are mask x padding
            nl = 16 if op == "mm_b16" else live
            colw = op.startswith("mm_b")
            xp = held[False][:, nl:] if colw else held[False][nl:]
            lin_c = held[True][:, :nl] if colw else held[True][:nl]
            lin_d = held[False][:, :nl] if colw else held[False][:nl]
            r = {"op": op, "dtype": dtn, "fid": fid, "dest32": d32, "plant": pn,
                 "x_pad_holds": sorted({("nan" if v != v else str(v)) for v in xp.flatten()[:256].tolist()})[:4],
                 # the stored live inputs themselves (a BFP block shares one exponent across 16 values of a face row)
                 "live_in_bitwise": bool(torch.equal(lin_c.view(torch.int32), lin_d.view(torch.int32))),
                 "live_bitwise": bool(torch.equal(lv_c.view(torch.int32), lv_d.view(torch.int32))),
                 "live_finite": bool(torch.isfinite(lv_d).all()),
                 "pad_out": None if op.startswith("mm_") else sorted(
                     {("nan" if v != v else str(v)) for v in dirty[live:].flatten().tolist()})[:4]}
            # elementwise ops: the question is the padding rows themselves (0 x planted): exactly 0 or not
            r["ok"] = r["live_bitwise"] and r["live_finite"] and (
                op.startswith("mm_") or bool((dirty[live:] == 0).all()))
            n_bad += not r["ok"]
            res["cases"].append(r)
            print("CASE", json.dumps(r), flush=True)
    finally:
        R.close_mesh(mesh)
    res["bad"] = n_bad
    print(f"DONE {len(res['cases'])} cases, {n_bad} where the planted value reached a result (0 x planted != 0)", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
