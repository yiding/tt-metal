# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Do experts_idx's products lose anything of the weights, with the math fidelity that the kernel runs with (xlayout.FIDELITY)? Simulator or card.

rs_xidx_check's error against float64 is nearly all of the rounding to bfloat16 between the two products, so it doesn't show that. Here only one
hidden column of w2 has numbers, and a row has one expert with weight 1. Its result is then a = relu(16 tanh(h / 16))^2, one bfloat16 number, times a row
of w2: 8 bits times 3 or 7, which fp32 holds exactly. `exact`: how many of the results' numbers are, for the bfloat16 number a that fits them best. `lost`: the largest
relative error of the others. `odd`: rows whose a has its last bit set; a fidelity that drops this bit (LoFi, HiFi2) has none.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_DISABLE_SFPLOADMACRO=1 QWEN38_TP=1 \\
    TT_METAL_RUST_TOOLCHAIN=DIR PYTHONPATH=$PWD:DIR/python python models/demos/blackhole/nc95/tools/expert_fidelity_check.py --format bf8 --out x.json
"""

import argparse
import json
import sys

import torch

from models.demos.blackhole.nc95.tt import runtime as R

K, L, H, E = 10, 768, 2048, 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", choices=["bf4", "bf8"], default="bf8")
    ap.add_argument("--fidelities", nargs="*", default=["served"], help="served, LoFi, HiFi2, HiFi3 or HiFi4")
    ap.add_argument("--rows", type=int, default=12)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mesh, res = R.open_mesh(1), {"args": vars(a), "runs": [], "ok": False}
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import experts_idx
    from models.demos.blackhole.nc95.tt.fused import xlayout as XL

    try:
        g, bits = torch.Generator().manual_seed(3), {"bf4": 4, "bf8": 8}[a.format]
        dev = lambda x, dtype, layout=ttnn.TILE_LAYOUT: ttnn.from_torch(x, dtype=dtype, layout=layout, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)  # noqa: E731
        w1 = torch.randn(1, E, L, H, generator=g) * 0.05
        w2 = torch.zeros(1, E, H, L)
        for e in range(E):
            w2[0, e, 200 * e + 5] = torch.randn(L, generator=g) * 0.02
        w1, w2 = dev(w1, XL.DTYPE[bits]), dev(w2, XL.DTYPE[bits])
        have = ttnn.to_torch(w2).double()[0]
        b1, b2 = XL.Banked(*XL.relayout(w1, 1, 1, 0)), XL.Banked(*XL.relayout(w2, 1, 2, 0))
        ids, ws = torch.zeros(1, 1, 1, a.rows * K, dtype=torch.int32), torch.zeros(1, 1, a.rows * K, 1)
        experts = [t % E for t in range(a.rows)]
        for t, e in enumerate(experts):
            ids[0, 0, 0, t * K], ws[0, 0, t * K, 0] = e, 1.0
        x = (torch.randn(1, 1, a.rows, L, generator=g) * 2).bfloat16()
        served = XL.FIDELITY[bits]
        for name in a.fidelities:
            XL.FIDELITY[bits] = served if name == "served" else getattr(ttnn.MathFidelity, name)
            mesh.clear_program_cache()
            o = experts_idx.run(dev(x, ttnn.bfloat16), dev(ids, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT), dev(ws, ttnn.float32), b1, b2, K, 16.0, rows_out=True)
            got = ttnn.to_torch(o).double().reshape(a.rows, L)
            exact, numbers, lost, odd = 0, 0, 0.0, 0
            for t, e in enumerate(experts):
                w, y = have[e, 200 * e + 5], got[t]
                if not y.any():
                    continue  # relu gave 0
                live = w != 0
                guess = (y[live] / w[live]).median().float().bfloat16()
                near = (guess.view(torch.int16).int() + torch.arange(-2, 3)).to(torch.int16).view(torch.bfloat16).double()
                errors = ((near[:, None] * w - y).abs()[:, live] / (near[:, None] * w).abs()[:, live])
                place = int((errors == 0).sum(1).argmax())
                best = errors[place]
                odd += int(near[place].float().bfloat16().view(torch.int16)) & 1
                exact, numbers, lost = exact + int((best == 0).sum()), numbers + int(live.sum()), max(lost, float(best.max()))
            r = {"fidelity": str(XL.FIDELITY[bits]).split(".")[-1], "numbers": numbers, "exact": exact, "lost": float(f"{lost:.3g}"), "odd": odd}
            res["runs"].append(r)
            print("FIDELITY", a.format, json.dumps(r), flush=True)
        res["ok"] = all(r["numbers"] and r["exact"] == r["numbers"] and r["odd"] for r, name in zip(res["runs"], a.fidelities) if name == "served")
    finally:
        R.close_mesh(mesh)
        json.dump(res, open(a.out, "w"), indent=1)
    print("OK" if res["ok"] else "FAIL", flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
