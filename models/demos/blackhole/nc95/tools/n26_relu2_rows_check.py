# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N26 item 2: relu2.run_rows (prefill rows mode) vs the composed Ops.bf16(Ops.relu2(x)) on the device, bitwise
(real rows and the whole padded tile rows' real columns), one device. Shapes: T rows x H columns, several row-block
sizes and core counts so units straddle cores and the last block of a column is short.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_DISABLE_SFPLOADMACRO=1 \\
        python models/demos/blackhole/nc95/tools/n26_relu2_rows_check.py --shapes 40x256 100x192
"""

import argparse
import json

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="*", default=["40x256", "100x192", "17x64"])
    ap.add_argument("--rb", type=int, nargs="*", default=[4, 3])
    ap.add_argument("--cores", type=int, nargs="*", default=[110, 5])
    ap.add_argument("--clamp", type=float, default=16.0)
    ap.add_argument("--seed", type=int, default=26)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import relu2
    from models.demos.blackhole.nc95.tt.ops import Ops

    g = torch.Generator().manual_seed(a.seed)
    DR = ttnn.DRAM_MEMORY_CONFIG
    res = {"args": vars(a), "runs": []}
    ok = True
    try:
        for shp in a.shapes:
            T, H = (int(v) for v in shp.split("x"))
            x = (torch.randn(1, 1, T, H, generator=g) * 8).to(torch.bfloat16)
            xt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DR)
            ref = ttnn.to_torch(Ops.bf16(Ops.relu2(xt, a.clamp)))
            for rb in a.rb:
                for c in a.cores:
                    y = relu2.run_rows(xt, a.clamp, cores=c, rb=rb)
                    yt = ttnn.to_torch(y)
                    eq = bool(torch.equal(yt.view(torch.int16), ref.view(torch.int16)))
                    ok &= eq
                    r = {"T": T, "H": H, "rb": rb, "cores": c, "bitwise": eq,
                         "max_abs": float((yt.float() - ref.float()).abs().max())}
                    res["runs"].append(r)
                    print(json.dumps(r), flush=True)
                    ttnn.deallocate(y)
            ttnn.deallocate(xt)
    finally:
        R.close_mesh(mesh)
    res["all_bitwise"] = ok
    print("all_bitwise", ok, flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
