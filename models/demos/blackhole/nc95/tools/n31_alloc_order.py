# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N31: does the head relayout leave a DRAM hole? A scaled model of the load on one device (simulator or card):
fillers (other weights, mixed sizes) + a bf8 head [K, vc] relaid as ChunkedHead, with the head loaded last (q2b's
order: hole) or first (relaid before the other weights, which then fill its old place), then a fill-up allocation
(the state). Reports the largest free DRAM block / free total after each phase. Allocation only (no data uploads for
the fillers).

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python .../n31_alloc_order.py --vc 16384 --out x.json
"""

import argparse
import json

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--vc", type=int, default=16384)
    ap.add_argument("--spec", default="4:48:r3w2:4")
    ap.add_argument("--fillers", type=int, default=40)
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt import head as H

    D = ttnn.DRAM_MEMORY_CONFIG
    k = 3072
    res = {"args": vars(a), "orders": {}}

    def filler(i):
        cols = [512, 1024, 2048, 3072][i % 4]
        return ttnn.allocate_tensor_on_device(ttnn.Shape([k, cols]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, mesh, D)

    def head():
        return ttnn.from_torch(torch.randn(k, a.vc) * 0.02, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh,
                               memory_config=D)

    try:
        for order in ("last", "first"):
            keep, ph = [], {}
            if order == "first":
                hd = H.ChunkedHead(head(), a.spec)
            keep += [filler(i) for i in range(a.fillers)]
            if order == "last":
                hd = H.ChunkedHead(head(), a.spec)
            ph["weights"] = R.dram_view(mesh)
            v = ph["weights"]
            # the state: one block of the free total minus a margin, then the rest in 64 MB pieces where they fit
            st = []
            for mb in (64, 16, 4):
                while True:
                    try:
                        st.append(ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, mb * 8192]), ttnn.bfloat16,
                                                                 ttnn.TILE_LAYOUT, mesh, D))
                    except Exception:  # noqa: BLE001 - allocator full at this size
                        break
                    if R.dram_view(mesh)["free_gb"] < v["free_gb"] * 0.5:
                        break
                if R.dram_view(mesh)["free_gb"] < v["free_gb"] * 0.5:
                    break
            ph["state"] = R.dram_view(mesh)
            res["orders"][order] = ph
            print(order, json.dumps(ph), flush=True)
            for t in keep + st + hd.chunks:
                ttnn.deallocate(t)
    finally:
        R.close_mesh(mesh)
        open(a.out, "w").write(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
