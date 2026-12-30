# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N16: tt/fused/xlayout.relayout check: random tiles of the banked copy (read bank-direct at Layout.tile) are
bit-identical to the interleaved source tiles, for several unit shapes. One device.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n16_xlayout_check.py
"""

import argparse
import os
import random
import sys

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="*", default=["3x768x4096:4,1,0", "3x768x4096:1,1,0", "3x4096x768:1,4,0",
                                                    "3x4096x768:2,1,0", "3x768x4096:2,1,1"])
    ap.add_argument("--tiles", type=int, default=32)
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt import fused as F
    from models.demos.blackhole.nc95.tt.fused import xlayout as XL

    ok = True
    try:
        for case in a.cases:
            s, spec = case.split(":")
            E, K, N = (int(v) for v in s.split("x"))
            bw, ks, order = (int(v) for v in spec.split(","))
            wh = torch.randn(1, E, K, N, generator=torch.Generator().manual_seed(5))
            w = ttnn.from_torch(wh, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            wb, lay = XL.relayout(w, bw, ks, order, cores=16)
            rng = random.Random(1)
            picks = [(rng.randrange(E), rng.randrange(K // 32), rng.randrange(N // 32)) for _ in range(a.tiles)]
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 32 * len(picks)]), ttnn.bfloat4_b, ttnn.TILE_LAYOUT,
                                                 mesh, ttnn.DRAM_MEMORY_CONFIG)
            rt = [wb.buffer_address(), out.buffer_address(), len(picks)]
            for e, kt, n in picks:
                rt += list(lay.tile(e, kt, n))
            core = ttnn.CoreCoord(0, 0)
            crs = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
            kern = F.reader(os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "bank_copy.cpp"), crs, F.accessor_args(out), [(core, rt)],
                            named={"tile_bytes": lay.tile_bytes})
            F.run([wb, out], F.program([kern], [F.cb(0, ttnn.bfloat4_b, lay.tile_bytes, 1, crs)]))
            got = ttnn.to_torch(out).float().reshape(32, len(picks), 32)
            ref = ttnn.to_torch(w).float()
            good = all(torch.equal(got[:, i, :], ref[0, e, kt * 32:(kt + 1) * 32, n * 32:(n + 1) * 32])
                       for i, (e, kt, n) in enumerate(picks))
            print(f"{case}: {lay} tiles equal {good}", flush=True)
            ok &= good
    finally:
        R.close_mesh(mesh)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
