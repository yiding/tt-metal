# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N16: check the DRAM width-sharded expert layout assumption: after ttnn.to_memory_config(w, WIDTH_SHARDED over the 8
DRAM banks), tile (e, kt, n) of a [1, E, K, N] bfp4_b tensor sits in bank n // (NT / 8) at
buffer_address + ((e * KT + kt) * (NT / 8) + n % (NT / 8)) * 576, bit-identical to the interleaved tile. One device.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n16_ds_layout_check.py
"""

import argparse
import os
import random
import sys

import torch

from models.demos.blackhole.nc95.tt import runtime as R

BANKS, TB = 8, 576


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="*", default=["3x768x4096", "3x4096x768"])
    ap.add_argument("--tiles", type=int, default=24)
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt import fused as F

    ok = True
    try:
        for s in a.shapes:
            E, K, N = (int(v) for v in s.split("x"))
            KT, NT = K // 32, N // 32
            bt = NT // BANKS
            g = torch.Generator().manual_seed(3)
            wh = torch.randn(1, E, K, N, generator=g)
            w = ttnn.from_torch(wh, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            spec = ttnn.ShardSpec(ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(BANKS - 1, 0))]),
                                  (E * K, N // BANKS), ttnn.ShardOrientation.ROW_MAJOR)
            wd = ttnn.to_memory_config(w, ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec))
            rng = random.Random(0)
            picks = [(rng.randrange(E), rng.randrange(KT), rng.randrange(NT)) for _ in range(a.tiles)]
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 32 * len(picks)]), ttnn.bfloat4_b, ttnn.TILE_LAYOUT,
                                                 mesh, ttnn.DRAM_MEMORY_CONFIG)
            rt = [wd.buffer_address(), out.buffer_address(), len(picks)]
            for e, kt, n in picks:
                rt += [n // bt, ((e * KT + kt) * bt + n % bt) * TB]
            core = ttnn.CoreCoord(0, 0)
            crs = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
            k = F.reader(os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "bank_copy.cpp"), crs, F.accessor_args(out), [(core, rt)],
                         named={"tile_bytes": TB})
            F.run([wd, out], F.program([k], [F.cb(0, ttnn.bfloat4_b, TB, 1, crs)]))
            got = ttnn.to_torch(out).float().reshape(32, len(picks), 32)
            ref = ttnn.to_torch(w).float()
            good = all(torch.equal(got[:, i, :], ref[0, e, kt * 32:(kt + 1) * 32, n * 32:(n + 1) * 32])
                       for i, (e, kt, n) in enumerate(picks))
            back = ttnn.to_torch(ttnn.to_memory_config(wd, ttnn.DRAM_MEMORY_CONFIG)).float()
            print(f"{s}: bank-direct tiles equal {good}; DS round trip equal {torch.equal(back, ref)}", flush=True)
            ok &= good and torch.equal(back, ref)
    finally:
        R.close_mesh(mesh)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
