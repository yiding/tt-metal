# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N32 check (simulator or card): tt/fused/row_pick (row r, run-time) equals ttnn.slice of row r bitwise (bf16 and fp32,
random data incl. denormal-range / large values), and one program serves every r (program-cache entries flat).

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n32_row_pick_check.py
"""

import json
import sys

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import row_pick

    ok = True
    try:
        for dt, tdt in ((ttnn.bfloat16, torch.bfloat16), (ttnn.float32, torch.float32)):
            T, W = 96, 3072
            x = (torch.randn(T, W) * torch.exp(torch.randn(T, W) * 8)).to(tdt)
            d = ttnn.from_torch(x.view(1, 1, T, W), dtype=dt, layout=ttnn.TILE_LAYOUT, device=mesh)
            n0 = None  # entries after the first pick of this dtype
            for r in (0, 1, 31, 32, 50, 95):
                got = ttnn.to_torch(row_pick.run(d, r)).view(-1, W)[0]
                if n0 is None:
                    n0 = mesh.num_program_cache_entries()
                same = bool(torch.equal(got.view(torch.int16 if tdt == torch.bfloat16 else torch.int32),
                                        x[r].view(torch.int16 if tdt == torch.bfloat16 else torch.int32)))
                ok &= same
                print(json.dumps({"dtype": str(dt), "r": r, "bitwise": same,
                                  "entries": mesh.num_program_cache_entries()}), flush=True)
            flat = mesh.num_program_cache_entries() == n0
            print(json.dumps({"dtype": str(dt), "entries_flat": flat}), flush=True)
            ok = ok and flat
    finally:
        R.close_mesh(mesh)
    print("ALL OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
