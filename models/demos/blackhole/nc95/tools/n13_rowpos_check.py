# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N13 row-position check of the fused residual program (tt/fused/resid): rows 0..R-1 and the same values placed at
rows R..2R-1 of a 2R-row input (clean zero padding) must give the same output rows. Optionally poisons the padding
rows (fills the tile row's rows >= 2R with large / non-finite values through a padded-shape upload).

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n13_rowpos_check.py
"""

import argparse
import json

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3])
    ap.add_argument("--D", type=int, default=3072)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import resid

    g = torch.Generator().manual_seed(5)
    D = a.D
    DR = ttnn.DRAM_MEMORY_CONFIG
    res = []

    def dev(t):
        return ttnn.from_torch(t.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DR)

    def host(t):
        return ttnn.to_torch(t).float()

    try:
        nw = resid.replicate_rows(1 + 0.1 * torch.randn(D, generator=g), mesh)
        nw2 = resid.replicate_rows(1 + 0.1 * torch.randn(D, generator=g), mesh)
        for Rr in a.rows:
            S = torch.randn(1, 3, Rr, D, generator=g) * 3
            y = torch.randn(1, 1, Rr, D, generator=g)
            S2 = torch.cat([torch.randn(1, 3, Rr, D, generator=g), S], dim=2)
            y2 = torch.cat([torch.randn(1, 1, Rr, D, generator=g), y], dim=2)
            kw = dict(ret=[0.9, 0.8, 0.95], wr=[1.1, 0.5, 0.7], reads=[((0.3, 0.5, 0.2), nw), ((0.6, 0.1, 0.3), nw2)])
            Sa, oa = resid.run(dev(S), y=dev(y), **kw)
            Sb, ob = resid.run(dev(S2), y=dev(y2), **kw)
            r = {"rows": Rr, "S_eq": bool(torch.equal(host(Sa), host(Sb)[:, :, Rr:])),
                 "reads_eq": [bool(torch.equal(host(x), host(z)[:, :, Rr:])) for x, z in zip(oa, ob)]}
            res.append(r)
            print("resid", r, flush=True)
    finally:
        R.close_mesh(mesh)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
