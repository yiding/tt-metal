# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N54 S3b op 4 check: tt/fused/experts_idx at 9 and 12 rows (3 and 4 packed spec lanes x R 3) in ONE program against
the same rows run as 3-row calls (the per-lane programs of B=1), bitwise, in the TILE and the rows (N39) output forms,
on the banked (production) and the interleaved expert layouts, with experts shared across lanes (N20 dedup groups that
span lanes) and half of the slots off-card. Also the fp64 host reference (relative error, information). One device;
simulator or card.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so \\
        python models/demos/blackhole/nc95/tools/n54_xidx_rows_check.py --rows 9 12 --out xidx_rows.json
"""

import argparse
import json
import sys

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[9, 12])
    ap.add_argument("--piece", type=int, default=3, help="rows per reference call (R = k + 1 = 3)")
    ap.add_argument("--experts", type=int, default=16, help="local experts E (ids repeat across lanes)")
    ap.add_argument("--layouts", nargs="*", default=["banked", "interleaved"])
    ap.add_argument("--seed", type=int, default=54)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import experts_idx
    from models.demos.blackhole.nc95.tt.fused import xlayout as XL

    g = torch.Generator().manual_seed(a.seed)
    k, H, L, clamp, E = 10, 4096, 768, 16.0, a.experts
    kw = dict(layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    w1 = ttnn.from_torch(torch.randn(1, E, L, H, generator=g) * 0.05, dtype=ttnn.bfloat4_b, **kw)
    w2 = ttnn.from_torch(torch.randn(1, E, H, L, generator=g) * 0.02, dtype=ttnn.bfloat4_b, **kw)
    w1q, w2q = ttnn.to_torch(w1).double(), ttnn.to_torch(w2).double()
    weights = {"interleaved": (w1, w2)}
    if "banked" in a.layouts:
        weights["banked"] = (XL.Banked(*XL.relayout(w1, 1, 1, 0)), XL.Banked(*XL.relayout(w2, 1, experts_idx.Q, 0)))

    def dev(lat_h, ids_h, ws_h):
        T, S = lat_h.shape[-2], ids_h.numel()
        lat = ttnn.from_torch(lat_h.view(1, 1, T, L), dtype=ttnn.bfloat16, **kw)
        ids = ttnn.from_torch(ids_h.view(1, 1, 1, S).to(torch.int32), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT,
                              device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ws = ttnn.from_torch(ws_h.view(1, 1, S, 1), dtype=ttnn.float32, **kw)
        return lat, ids, ws

    def run(lat_h, ids_h, ws_h, lay, rows_out):
        lat, ids, ws = dev(lat_h, ids_h, ws_h)
        o = experts_idx.run(lat, ids, ws, *weights[lay], k, clamp, rows_out=rows_out)
        T = lat_h.shape[-2]
        x = ttnn.to_torch(o).double().reshape(-1, L)[:T]
        for t in (lat, ids, ws, o):
            ttnn.deallocate(t)
        return x

    res, ok = [], True
    try:
        for T in a.rows:
            assert T <= experts_idx.MAX_ROWS and T % a.piece == 0, (T, experts_idx.MAX_ROWS)
            S = k * T
            lat_h = torch.randn(T, L, generator=g)
            ids_h = torch.randint(0, E, (S,), generator=g)  # 10 of 16 experts per row: every expert in several lanes
            ws_h = torch.rand(S, generator=g) + 0.05
            off = torch.rand(S, generator=g) < 0.5
            ids_h[off], ws_h[off] = 0, 0.0
            latq = lat_h.bfloat16().double()
            ref = torch.zeros(T, L, dtype=torch.float64)
            for s in range(S):
                if off[s]:
                    continue
                t, e = s // k, int(ids_h[s])
                h = (latq[t] @ w1q[0, e]).float().bfloat16().double()
                h = (torch.relu(clamp * torch.tanh(h / clamp)) ** 2).float().bfloat16().double()
                ref[t] += float(ws_h[s]) * (h @ w2q[0, e])
            scale = float(ref.abs().max()) or 1.0
            for lay in weights:
                for rows_out in (False, True):
                    whole = run(lat_h, ids_h, ws_h, lay, rows_out)
                    parts = []
                    for r0 in range(0, T, a.piece):
                        sl = slice(r0 * k, (r0 + a.piece) * k)
                        parts.append(run(lat_h[r0:r0 + a.piece], ids_h[sl], ws_h[sl], lay, rows_out))
                    pieces = torch.cat(parts)
                    r_ = {"rows": T, "layout": lay, "rows_out": rows_out, "valid_slots": int((~off).sum()),
                          "bitwise_vs_pieces": bool(torch.equal(whole, pieces)),
                          "maxdiff_vs_pieces": float((whole - pieces).abs().max()),
                          "err_rel_vs_fp64": float((whole - ref).abs().max()) / scale}
                    ok &= r_["bitwise_vs_pieces"]
                    print(json.dumps(r_), flush=True)
                    res.append(r_)
    finally:
        R.close_mesh(mesh)
    print("RESULT", "OK" if ok else "FAIL", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
