# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N30 stage 0: dsa_select.gather_packed (gather v2: 1 KB reads from the packed row-major [V | K] cache + tilize) vs
dsa_select.gather (64 B face-row reads from the tile-layout K / V caches), bitwise, one device.

The caches hold random bf16 with special values mixed in (denormals, +-0, +-inf, NaN payloads, max / min normals) so
a non-copy (denormal flush, NaN canonicalisation) shows. idx: R rows, random keys < Smax with sentinels
(0xFFFFFFFF) at the tail of some rows (rows with < 2048 keys) and scattered in one row.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_DISABLE_SFPLOADMACRO=1 \\
        python models/demos/blackhole/nc95/tools/n30_gather_check.py
"""

import argparse
import json

import torch

from models.demos.blackhole.nc95.tt import runtime as R

TOPK = 2048
SENT = 0xFFFFFFFF
SPECIAL = [0x0001, 0x8001, 0x007F, 0x807F, 0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC1, 0xFFA5, 0x7F7F, 0x0080, 0xFF7F]


def cache(smax, g):
    x = torch.randn(1, 1, smax, 256, generator=g).bfloat16().view(torch.int16)
    n = x.numel() // 50
    pos = torch.randint(0, x.numel(), (n,), generator=g)
    val = torch.tensor(SPECIAL, dtype=torch.int32)[torch.randint(0, len(SPECIAL), (n,), generator=g)]
    x.view(-1)[pos] = val.to(torch.int16)
    return x.view(torch.bfloat16)


def classify(x, y):
    """Counts of differing bf16 bit patterns (int16 tensors x = exact, y = test) by kind: "denormal" (x a denormal),
    "neg_zero" (x = -0), "nan" (x a NaN), "other" (anything else: a real mismatch)."""
    d = x != y
    xv = x[d].to(torch.int32) & 0xFFFF
    exp, man = (xv >> 7) & 0xFF, xv & 0x7F
    den = (exp == 0) & (man != 0)
    nz = xv == 0x8000
    nan = (exp == 0xFF) & (man != 0)
    return {"denormal": int(den.sum()), "neg_zero": int(nz.sum()), "nan": int(nan.sum()),
            "other": int((~(den | nz | nan)).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 2, 3, 4])
    ap.add_argument("--smax", type=int, default=4096)
    ap.add_argument("--cores", type=int, nargs="*", default=[0, 7])
    ap.add_argument("--seed", type=int, default=30)
    ap.add_argument("--modes", nargs="*", default=["copy"], help="gather_packed modes: copy split tilize")
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import dsa_select as DS

    g = torch.Generator().manual_seed(a.seed)
    DR = ttnn.DRAM_MEMORY_CONFIG
    bits = lambda t: ttnn.to_torch(t).contiguous().view(torch.int16 if t.dtype == ttnn.bfloat16 else torch.int32)  # noqa: E731
    k, v = cache(a.smax, g), cache(a.smax, g)
    tile = lambda x: ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DR)  # noqa: E731
    kt, vt = tile(k), tile(v)
    kvp = ttnn.from_torch(torch.cat([v, k], -1), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DR)
    # the cache round trip is itself a copy (special values preserved)?
    rt_ok = bool(torch.equal(bits(kt), k.view(torch.int16))) and bool(torch.equal(bits(kvp), torch.cat([v, k], -1).view(torch.int16)))
    res, ok = {"args": vars(a), "upload_exact": rt_ok, "runs": []}, True
    try:
        for Rr in a.rows:
            idx = torch.randint(0, a.smax, (Rr, TOPK), generator=g, dtype=torch.int64)
            if Rr >= 2:
                idx[1, 1500:] = SENT  # a row with fewer than 2048 keys
            if Rr >= 3:
                idx[2, torch.randint(0, TOPK, (40,), generator=g)] = SENT
            idx[0, :3] = torch.tensor([0, a.smax - 1, 31])
            it = ttnn.from_torch((idx & 0xFFFFFFFF).view(1, 1, Rr, TOPK), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                 device=mesh, memory_config=DR)
            ref = [bits(t) for t in DS.gather(it, kt, vt)]
            for mode, c in [(m, c) for m in a.modes for c in a.cores]:
                got = [bits(t) for t in DS.gather_packed(it, kvp, cores=c or None, mode=mode)]
                r = {"R": Rr, "cores": c, "mode": mode}
                for name, x, y in zip(("kg", "vg", "mask"), ref, got):
                    r[name] = bool(torch.equal(x, y))
                    if not r[name]:
                        r[name + "_ndiff"] = int((x != y).sum())
                        d = x != y
                        pairs = {}
                        for xv, yv in zip(x[d].tolist()[:4000], y[d].tolist()[:4000]):
                            kk = f"{xv & 0xFFFF:04x}->{yv & 0xFFFF:04x}"
                            pairs[kk] = pairs.get(kk, 0) + 1
                        r[name + "_pairs"] = dict(sorted(pairs.items(), key=lambda t: -t[1])[:12])
                        if name != "mask":
                            r[name + "_class"] = classify(x, y)
                    if mode == "tilize":  # not expected bitwise: judged by its classes
                        r[name + "_ok"] = r[name] or (name != "mask" and r[name + "_class"]["other"] == 0)
                        ok &= r[name + "_ok"]
                    else:
                        ok &= r[name]
                res["runs"].append(r)
                print(json.dumps(r), flush=True)
            # host check of the reference itself: kg row (r, c) = k[idx] (sentinel -> row 0)
            key = torch.where(idx == SENT, 0, idx)
            host_k = k.view(torch.int16)[0, 0][key]
            r0 = bool(torch.equal(ref[0][0], host_k))
            res["runs"].append({"R": Rr, "ref_vs_host_k": r0})
            ok &= r0
    finally:
        R.close_mesh(mesh)
    res["all_bitwise"] = ok
    print("upload_exact", rt_ok, "all_bitwise", ok, flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
