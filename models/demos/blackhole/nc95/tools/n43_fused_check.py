# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N43 stage 1 checks of tt/fused/sparse_attend on one device (simulator first):

1. glue: q_rows / o_rows bitwise vs their torch definitions, R 1..6, data with special values (denormals, -0, inf,
   NaN payloads: the RISC copies must keep every bit);
2. accuracy: attend() vs a torch fp64 reference and vs today's composed chain (gather_packed + fp32 QK / softmax /
   PV), max abs / relative-norm error and per-head argmax-of-output agreement, R 1 / 3 / 6;
3. row-count independence: one query row (with its index row) placed at every row slot of passes of R = 1, 2, 3, 4,
   6 rows (plain 1, chain 1, verify / draft 3, lanes 3 per lane, 6 the B=2 bound) gives bitwise the same output.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_DISABLE_SFPLOADMACRO=1 \\
        python models/demos/blackhole/nc95/tools/n43_fused_check.py --out /tmp/n43/fused.json
"""

import argparse
import json

import torch

from models.demos.blackhole.nc95.tt import runtime as RT

TOPK, HD, HQ, SENT = 2048, 256, 8, 0xFFFFFFFF
SPECIAL = [0x0001, 0x8001, 0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC1, 0xFFA5, 0x7F7F]


def errs(x, ref):
    d = (x.double() - ref).abs()
    return {"max_abs": float(d.max()), "rel_norm": float(d.norm() / ref.norm())}


def specials(x, g):
    xi = x.clone().view(torch.int16).view(-1)
    n = max(1, xi.numel() // 40)
    pos = torch.randint(0, xi.numel(), (n,), generator=g)
    xi[pos] = torch.tensor(SPECIAL, dtype=torch.int32)[torch.randint(0, len(SPECIAL), (n,), generator=g)].to(torch.int16)
    return xi.view(x.shape).view(torch.bfloat16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smax", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=431)
    ap.add_argument("--sharp", type=float, default=2.0)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = RT.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import dsa_select as DS
    from models.demos.blackhole.nc95.tt.fused import sparse_attend as SA

    DR = ttnn.DRAM_MEMORY_CONFIG
    ck = RT.compute_configs(mesh)["hifi4"]
    g = torch.Generator().manual_seed(a.seed)
    i16 = lambda t: t.contiguous().view(torch.int16)  # noqa: E731
    tile = lambda x: ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DR)  # noqa: E731
    rm = lambda x, dt=ttnn.bfloat16: ttnn.from_torch(x, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DR)  # noqa: E731
    res, ok = {"args": vars(a), "glue": [], "acc": [], "rows": []}, True
    try:
        # 1. glue
        for R in range(1, 7):
            q = specials(torch.randn(1, 1, R, HQ * HD, generator=g).bfloat16(), g)
            got = ttnn.to_torch(SA.q_rows(tile(q), HQ))
            exp = torch.zeros(1, 32, R, 2 * HD, dtype=torch.bfloat16)
            exp[0, :HQ, :, HD:] = q.view(R, HQ, HD).permute(1, 0, 2)
            qok = bool(torch.equal(i16(got), i16(exp)))
            o = specials(torch.randn(1, 32, R, HD, generator=g).bfloat16(), g)
            got_o = ttnn.to_torch(SA.o_rows(rm(o), HQ))
            exp_o = o[0, :HQ].permute(1, 0, 2).reshape(1, 1, R, HQ * HD)
            ook = bool(torch.equal(i16(got_o), i16(exp_o)))
            r = {"R": R, "q_rows": qok, "o_rows": ook}
            res["glue"].append(r)
            print(json.dumps(r), flush=True)
            ok &= qok and ook
        # caches
        k = torch.randn(a.smax, HD, generator=g).bfloat16()
        v = torch.randn(a.smax, HD, generator=g).bfloat16()
        kvp = rm(torch.cat([v, k], -1).view(1, 1, a.smax, 2 * HD))

        def ref_out(q, idx):
            R = q.shape[0]
            out = torch.zeros(R, HQ, HD, dtype=torch.float64)
            for r in range(R):
                sel = idx[r][idx[r] != SENT]
                p = torch.softmax(q[r].double() @ k[sel].double().T / 16.0, -1)
                out[r] = p @ v[sel].double()
            return out

        def chain(qt, it, R):
            kg, vg, km = DS.gather_packed(it, kvp)
            sc = ttnn.matmul(ttnn.reshape(qt, (1, R, HQ, HD)), kg, transpose_b=True, dtype=ttnn.float32,
                             memory_config=DR, compute_kernel_config=ck)
            p = ttnn.softmax(ttnn.add(ttnn.multiply(sc, HD**-0.5), km), dim=-1, numeric_stable=True, compute_kernel_config=ck)
            o = ttnn.matmul(p, vg, dtype=ttnn.float32, memory_config=DR, compute_kernel_config=ck)
            return ttnn.to_torch(ttnn.typecast(o, ttnn.bfloat16)).reshape(R, HQ, HD)

        def mk_idx(R):
            idx = torch.stack([torch.randperm(a.smax, generator=g)[:TOPK] for _ in range(R)])
            if R >= 2:
                idx[1, 1000:] = SENT
            return idx

        # 2. accuracy
        for R in (1, 3, 6):
            q = (torch.randn(R, HQ, HD, generator=g) * a.sharp).bfloat16()
            idx = mk_idx(R)
            it = rm((idx & 0xFFFFFFFF).view(1, 1, R, TOPK), ttnn.uint32)
            qt = tile(q.reshape(1, 1, R, HQ * HD))
            new = ttnn.to_torch(SA.attend(qt, it, kvp, HQ)).reshape(R, HQ, HD)
            old = chain(qt, it, R)
            ref = ref_out(q, idx)
            am = lambda x: x.double().argmax(-1)  # noqa: E731
            r = {"R": R, "new": errs(new, ref), "old": errs(old, ref), "new_vs_old": errs(new, old.double()),
                 "argmax_new_ref": float((am(new) == am(ref)).double().mean()),
                 "argmax_old_ref": float((am(old) == am(ref)).double().mean()), "finite": bool(torch.isfinite(new).all())}
            res["acc"].append(r)
            print(json.dumps(r), flush=True)
            ok &= r["finite"] and r["new"]["rel_norm"] < 0.05
        # 3. row-count independence
        q0 = (torch.randn(HQ, HD, generator=g) * a.sharp).bfloat16()
        i0 = torch.randperm(a.smax, generator=g)[:TOPK]
        base = None
        for R in (1, 2, 3, 4, 6):
            for slot in range(R):
                q = (torch.randn(R, HQ, HD, generator=g) * a.sharp).bfloat16()
                idx = mk_idx(R)
                q[slot], idx[slot] = q0, i0
                it = rm((idx & 0xFFFFFFFF).view(1, 1, R, TOPK), ttnn.uint32)
                o = ttnn.to_torch(SA.attend(tile(q.reshape(1, 1, R, HQ * HD)), it, kvp, HQ)).reshape(R, HQ, HD)[slot]
                if base is None:
                    base = o
                same = bool(torch.equal(i16(o), i16(base)))
                r = {"R": R, "slot": slot, "bitwise_vs_R1": same}
                res["rows"].append(r)
                print(json.dumps(r), flush=True)
                ok &= same
    finally:
        RT.close_mesh(mesh)
    res["all_ok"] = ok
    print("all_ok", ok, flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
