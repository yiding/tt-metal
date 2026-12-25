# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N38 S2 check: tt/fused/moe_route's ROUTE_REMAP build against the default build (one device; simulator or card).

Forms: the N40 multi-core form (--cores 16; with and without the dense weights) and the single-core form (--cores 1).
Per (form, rows T, card offset):
  * identity table (probe mode: this card's 256 experts at slots gid - off, the rest NOT_CACHED): w, ids, ws are
    bitwise the default build's of the same form;
  * a random partial table (some experts NOT_CACHED, the rest at random distinct slots, in table row 1 of 3) and an
    all-NOT_CACHED row: ids / ws are the host remap (expert_cache.remap_reference) of the record's ids and weights, w is
    the default's;
  * the record (pre-filled with -1 words each run): global ids == the torch top-k, weights == the single-core default
    build's dense w[t, gid], lat rows == the lat input (bitwise), the padding zero.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n38_route_remap_check.py
"""

import argparse
import json
import sys

import torch

from models.demos.blackhole.nc95.tt import expert_cache as EC
from models.demos.blackhole.nc95.tt import runtime as R

EA, K, SCALE, E, L = 512, 10, 3.16, 256, 768


def tables(off: int):
    """uint16 table rows [1, 3, 512] for the card at off: 0 identity (probe), 1 random partial, 2 all NOT_CACHED."""
    card = off // E
    ident = torch.as_tensor(EC.card_rows({e: e % E for e in range(EA)}, 2)[card]).to(torch.int64)
    rng = torch.Generator().manual_seed(11 + card)
    part = torch.full((EA,), EC.NOT_CACHED, dtype=torch.int64)
    keep = torch.randperm(E, generator=rng)[:85] + off
    part[keep] = torch.randperm(85, generator=rng)
    none = torch.full((EA,), EC.NOT_CACHED, dtype=torch.int64)
    return torch.stack([ident, part, none]).to(torch.int32).reshape(1, 3, EA)


def check(ttnn, moe_route, x, cores: int, dense: bool):
    """One form against its default build for the three table rows; returns the result rows."""
    T, off = x["T"], x["off"]
    w0, i0, s0 = moe_route.run(x["lg"], x["bias_rep"], x["card_off"], k=K, e_local=E, scale=SCALE, cores=cores,
                               dense=dense)
    w0h = ttnn.to_torch(w0).float().reshape(T, EA) if w0 is not None else None
    i0h = ttnn.to_torch(i0).to(torch.int64).flatten()
    s0h = ttnn.to_torch(s0).float().flatten()
    rec = x["rec"]
    RW = int(tuple(rec.shape)[-1])
    out = []
    for row, name in ((0, "identity"), (1, "partial"), (2, "none")):
        fill = ttnn.from_torch(torch.full((1, 1, 1, RW), -1, dtype=torch.int32), dtype=ttnn.uint32,
                               layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(fill, rec)
        rm = moe_route.Remap(x["table"], row, rec, x["lat"])
        w1, i1, s1 = moe_route.run(x["lg"], x["bias_rep"], x["card_off"], k=K, e_local=E, scale=SCALE, cores=cores,
                                   dense=dense, remap=rm)
        i1h = ttnn.to_torch(i1).to(torch.int64).flatten()
        s1h = ttnn.to_torch(s1).float().flatten()
        words = ttnn.to_torch(rec).to(torch.int32).flatten()
        gid, wt, lt = moe_route.unpack_record(words, T, K, L)
        r = {"cores": moe_route.mc_cores(EA // 32, cores), "dense": dense, "rows": T, "off": off, "table": name}
        if dense:
            w1h = ttnn.to_torch(w1).float().reshape(T, EA)
            r["w_equal"] = bool(torch.equal(w0h, w1h))
            r["w_equal_single"] = bool(torch.equal(w1h, x["wrh"]))
        else:
            r["w_none"] = w1 is None
        r["rec_ids_vs_torch"] = bool(torch.equal(gid, x["ki"]))
        r["rec_w_equal"] = bool(torch.equal(wt, torch.gather(x["wrh"], 1, gid)))
        r["rec_lat_equal"] = bool(torch.equal(lt.view(torch.int16), x["lat_h"].reshape(T, L).view(torch.int16)))
        r["rec_pad_zero"] = bool((words[2 * T * K + T * L // 2 :] == 0).all())
        ref_ids, ref_ws = EC.remap_reference(x["tab_h"][0, row].reshape(1, EA).numpy(), 0, gid.reshape(-1).numpy(),
                                             wt.reshape(-1).numpy())
        r["ids_equal_ref"] = bool(torch.equal(i1h, torch.as_tensor(ref_ids).to(torch.int64).flatten()))
        r["ws_equal_ref"] = bool(torch.equal(s1h, torch.as_tensor(ref_ws).float().flatten()))
        if name == "identity":
            r["ids_equal_default"] = bool(torch.equal(i0h, i1h))
            r["ws_equal_default"] = bool(torch.equal(s0h.view(torch.int32), s1h.view(torch.int32)))
        r["ok"] = all(v for kk, v in r.items() if isinstance(v, bool) and kk != "dense")
        print(json.dumps(r), flush=True)
        out.append(r)
        for t in (w1, i1, s1):
            if t is not None:
                ttnn.deallocate(t)
    for t in (w0, i0, s0):
        if t is not None:
            ttnn.deallocate(t)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 2, 3, 6, 16])
    ap.add_argument("--offs", type=int, nargs="*", default=[0, 256])
    ap.add_argument("--cores", type=int, nargs="*", default=[16, 1])
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import moe_route

    g = torch.Generator().manual_seed(3)
    bias_h = torch.randn(EA, generator=g) * 0.05
    bias_rep = moe_route.replicate_rows(bias_h, mesh)
    res = []
    try:
        for off in a.offs:
            ot = torch.zeros(1, 1, 1, 8, dtype=torch.int32)
            ot[0, 0, 0, 0] = off
            card_off = ttnn.from_torch(ot, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh)
            tab_h = tables(off)
            table = ttnn.from_torch(tab_h, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh)
            for T in a.rows:
                lg_h = torch.randn(1, 1, T, EA, generator=g) * 2
                lg = ttnn.from_torch(lg_h, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh)
                lat_h = torch.randn(1, 1, T, L, generator=g).to(torch.bfloat16)
                lat = ttnn.from_torch(lat_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh)
                RW = moe_route.record_words(T, K, L)
                rec = ttnn.from_torch(torch.zeros(1, 1, 1, RW, dtype=torch.int32), dtype=ttnn.uint32,
                                      layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh)
                # the dense reference: the single-core default build
                wr, ir, sr = moe_route.run(lg, bias_rep, card_off, k=K, e_local=E, scale=SCALE, cores=1)
                wrh = ttnn.to_torch(wr).float().reshape(T, EA)
                for t in (wr, ir, sr):
                    ttnn.deallocate(t)
                s64 = torch.sigmoid(lg_h.double()).reshape(T, EA)
                _, ki = (s64 + bias_h.double()).topk(K, dim=-1)
                x = dict(T=T, off=off, lg=lg, bias_rep=bias_rep, card_off=card_off, table=table, tab_h=tab_h, lat=lat,
                         lat_h=lat_h, rec=rec, wrh=wrh, ki=ki)
                for cores in a.cores:
                    for dense in ((True, False) if cores > 1 else (True,)):
                        res += check(ttnn, moe_route, x, cores, dense)
                for t in (lg, lat, rec):
                    ttnn.deallocate(t)
    finally:
        R.close_mesh(mesh)
    ok = bool(res) and all(r["ok"] for r in res)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    print(f"{sum(r['ok'] for r in res)}/{len(res)}", "PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
