# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N54 S1 kernel check (simulator x2 or a card): the PAGED forms against the flat programs, bitwise.

Pools of two lanes with PERMUTED, interleaved block ids (BlockPool order = seed; never the identity), garbage in every
pool row a lane does not own. Each case runs the flat program on flat lane caches and the paged program on the pools,
then compares every lane's logical rows (gathered through the host mirror) with the flat caches, and checks that the
pool rows no lane owns did not change. Cases:
- kv_write.run_lanes: 2 lanes x 3 verify rows, both crossing a block boundary (ik pool TILE, kvp pool RM, small K / V
  flat in the same program);
- kv_write.chunk_rows: a prefill chunk crossing blocks, with a continuation front (lo);
- kv_write.tile_rows + keep_front: the prefill ik write (tile rows across blocks) and a front;
- page_rows.translate + sparse_attend.attend (N43's sparse_sdpa): translated ids on the pool vs logical ids on the flat
  cache (sentinel tail included);
- negative control: one wrong table entry must break the kv_write and attend comparisons.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so TT_METAL_DISABLE_SFPLOADMACRO=1 python .../n54_paged_kernels_check.py --out r.json
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R

HD, IHD = 256, 128


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--rows", type=int, default=512, help="lane rows")
    ap.add_argument("--extra", type=int, default=3, help="pool blocks no lane owns")
    ap.add_argument("--seed", type=int, default=54)
    ap.add_argument("--cases", nargs="*", default=["writes", "attend", "score"])
    a = ap.parse_args()
    out = {"args": vars(a), "load_start": load_avg(), "cases": []}
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt import paged as P
    from models.demos.blackhole.nc95.tt.fused import kv_write, page_rows, sparse_attend

    bs, S = a.bs, a.rows
    nb_lane = S // bs
    pool = P.BlockPool(2 * nb_lane + a.extra + 1, bs, order=a.seed)
    for l in (0, 1):
        pool.assign(l, S)
    for l in (0, 1):
        assert pool.lanes[l] != sorted(pool.lanes[l]), "identity-like table"
    out["blocks"] = {l: pool.lanes[l] for l in (0, 1)}
    g = torch.Generator().manual_seed(a.seed)
    NBr = pool.nblocks * bs
    owned = sorted(pool.row(l, r) for l in (0, 1) for r in range(S))
    unowned = sorted(set(range(NBr)) - set(owned))
    rep = ttnn.ReplicateTensorToMesh(mesh)
    ok_all = True
    t0 = time.time()

    def up(x, dt=ttnn.bfloat16, lay=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(x.contiguous(), dtype=dt, layout=lay, device=mesh, mesh_mapper=rep,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def cards(t):
        return [ttnn.to_torch(x) for x in ttnn.get_device_tensors(t)]

    def logical(poolt, lane):  # [1, 1, S, w] of lane rows, per card
        idx = torch.tensor([pool.row(lane, r) for r in range(S)])
        return [c[:, :, idx] for c in cards(poolt)]

    def check(name, flats, pools, extra=None):
        """flats: {lane: flat tensor}, pools: pool tensor; same values per card"""
        nonlocal ok_all
        c = {"case": name}
        for l, ft in flats.items():
            c[f"lane{l}"] = [bool(torch.equal(x, y)) for x, y in zip(cards(ft), logical(pools, l))]
        c["unowned_kept"] = [bool(torch.equal(x[:, :, unowned], y[:, :, unowned]))
                             for x, y in zip(cards(pools), extra)] if extra is not None else None
        c["ok"] = all(all(v) for k, v in c.items() if k.startswith("lane")) and (extra is None or all(c["unowned_kept"]))
        ok_all &= c["ok"]
        out["cases"].append(c)
        print(json.dumps(c), flush=True)
        return c["ok"]

    try:
        flat_kvp = {l: torch.randn(1, 1, S, 2 * HD, generator=g).bfloat16() for l in (0, 1)}
        flat_ik = {l: torch.randn(1, 1, S, IHD, generator=g).bfloat16() for l in (0, 1)}
        pool_kvp = torch.randn(1, 1, NBr, 2 * HD, generator=g).bfloat16()
        pool_ik = torch.randn(1, 1, NBr, IHD, generator=g).bfloat16()
        for l in (0, 1):
            for r in range(S):
                pool_kvp[0, 0, pool.row(l, r)] = flat_kvp[l][0, 0, r]
                pool_ik[0, 0, pool.row(l, r)] = flat_ik[l][0, 0, r]

        def mk_pools():
            return up(pool_kvp, lay=ttnn.ROW_MAJOR_LAYOUT), up(pool_ik)

        width = P.table_width(nb_lane)
        tab = torch.tensor(pool.table_rows(width), dtype=torch.int32).view(1, 1, P.TABLE_ROWS, width)
        table = up(tab, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        bad = tab.clone()
        bad[0, 0, :, [0, 1]] = bad[0, 0, :, [1, 0]]
        table_bad = up(bad, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        pv = {l: P.PageView(table, l, bs, S, width, pool) for l in (0, 1)}
        pv_bad = {l: P.PageView(table_bad, l, bs, S, width, pool) for l in (0, 1)}

        if "writes" in a.cases:
            # --- kv_write.run_lanes: 2 lanes x 3 rows, each crossing a block boundary
            Rr = 3
            p0, p1 = bs - 2, 3 * bs - 1
            k = up(torch.randn(1, 1, 2 * Rr, HD, generator=g))
            v = up(torch.randn(1, 1, 2 * Rr, HD, generator=g))
            ki = up(torch.randn(1, 1, 2 * Rr, IHD, generator=g))
            pos = {0: up(torch.tensor([p0], dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
                   1: up(torch.tensor([p1], dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)}
            small = {l: (up(torch.zeros(1, 1, S, HD)), up(torch.zeros(1, 1, S, HD))) for l in (0, 1)}
            small_p = {l: (up(torch.zeros(1, 1, S, HD)), up(torch.zeros(1, 1, S, HD))) for l in (0, 1)}
            fk = {l: up(flat_kvp[l], lay=ttnn.ROW_MAJOR_LAYOUT) for l in (0, 1)}
            fi = {l: up(flat_ik[l]) for l in (0, 1)}
            kv_write.run_lanes([([(k, small[l][0]), (v, small[l][1]), (ki, fi[l]), (v, fk[l], 0), (k, fk[l], 2 * HD)],
                                 pos[l], l * Rr) for l in (0, 1)], Rr)
            for tag, views in (("", pv), ("_neg", pv_bad)):
                pk, pi = mk_pools()
                kv_write.run_lanes([([(k, small_p[l][0]), (v, small_p[l][1]), (ki, pi, None, views[l]),
                                      (v, pk, 0, views[l]), (k, pk, 2 * HD, views[l])], pos[l], l * Rr) for l in (0, 1)], Rr)
                if tag:
                    c = {"case": "run_lanes_neg", "differs": not all(
                        torch.equal(x, y) for l in (0, 1) for x, y in zip(cards(fk[l]), logical(pk, l)))}
                    c["ok"] = c["differs"]
                    ok_all &= c["ok"]
                    out["cases"].append(c)
                    print(json.dumps(c), flush=True)
                    continue
                check("run_lanes_kvp", fk, pk, cards(up(pool_kvp, lay=ttnn.ROW_MAJOR_LAYOUT)))
                check("run_lanes_ik", fi, pi, cards(up(pool_ik)))
                c = {"case": "run_lanes_small", "ok": all(torch.equal(x, y) for l in (0, 1) for i in (0, 1)
                                                          for x, y in zip(cards(small[l][i]), cards(small_p[l][i])))}
                ok_all &= c["ok"]
                out["cases"].append(c)
                print(json.dumps(c), flush=True)

            # --- chunk_rows: prefill rows [pos, pos + T) of lane 1 with a front (lo), crossing blocks
            T, cpos, lo = 160, 2 * bs, 7  # 160 rows from 128: blocks 2, 3, 4
            kc = up(torch.randn(1, 1, T, HD, generator=g))
            vc = up(torch.randn(1, 1, T, HD, generator=g))
            fk1 = up(flat_kvp[1], lay=ttnn.ROW_MAJOR_LAYOUT)
            kv_write.chunk_rows(kc, vc, fk1, cpos, T - 5, lo=lo)
            pk, _ = mk_pools()
            kv_write.chunk_rows(kc, vc, pk, cpos, T - 5, lo=lo, pv=pv[1])
            check("chunk_rows", {1: fk1}, pk, cards(up(pool_kvp, lay=ttnn.ROW_MAJOR_LAYOUT)))

            # --- tile_rows + keep_front: the prefill ik write of lane 0 (front 5 rows kept from the cache)
            xi = torch.randn(1, 1, T, IHD, generator=g)
            xf, xp = up(xi), up(xi)
            fi0 = up(flat_ik[0])
            kv_write.keep_front(xf, fi0, cpos, 5)
            kv_write.tile_rows(xf, fi0, cpos, T)
            _, pi = mk_pools()
            kv_write.keep_front(xp, pi, cpos, 5, pv=pv[0])
            kv_write.tile_rows(xp, pi, cpos, T, pv=pv[0])
            check("keep_front_tile_rows", {0: fi0}, pi, cards(up(pool_ik)))
            c = {"case": "keep_front_x", "ok": all(torch.equal(x, y) for x, y in zip(cards(xf), cards(xp)))}
            ok_all &= c["ok"]
            out["cases"].append(c)
            print(json.dumps(c), flush=True)

        if "attend" in a.cases:
            # --- translate + sparse_attend (sparse_sdpa key splits) on the pool vs the flat cache
            Ra = 3
            q = up(torch.randn(1, 1, Ra, 4 * HD, generator=g))  # hq = 4 heads on this card
            for lane in (0, 1):
                ids = torch.full((1, 1, Ra, 2048), 0xFFFFFFFF, dtype=torch.int64)
                for r in range(Ra):
                    n = [S, 300, 37][r]  # live ids, sentinel tail
                    ids[0, 0, r, :n] = torch.randperm(S, generator=g)[:n]
                idx_f = up(ids.to(torch.int64), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
                fkl = up(flat_kvp[lane], lay=ttnn.ROW_MAJOR_LAYOUT)
                ref = sparse_attend.attend(q, idx_f, fkl, 4)
                pk, _ = mk_pools()
                for tag, view in (("", pv[lane]), ("_neg", pv_bad[lane])):
                    idx_p = up(ids.to(torch.int64), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
                    page_rows.translate(idx_p, view)
                    host = ids.clone()
                    for r in range(Ra):
                        for j in range(2048):
                            gg = int(ids[0, 0, r, j])
                            if gg != 0xFFFFFFFF:
                                e = bad[0, 0, lane] if tag else tab[0, 0, lane]
                                host[0, 0, r, j] = int(e[gg // bs]) * bs + gg % bs
                    got_ids = [x.to(torch.int64) & 0xFFFFFFFF for x in cards(idx_p)]
                    o = sparse_attend.attend(q, idx_p, pk, 4)
                    same = [bool(torch.equal(x, y)) for x, y in zip(cards(ref), cards(o))]
                    c = {"case": f"translate_attend{tag}", "lane": lane, "ids_host": [bool(torch.equal(x, host)) for x in got_ids],
                         "attend_equal": same}
                    c["ok"] = all(c["ids_host"]) and (all(same) if not tag else not all(same))
                    ok_all &= c["ok"]
                    out["cases"].append(c)
                    print(json.dumps(c), flush=True)
        # --- dsa_select.score (decode / verify indexer score) on the pool vs the flat cache: lanes of 2048 rows (the
        # score's smallest bucket), R = 3 rows, compiled and run-time (N52 rt) widths, plus the swapped-table control
        if "score" in a.cases:
            from models.demos.blackhole.nc95.tt.fused import dsa_select as DS

            S2 = 2048
            pool2 = P.BlockPool(2 * (S2 // bs) + a.extra + 1, bs, order=a.seed + 1)
            for l in (0, 1):
                pool2.assign(l, S2)
            NB2 = pool2.nblocks * bs
            w2 = P.table_width(S2 // bs)
            tab2 = torch.tensor(pool2.table_rows(w2), dtype=torch.int32).view(1, 1, P.TABLE_ROWS, w2)
            bad2 = tab2.clone()
            bad2[0, 0, :, [3, 4]] = bad2[0, 0, :, [4, 3]]
            t2, t2b = up(tab2, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT), up(bad2, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
            ikf = {l: torch.randn(1, 1, S2, IHD, generator=g).bfloat16() for l in (0, 1)}
            ikp = torch.randn(1, 1, NB2, IHD, generator=g).bfloat16()
            for l in (0, 1):
                ikp[0, 0, torch.tensor([pool2.row(l, r) for r in range(S2)])] = ikf[l][0, 0]
            ikp_d = up(ikp)
            Rs = 3
            qi = up(torch.randn(1, 1, Rs, 512, generator=g))
            wts = up(torch.rand(1, 1, Rs, 4, generator=g) * 0.1, ttnn.float32)
            for lane, p0 in ((0, 1500), (1, 2040 - Rs)):
                pos_f = up(torch.arange(p0, p0 + Rs, dtype=torch.float32).view(1, 1, Rs, 1), ttnn.float32)
                ikf_d = up(ikf[lane])
                for form, rt in (("compiled", None), ("rt", (pos_f, Rs, S2))):
                    ref = DS.score(qi, wts, ikf_d, pos_f, S2, rt=rt)
                    for tag, tt in (("", t2), ("_neg", t2b)):
                        got = DS.score(qi, wts, ikp_d, pos_f, S2, rt=rt, pv=P.PageView(tt, lane, bs, S2, w2, pool2))
                        eq = [[bool(torch.equal(x.view(torch.int16) if x.dtype == torch.bfloat16 else x,
                                                y.view(torch.int16) if y.dtype == torch.bfloat16 else y))
                               for x, y in zip(cards(r_), cards(g_))] for r_, g_ in zip(ref, got)]
                        c = {"case": f"score_{form}{tag}", "lane": lane, "p0": p0, "scores_equal": eq[0], "bound_equal": eq[1]}
                        c["ok"] = (all(eq[0]) and all(eq[1])) if not tag else not all(eq[0])
                        ok_all &= c["ok"]
                        out["cases"].append(c)
                        print(json.dumps(c), flush=True)
    finally:
        R.close_mesh(mesh)
    out.update(ok=ok_all, wall_s=round(time.time() - t0, 1), load_end=load_avg())
    json.dump(out, open(a.out, "w"), indent=1)
    print("N54 paged kernels:", "PASS" if ok_all else "FAIL", flush=True)
    raise SystemExit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
