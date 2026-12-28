# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""dsa_select.score and score_lanes, one device, simulator or card: the same bits as those that the first kernels, in C++, gave (recorded.py), of
all scores up to the search's end, and that end.

Forms: `sp` (the bucket is given), `rt` (worked out on the card), `paged` (rt with a pool, its blocks in another order), and `lanes` (up to four lanes
in one program). The keys have zeros, negative zeros and denormal numbers, some heads of some queries are 0. Rows of the tiles that aren't a lane's
have NaN, as L1 has before each launch, and the outputs' memory other bits.

TT_METAL_RUST_FLAGS=--wrong has to make it fail."""

import argparse
import json
import sys
import time

NAN = float("nan")


def main():
    from models.demos.blackhole.nc95.tools import recorded

    ap = argparse.ArgumentParser()
    ap.add_argument("--forms", nargs="*", default=["sp", "rt", "paged", "lanes"], choices=["sp", "rt", "paged", "lanes"])
    ap.add_argument("--keys", type=int, default=8192)
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3, 4, 7, 16])
    ap.add_argument("--positions", type=int, nargs="*", default=[5, 2047, 2100, 4095, 5000, 8191], help="of the first row")
    ap.add_argument("--lanes", nargs="*", default=["3000 8189", "7000 2100 100", "2545 4100 1000 8000", "8191 31 32 33"], help="the first rows' positions")
    ap.add_argument("--folder", help="of the records, instead of tools/recorded")
    ap.add_argument("--out", required=True)
    recorded.arguments(ap)
    a = ap.parse_args()
    recorded.FOLDER = a.folder or recorded.FOLDER
    import torch
    import ttnn

    from models.demos.blackhole.nc95.tt import paged as P
    from models.demos.blackhole.nc95.tt import runtime as R
    from models.demos.blackhole.nc95.tt.decode import bucket
    from models.demos.blackhole.nc95.tt.fused import dsa_select as DS
    from models.demos.blackhole.nc95.tt.fused import l1_fill

    records = recorded.Records("score", a.record, a.unrecorded)
    res, t0, S = {"args": vars(a), "ok": False, "results": []}, time.time(), a.keys
    mesh = R.open_mesh(1)
    g = torch.Generator().manual_seed(95)

    def up(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(x.contiguous(), dtype=dtype, layout=layout, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def rows_of(x, n):
        """n rows of a tile whose other rows are NaN"""
        full = torch.full((1, 1, 32, x.shape[-1]), NAN, dtype=x.dtype)
        full[0, 0, :n] = x
        return ttnn.reshape(up(full, ttnn.float32 if x.dtype == torch.float32 else ttnn.bfloat16), ttnn.Shape([1, 1, n, x.shape[-1]]), ttnn.Shape([1, 1, 32, -(-x.shape[-1] // 32) * 32]))

    keys = torch.randn(S, 128, generator=g)
    keys[torch.randperm(S, generator=g)[: S // 16]] = 0.0
    keys[torch.randperm(S, generator=g)[: S // 64]] = -0.0
    keys[torch.randperm(S, generator=g)[: S // 64]] *= 1e-39
    keys[torch.randperm(S, generator=g)[: S // 64]] *= 1e-19
    keys = keys.bfloat16()
    flat = up(keys.view(1, 1, S, 128)) if {"sp", "rt"} & set(a.forms) else None

    def queries(n):
        q = torch.randn(n, 512, generator=torch.Generator().manual_seed(n)).bfloat16()
        q[::2, 256:384] = 0.0
        q[1::3, 0:128] *= 1e-19
        w = torch.rand(n, 4, generator=torch.Generator().manual_seed(n + 100)) * 0.1
        return q, w

    def positions(p0, n):
        return torch.arange(p0, p0 + n, dtype=torch.float32).clamp(max=S - 1).view(n, 1)

    def case(form, n, firsts, run, inputs):
        """run(): [(scores, end)] of each lane, n rows each"""
        key = f"{form} {S} {n} {' '.join(map(str, firsts))}"
        old = [up(torch.full((1, 1, n, S), 0x7FC0, dtype=torch.int16).view(torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT) for _ in firsts]
        l1_fill.fill(mesh)
        for t in old:
            ttnn.deallocate(t)
        got, ends = [], []
        for x, e in run():
            ends.append(int(ttnn.to_torch(e).view(-1)[0]))
            got += [torch.tensor([ends[-1]]), ttnn.to_torch(x)[..., : ends[-1]].contiguous().view(torch.int16)]
            ttnn.deallocate(x), ttnn.deallocate(e)
        row = {"case": key, "ends": ends, "bits": records.same(key, inputs, got)}
        res["results"].append(row)
        print("CASE", row, f"{time.time() - t0:.0f}s", flush=True)

    try:
        for n in a.rows if set(a.forms) - {"lanes"} else []:
            q, w = queries(n)
            qt, wt = rows_of(q, n), rows_of(w, n)
            for p0 in a.positions:
                pos = positions(p0, n)
                pt = rows_of(pos, n)
                if "sp" in a.forms:
                    Sp = max(DS.TOPK, bucket(int(pos.max()) + 1, S))
                    case("sp", n, [p0], lambda: [DS.score(qt, wt, flat, pt, Sp)], [q, w, pos, keys])
                if "rt" in a.forms:
                    case("rt", n, [p0], lambda: [DS.score(qt, wt, flat, pt, S, rt=(pt, n, S))], [q, w, pos, keys])
                ttnn.deallocate(pt)
            ttnn.deallocate(qt), ttnn.deallocate(wt)
        if {"paged", "lanes"} & set(a.forms):
            bs, L = min(2048, S // 4), 4
            blocks = P.BlockPool(L * (S // bs) + 3, bs, order=7)
            for l in range(L):
                blocks.assign(l, S)
            width = P.table_width(S // bs)
            table = up(torch.tensor(blocks.table_rows(width), dtype=torch.int32).view(1, 1, P.TABLE_ROWS, width), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
            pool = torch.full((blocks.nblocks * bs, 128), NAN, dtype=torch.bfloat16)
            for l in range(L):  # each lane has the keys in another order
                for g0 in range(0, S, bs):
                    at = blocks.row(l, g0)
                    pool[at : at + bs] = keys.roll(l * 77, 0)[g0 : g0 + bs]
            pt = up(pool.view(1, 1, -1, 128))
            for n in a.rows:
                for firsts in ([[p] for p in a.positions] if "paged" in a.forms else []) + ([[int(p) for p in x.split()] for x in a.lanes] if "lanes" in a.forms else []):
                    many = len(firsts)
                    if many * n > 16:
                        continue
                    total = max(many * n, 5 + n if many == 1 and 5 + n <= 16 else 0)
                    q, w = queries(total)
                    at = total - n if many == 1 else 0  # a lane alone has the last rows
                    qt, wt, pos = rows_of(q, total), rows_of(w, total), [positions(p, n) for p in firsts]
                    pts = [rows_of(p, n) for p in pos]
                    lane = lambda i: (pts[i], (pts[i], n, S), P.PageView(table, (i + 1) % L, bs, S, width), at + i * n, n)  # noqa: E731,B023
                    if many == 1:
                        pf, rt, pv, row0, _ = lane(0)
                        case("paged", n, firsts, lambda: [DS.score(qt, wt, pt, pf, S, rt=rt, pv=pv, row0=row0, rows=n)], [q, w, *pos, keys])  # noqa: B023
                    else:
                        case("lanes", n, firsts, lambda: DS.score_lanes(qt, wt, pt, [lane(i) for i in range(many)]), [q, w, *pos, keys])  # noqa: B023
                    for t in (qt, wt, *pts):
                        ttnn.deallocate(t)
        res["programs"] = mesh.num_program_cache_entries()  # with those of the check itself
        res["ok"] = len(res["results"]) > 0 and all(r["bits"] for r in res["results"])
        records.close()
    finally:
        R.close_mesh(mesh)
        json.dump(res, open(a.out, "w"), indent=1)
    print("RESULT", "OK" if res["ok"] else "FAIL", len(res["results"]), "cases, different:", [r["case"] for r in res["results"] if not r["bits"]], flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
