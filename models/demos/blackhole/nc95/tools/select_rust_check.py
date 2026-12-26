# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The DSA selection's Rust kernel (tt/fused/dsa_select/kernels/select.rs) against the host (deal.py): for each number of
lanes and rows one program, with many sets of positions one after the other.

On the cards: up to 65,536 positions each row has to be `in_order`'s, above `judge` compares. After each row's position are
scores that would win, and after the table's valid entries others' blocks, so a row that uses them is wrong.
The simulator can't sort. There (--unsorted) each row has to be its first chunk's numbers, with marks and pool rows: that
shows what the cores send each other, the marks and the page table, not the merges.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_RUST_TOOLCHAIN=DIR PYTHONPATH=$PWD:DIR/python \
        python models/demos/blackhole/nc95/tools/select_rust_check.py --unsorted --out x.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from types import SimpleNamespace

import torch

from models.demos.blackhole.nc95.tt import runtime as R
from models.demos.blackhole.nc95.tt.fused.dsa_select import deal as D
from models.demos.blackhole.nc95.tools.select_deal_check import sets

BLOCKS, TABLE = 256, 128
KINDS = ("many", "few", "none")  # different scores; about 40 of them; all minus infinity


def scores(position, width, kind, g):
    """bf16 bits (int16) of a row: a tenth of them minus infinity, and after the position infinity"""
    if kind == "none":
        x = torch.full((width,), -float("inf"))
    else:
        x = torch.randn(width, generator=g) if kind == "many" else torch.randint(-20, 20, (width,), generator=g).float()
        x[torch.rand(width, generator=g) < 0.1] = -float("inf")
    x[position + 1 :] = float("inf")
    return x.bfloat16()


def unsorted(bits, position, table):
    """What the kernel gives without its sort: number i at place i of the first chunk, marked if the score that is there in
    Dst (counted down the columns, of which `stamp` has the rule) is minus infinity."""
    n = min(position + 1, D.K)
    at = torch.full((D.K,), D.NEG_INF)
    at[:n] = bits[:n].to(torch.int64) & 0xFFFF
    p = torch.arange(D.K)
    place = (p >> 4 & 15) | (p >> 8 & 1) << 4 | (p >> 9 & 1) << 5 | (p >> 10) << 6 | (p & 15) << 7
    want = torch.arange(D.K)
    want[place[at == D.NEG_INF]] = D.NONE
    return D.pooled(want, table)


def back(rows, table):
    """rows of the pool -> positions, or None if one is in no block of the lane"""
    of = torch.full((BLOCKS,), -1)
    of[table] = torch.arange(len(table))
    valid = rows != D.NONE
    b = of[(rows >> 11).clamp(0, BLOCKS - 1)]
    if bool((valid & ((b < 0) | (rows >> 11 >= BLOCKS))).any()):
        return None
    return torch.where(valid, b << 11 | rows & 2047, D.NONE)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--unsorted", action="store_true", help="for the simulator")
    ap.add_argument("--sets", type=int, default=4, help="for each number of lanes and rows")
    ap.add_argument("--lanes", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 3])
    ap.add_argument("--positions", type=int, nargs="+", action="append", default=[], help="a set, instead of random ones")
    ap.add_argument("--width", type=int, default=262144)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--plant", action="store_true", help="expect two swapped entries of the page table: has to fail")
    a = ap.parse_args(argv)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused.dsa_select import rust as SR

    SR.helper()
    res = {"args": vars(a), "cases": [], "error": None}
    mesh = R.open_mesh(1)
    try:
        for lanes in a.lanes:
            for rows in a.rows:
                r, g = random.Random(f"{a.seed} {lanes} {rows}"), torch.Generator().manual_seed(a.seed * 100 + lanes * 10 + rows)
                rm = lambda x, t: ttnn.from_torch(x, dtype=t, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh)  # noqa: E731
                table = torch.stack([torch.randperm(BLOCKS, generator=g)[:TABLE] for _ in range(lanes + 1)])
                tt = rm(table.view(1, 1, lanes + 1, TABLE).int(), ttnn.int32)
                # As in the model: each lane has a row of the table, here in reverse, and two lanes share an output.
                pages = [lanes - l for l in range(lanes)]
                pos = [rm(torch.zeros(1, dtype=torch.int32), ttnn.int32) for _ in range(lanes)]
                sc = [rm(torch.zeros(1, 1, rows, a.width).bfloat16(), ttnn.bfloat16) for _ in range(lanes)]
                outs = lambda: [rm(torch.zeros(1, 1, rows * min(2, lanes - i), D.K, dtype=torch.int32), ttnn.uint32) for i in range(0, lanes, 2)]
                arg = lambda: [(sc[l], pos[l], SimpleNamespace(table=tt, lane=pages[l], width=TABLE), out[l // 2], l % 2 * rows) for l in range(lanes)]
                todo = [[min(p, a.width - rows) for p in x] for x in a.positions if len(x) == lanes] or sets(lanes, a.sets, rows, r)
                todo = [[min(p, a.width - rows) for p in x] for x in todo]
                out, old = outs(), None
                wrong, t0, before = 0, time.perf_counter(), mesh.num_program_cache_entries()
                for n, ps in enumerate(todo):
                    kinds = [r.choice(KINDS[:2]) if r.random() < 0.9 else "none" for _ in range(lanes)]
                    x = [torch.stack([scores(p + i, a.width, k, g) for i in range(rows)]) for p, k in zip(ps, kinds)]
                    for l in range(lanes):
                        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([ps[l]], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT), pos[l])
                        ttnn.copy_host_to_device_tensor(ttnn.from_torch(x[l].view(1, 1, rows, a.width), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT), sc[l])
                    old, out = out, outs()  # another address than in the last set
                    SR.run(arg(), mesh=mesh, defines=[("unsorted", "1")] if a.unsorted else [])
                    got = torch.cat([ttnn.to_torch(o).to(torch.int64).view(-1, D.K) & D.NONE for o in out])
                    for l in range(lanes):
                        t = table[pages[l]].clone()
                        if a.plant:
                            t[[0, 1]] = t[[1, 0]]
                        for i in range(rows):
                            bits, row, p = x[l][i].view(torch.int16), got[l * rows + i], ps[l] + i
                            if a.unsorted:
                                bad = int((row != unsorted(bits, p, t)).sum())
                                why = f"{bad} places differ" if bad else None
                            else:
                                ids = back(row, t)
                                why = "a row of another lane's block" if ids is None else D.judge(ids, bits, p)
                            if why:
                                wrong += 1
                                if wrong <= 3:
                                    print("WRONG", ps, kinds, "lane", l, "row", i, why, flush=True)
                res["cases"].append({"lanes": lanes, "rows": rows, "sets": len(todo), "wrong": wrong, "programs": mesh.num_program_cache_entries() - before,
                                     "s": round(time.perf_counter() - t0, 1), "positions": todo})
                print("CASE", {k: v for k, v in res["cases"][-1].items() if k != "positions"}, flush=True)
    except Exception as e:  # noqa: BLE001 (recorded; exit 3)
        import traceback

        res["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        R.close_mesh(mesh)
    ran = len(res["cases"]) == len(a.lanes) * len(a.rows)
    res["ok"] = res["error"] is None and ran and all(c["wrong"] == 0 and c["programs"] <= 1 for c in res["cases"])
    json.dump(res, open(a.out, "w"), indent=1)
    print("select_rust_check ok", res["ok"], flush=True)
    return 0 if res["ok"] else 3


if __name__ == "__main__":
    sys.exit(main())
