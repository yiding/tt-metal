# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""moe_grouped.routed() with an expert cache (tt/short_pass.py), on the simulator or cards: bit for bit what the ordinary call gives for the pairs whose expert
is in the cache, plus the host's rows.

--cases are front : tokens that count : rows of the form, one after the other, so that kept programs get other sizes. For each the ordinary call gives the
sorted rows of all pairs. From those the host adds, in fp32, its row and then the token's slots that are in the cache, in their order. The cached call's rows
have to have these bits, and all rows in front or behind have to be 0. --hold: how many of the 512 experts the cache has, in this order for the cases: 256 as
served, 512 (the host has nothing to do), 8 (most tokens have no slot), 0.

The host's rows are NaN where nothing may read them: for tokens that have all slots, in front, and behind. The table is random, and its other rows are rubbish.
Slots without an expert have NaN weights. --poison: before each program all free L1 is filled, with NaN, 0 or ones in turn.
--plant: two experts of the cache have each other's place in the table, which has to be noticed. (TT_METAL_RUST_FLAGS=--wrong would be in both calls.)

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_RUST_TOOLCHAIN=DIR PYTHONPATH=$PWD:DIR/python \\
        python models/demos/blackhole/nc95/tools/moe_grouped_rust_cached.py --cases 0:20:32 5:40:64 --out x.json
"""

import argparse
import json
import sys
from types import SimpleNamespace

import numpy as np
import torch

from models.demos.blackhole.nc95.tools.moe_grouped_rust_check import EXPERTS, NONE, ROUTES, routes
from models.demos.blackhole.nc95.tools.moe_grouped_rust_routed import FEW, poisoned
from models.demos.blackhole.nc95.tt import runtime as R

AWAY, LINES, ENTRY = 0xFFFF, 3, 1  # LINES: rows of the table, ENTRY: the layer's


def table_of(hold, slots, rng):
    """[512] slots of the experts, or AWAY. Slot s has the weights of the experts e with e % FEW == s % FEW."""
    table = np.full(EXPERTS, AWAY, np.int64)
    for i in range(FEW):
        experts, places = (np.arange(i, n, FEW) for n in (EXPERTS, slots))
        n = hold // FEW
        table[rng.permutation(experts)[:n]] = rng.permutation(places)[:n]
    return table


def expected(ids, table, row_map, sorted_, host, front, real):
    """(the rows, which of the host's rows are read)"""
    here = table[ids] != AWAY
    here[:front] = here[real:] = False
    need = ~here.all(1)
    need[:front] = need[real:] = False
    out = np.where(need[:, None], host, np.float32(0))
    for j in range(ids.shape[1]):
        have = here[:, j] & (row_map[:, j] != NONE)
        assert (have == here[:, j]).all()
        out = out + np.where(have[:, None], sorted_[np.where(have, row_map[:, j], 0)], np.float32(0))
    return out, need


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="*", default=["0:20:32", "5:40:64"])
    ap.add_argument("--hold", type=int, nargs="*", default=[256, 512, 8, 0])
    ap.add_argument("--routes", default="mixed", choices=ROUTES)
    ap.add_argument("--tp", type=int, default=1, choices=[1, 2])
    ap.add_argument("--format", choices=["bf4", "bf8"], default="bf4")
    ap.add_argument("--poison", action="store_true")
    ap.add_argument("--plant", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import moe_grouped as MG, xlayout as XL

    mesh, res = R.open_mesh(a.tp), {"args": vars(a), "runs": [], "ok": False}
    try:
        rng, g = np.random.default_rng(a.seed), torch.Generator().manual_seed(a.seed)
        same = ttnn.ReplicateTensorToMesh(mesh)
        dev = lambda x, dt, lay=ttnn.TILE_LAYOUT: ttnn.from_torch(x.contiguous(), dtype=dt, layout=lay, mesh_mapper=same, device=mesh)  # noqa: E731
        rows_of = lambda x: ttnn.to_torch(ttnn.get_device_tensors(x)[a.tp - 1])  # noqa: E731
        few = [dev(torch.randn(1, FEW, *shape, generator=g) * 0.05, ttnn.bfloat8_b if a.format == "bf8" else ttnn.bfloat4_b) for shape in ((MG.LATENT, MG.HIDDEN), (MG.HIDDEN, MG.LATENT))]

        def banked(n):
            out = []
            for x, q in zip(few, (1, 2)):
                every = ttnn.concat([x] * (n // FEW), dim=1)
                out.append(XL.Banked(*XL.relayout(every, 1, q, 0)))
                ttnn.deallocate(every)
            return out

        whole, slots = banked(EXPERTS), banked(256)
        first, added = {}, 0  # only the first call with each layout of the weights may add programs
        for case in a.cases:
            front, real, T = (int(x) for x in case.split(":"))
            ids = routes(a.routes, T, rng)
            lat = dev((torch.randn(1, 1, T, MG.LATENT, generator=g) * 2.0).bfloat16(), ttnn.bfloat16)
            idx = dev(torch.from_numpy(ids).int().view(1, 1, T, -1), ttnn.uint32)
            weight = dev(torch.rand(1, 1, T, EXPERTS, generator=g) * 0.5 + 0.05, ttnn.float32)
            keep = {}
            ttnn.deallocate(MG.routed(lat, idx, weight, *whole, clamp=16.0, real=real, keep=keep))
            d = keep["dispatch"]
            row_map = (rows_of(d.row_map).to(torch.int64) & NONE).numpy().reshape(T, -1)
            sorted_ = rows_of(keep["sorted"]).numpy().reshape(-1, MG.LATENT)
            for x in (keep["sorted"], d.row_map, d.sorted_tokens, d.schedule):
                ttnn.deallocate(x)
            for hold in a.hold:
                table = table_of(hold, 512 if hold > 256 else 256, rng)
                host = rng.standard_normal((T, MG.LATENT), np.float32)
                want, need = expected(ids, table, row_map, sorted_, host, front, real)
                host[~need] = np.nan
                if a.plant:
                    x = next(e for e in ids[front] if table[e] != AWAY)
                    y = next(e for e in np.flatnonzero(table != AWAY) if e % FEW != x % FEW)
                    table[[x, y]] = table[[y, x]]
                lines = rng.integers(0, 1 << 16, (LINES, EXPERTS))
                lines[ENTRY] = table
                said = []
                cached = SimpleNamespace(table=dev(torch.from_numpy(lines).int().view(1, LINES, EXPERTS), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT), entry=ENTRY, front=front, real=real,
                                         host=dev(torch.full((1, 1, T, MG.LATENT), float("nan")), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT), start=lambda *x: said.append(len(x)))

                def finish():
                    said.append("finish")
                    ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.from_numpy(host).view(1, 1, T, -1), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=same), cached.host)

                cached.finish, bad = finish, {}
                before = mesh.num_program_cache_entries()
                with poisoned(mesh, a.poison):
                    o = MG.routed(lat, idx, weight, *(whole if hold > 256 else slots), clamp=16.0, real=real, cached=cached)
                new = mesh.num_program_cache_entries() - before
                added += new if first.setdefault(hold > 256, len(res["runs"])) != len(res["runs"]) else 0
                got = rows_of(o).numpy().reshape(T, -1)
                for x in (o, cached.table, cached.host):
                    ttnn.deallocate(x)
                if n := int((got.view(np.uint32) != want.view(np.uint32)).sum()):
                    bad["bits"] = n
                if not np.isfinite(got).all():
                    bad["not finite"] = int((~np.isfinite(got)).sum())
                if n := int((np.delete(got, slice(front, real), 0).view(np.uint32) != 0).sum()):
                    bad["rows that don't count"] = n
                if said != [3, "finish"]:
                    bad["calls"] = said
                res["runs"].append({"case": case, "hold": hold, "of the host": int(need.sum()), "numbers": got.size, "new programs": new, "bad": bad})
                print("RUN", json.dumps(res["runs"][-1]), flush=True)
            for x in (lat, idx, weight):
                ttnn.deallocate(x)
        res["ok"] = bool(res["runs"]) and all(bool(r["bad"]) == a.plant for r in res["runs"]) and not added
    finally:
        R.close_mesh(mesh)
        json.dump(res, open(a.out, "w"), indent=1)
    print("OK" if res["ok"] else "FAIL", sum(r["numbers"] for r in res["runs"]), "numbers", flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
