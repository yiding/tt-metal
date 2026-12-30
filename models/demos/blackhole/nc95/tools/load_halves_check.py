# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The exchange at load (MoELayer._halves) on two cards: every byte that a card has afterwards against the host's reordering of the files' tiles.

Without --names: random matrices of --experts experts per card (simulator or cards). With --names (L20.moe ...): the model's own files,
whole layers, and how long the load and the exchange take (cards). For a layer that also has banked files, those are read as the expert
cache reads them and must have the same bytes too.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so python models/demos/blackhole/nc95/tools/load_halves_check.py --out f.json
"""

import argparse
import json
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import banked_host as BH
from models.demos.blackhole.nc95.tt import runtime as R


def want(shards, kind, bits=4):
    """Each card's bank buffer, from the tiles of whole experts [experts, rows, columns, bytes of a tile], card after card"""
    lay = BH.matrix_layout(kind, 1, bits)
    every = np.concatenate([s.reshape(-1, lay.KT, lay.NT, lay.tile_bytes) for s in shards])
    for c in range(BH.CARDS):
        half = np.split(every, BH.CARDS, axis=2 if kind == "w1" else 1)[c]
        yield BH.banked_image(np.ascontiguousarray(half), BH.half_layout(kind, len(every), bits)).reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts", type=int, default=4, help="of a card's file, without --names")
    ap.add_argument("--format", choices=["bf4", "bf8"], default="bf4", help="of the experts' weights")
    ap.add_argument("--names", nargs="*", default=[])
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--wrong", action="store_true", help="two tiles of the expected bytes change places: the check must notice it")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt import cache_manager as CM
    from models.demos.blackhole.nc95.tt import weights
    from models.demos.blackhole.nc95.tt.fused import xcache as XC
    from models.demos.blackhole.nc95.tt.moe import MoELayer

    bits = weights.C.EXPERT_BITS[a.format]
    tile = weights.C.tile_bytes(bits)
    root = CM.image_root(BH.CARDS, a.format)
    files = {n: i for i, n in enumerate(a.names) if BH.image_path(root, f"{n}.w1", 0).exists()}
    images = CM.Images(root, {i: n for n, i in files.items()}, BH.CARDS, bits)
    layer = MoELayer.__new__(MoELayer)
    layer.ops = SimpleNamespace(cc=R.collectives())
    res = {"args": vars(a), "load": load_avg(), "runs": [], "ok": False}

    def shards(t):
        host = ttnn.from_device(t)
        return [XC._writable(host, c).copy() for c in range(BH.CARDS)]

    try:
        for name in a.names or ["random"]:
            for kind in ("w1", "w2"):
                r = {"name": name, "kind": kind, "seconds": []}
                for _ in range(a.repeats):
                    t0 = time.perf_counter()
                    if a.names:
                        w = weights.load(mesh, BH.CARDS, [f"{name}.{kind}"], experts=a.format)[f"{name}.{kind}"]
                    else:
                        lay = BH.matrix_layout(kind, 1)
                        x = torch.randn(1, BH.CARDS * a.experts, 32 * lay.KT, 32 * lay.NT, generator=torch.Generator().manual_seed(7))
                        w = ttnn.from_torch(x, dtype=ttnn.bfloat8_b if a.format == "bf8" else ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=1))
                    ttnn.synchronize_device(mesh)
                    t1 = time.perf_counter()
                    before = shards(w) if "same" not in r else None
                    t2 = time.perf_counter()
                    out = layer._halves(w, kind)
                    ttnn.synchronize_device(mesh)
                    r["seconds"].append({"load": round(t1 - t0, 3), "exchange": round(time.perf_counter() - t2, 3)})
                    if before is not None:
                        got, expect = shards(out.t), list(want(before, kind, bits))
                        if a.wrong:
                            expect[1][: 2 * tile] = np.roll(expect[1][: 2 * tile], tile)
                        r["bytes"] = [len(g) for g in got]
                        r["same"] = [bool(np.array_equal(g, e)) for g, e in zip(got, expect)]
                        if name in files:
                            count = 2 * BH.CARD_EXPERTS
                            read = [np.empty_like(g) for g in got]
                            for e in range(count):
                                images.read_expert(files[name], kind, e, [memoryview(x) for x in read], e, count)
                            r["same as the cache's files"] = [bool(np.array_equal(g, x)) for g, x in zip(got, read)]
                    ttnn.deallocate(out.t)
                r["ok"] = r["same"] == ([True, False] if a.wrong else [True, True]) and all(r.get("same as the cache's files", [True]))
                res["runs"].append(r)
                print(json.dumps(r), flush=True)
        res["ok"] = all(r["ok"] for r in res["runs"])
    finally:
        json.dump(res, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)
    print("PASS" if res["ok"] else "FAIL", flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
