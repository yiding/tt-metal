# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""moe_grouped's result with rubbish in the sorted rows and sorted tokens that no expert has (tools/unused_rows.py), on the simulator or a card. For each size, bit for
bit against the same call without anything planted:

  nan, inf, 3e38   these get that number before the kernels write the others
  read             a planted read without rubbish: nothing may change
  read nan         the planted read of a sorted row with NaN: has to be different, in one row
  token nan        the same for a page of sorted tokens
  zeroed           REST = 1: the same result, all rows behind the last expert's are 0, and the tokens "none"
  zeroed read nan, zeroed token nan   REST = 1 with the planted reads and NaN: the same result again

experts_idx has its own check of the same kind: rs_xidx_check.py (NaN, inf and 3e38 in L1), with --rest 1, 2 for the zeroed rows, and --rest 4 for the
planted read, which has to give a difference.
"""

import argparse
import json
import sys

import numpy as np
import torch

from models.demos.blackhole.nc95.tools.moe_grouped_rust_check import Bench, routes
from models.demos.blackhole.nc95.tools.moe_grouped_rust_time import weights
from models.demos.blackhole.nc95.tools.unused_rows import UnusedRows, word
from models.demos.blackhole.nc95.tt import runtime as R

NAN, INF = float("nan"), float("inf")
NONE = 0xFFFFFFFF
CASES = {"nan": (NAN, 0, None), "inf": (INF, 0, None), "3e38": (3e38, 0, None), "read": (None, 0, "sorted"), "read nan": (NAN, 0, "sorted"), "token nan": (NAN, 0, "tokens"),
         "zeroed": (NAN, 1, None), "zeroed read nan": (NAN, 1, "sorted"), "zeroed token nan": (NAN, 1, "tokens")}


def unused(schedule, rounds, capacity):
    """schedule [rounds * columns, ..]: the tile rows of a column's jobs are number 1. The rounds with tokens, the first tile row of the sorted rows that no round used (they
    all write to the same ones), and which pages of sorted tokens (each round has its own) no expert has"""
    tiles = schedule[:, 1].astype(np.int64).reshape(rounds, -1).sum(1)
    return int((tiles > 0).sum()), int(tiles.max()), (np.arange(capacity) >= tiles[:, None]).reshape(-1)


def judge(name, base, got, tail, tokens):
    """bits [rows, 768] of the result without and with what `name` plants, and those of the sorted rows and tokens behind the last expert's. What is wrong, or None"""
    rows = int((got != base).any(1).sum())
    if len(tail) == 0:
        return "no unused rows"
    if name in ("read nan", "token nan"):
        return None if rows == 1 else f"{rows} rows are different, not the one with the planted read"
    if rows:
        return f"{rows} rows are different"
    if name.startswith("zeroed"):
        return "unused rows aren't 0" if tail.any() else "unused tokens aren't none" if (tokens != NONE).any() else None
    old = CASES[name][0]
    return None if old is None or (tail == word(old)).all() and (tokens == word(old)).all() else "the rubbish isn't there any more"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="*", default=[8192, 1024, 256, 32])
    ap.add_argument("--experts", type=int, default=256)
    ap.add_argument("--cases", nargs="*", default=list(CASES), choices=list(CASES))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mesh, res = R.open_mesh(1), {"args": vars(a), "runs": [], "ok": False}
    try:
        b = Bench(mesh, 0, a.experts)
        t, MG, w = b.ttnn, b.MG, weights(b)
        bits = lambda x: t.to_torch(x).contiguous().view(torch.int32).numpy().reshape(-1, 768)  # noqa: E731
        for rows in a.sizes:
            g = torch.Generator().manual_seed(rows)
            lat = t.from_torch(torch.randn(1, 1, rows, 768, generator=g).bfloat16(), dtype=t.bfloat16, layout=t.TILE_LAYOUT, device=mesh)
            rl = t.from_torch(torch.rand(1, 1, rows, b.E, generator=g) * 0.5 + 0.05, dtype=t.float32, layout=t.TILE_LAYOUT, device=mesh)
            x = b.ids(routes("mixed", rows, b.owned, np.random.default_rng(rows)), rows, False)

            rounds = set()

            def call(value, rest, leak):
                plant, keep = UnusedRows(value, leak, (rest, 0)).install(), {}
                try:
                    o = MG.routed(lat, x, rl, b.owner, *w, clamp=16.0, keep=keep)  # noqa: B023
                finally:
                    plant.remove()
                d = keep["dispatch"]
                n, first, pages = unused(b.read(d.schedule), d.geo.max_passes, d.geo.cap_tiles)
                rounds.add(n)  # noqa: B023
                out = bits(o), bits(keep["sorted"])[first * 32 :], b.read(d.sorted_tokens)[pages]
                b.free([o, keep["sorted"], d.row_map, d.sorted_tokens, d.schedule, d.passes])
                return out

            base, *_ = call(None, 0, None)
            bad = {name: why for name in a.cases if (why := judge(name, base, *call(*CASES[name])))}
            r = {"rows": rows, "rounds": sorted(rounds), "cases": a.cases, "finite": bool(np.isfinite(base.view(np.float32)).all()), "bad": bad}
            res["runs"].append(r)
            print("UNUSED", json.dumps(r), flush=True)
            b.free([lat, rl, x])
        res["ok"] = bool(res["runs"]) and all(r["finite"] and not r["bad"] for r in res["runs"])
    finally:
        R.close_mesh(mesh)
        json.dump(res, open(a.out, "w"), indent=1)
    print("RESULT", "ALL OK" if res["ok"] else "FAIL", flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
