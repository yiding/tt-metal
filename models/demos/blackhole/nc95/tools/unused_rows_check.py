# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""What tools/unused_rows.py plants and counts, on moe_grouped alone, on the simulator or a card. For each size, against the same call without rubbish:

  nan, inf, 3e38   these are in all sorted rows and tokens before the kernels write them, and planted reads look for them: the result is the same, bit for bit, and all rows
                   and tokens behind the last expert's are 0 and "none", as the host reads them and as the tool's own programs count them
  sorted, tokens   the control, with NaN: a page of this place holds rubbish after the kernels, too. The planted read changes one row, and the count notices it

experts_idx has its own check of the same kind: rs_xidx_check.py, with --plant.
"""

import argparse
import json
import sys

import numpy as np
import torch

from models.demos.blackhole.nc95.tools.moe_grouped_rust_check import Bench, routes
from models.demos.blackhole.nc95.tools.moe_grouped_rust_time import weights
from models.demos.blackhole.nc95.tools.unused_rows import UnusedRows, wrong
from models.demos.blackhole.nc95.tt import runtime as R

NAN, INF = float("nan"), float("inf")
NONE = 0xFFFFFFFF
CASES = {"nan": (NAN, None), "inf": (INF, None), "3e38": (3e38, None), "sorted": (NAN, "sorted"), "tokens": (NAN, "tokens")}


def unused(schedule, rounds, capacity):
    """schedule [rounds * columns, ..]: the tile rows of a column's jobs are number 1. The rounds with tokens, the first tile row of the sorted rows behind the last
    one's (they all write to the same ones), and which pages of sorted tokens (each round has its own) no expert has"""
    tiles = schedule[:, 1].astype(np.int64).reshape(rounds, -1).sum(1)
    last = tiles[tiles > 0][-1:]
    return int((tiles > 0).sum()), int(last[0]) if len(last) else 0, (np.arange(capacity) >= tiles[:, None]).reshape(-1)


def judge(name, base, got, tail, tokens, counts):
    """bits [rows, 768] of the result without and with what `name` plants; those of the sorted rows and tokens behind the last expert's; UnusedRows.counts. What is wrong, or None"""
    rows, leak = int((got != base).any(1).sum()), CASES[name][1]
    off = {"sorted": int((tail != 0).sum()), "tokens": int((tokens != NONE).sum())}
    if len(tail) == 0:
        return "no unused rows"
    if rows != (leak is not None):
        return f"{rows} rows are different"
    if any(bool(n) != (p == leak) for p, n in off.items()):
        return f"numbers that are wrong, by the host: {off}"
    if bad := [x for x in wrong(counts, leak) if not x.startswith("buffers")]:  # experts_idx doesn't run here
        return f"counted: {bad}"
    seen = {p: counts[p]["numbers"]["all"][:2] for p in off}
    return None if seen == {"sorted": [tail.size, off["sorted"]], "tokens": [tokens.size, off["tokens"]]} else f"counted {seen}, the host has {off} of {tail.size} and {tokens.size}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="*", default=[8192, 1024, 256, 32])
    ap.add_argument("--experts", type=int, default=512)
    ap.add_argument("--whole", action="store_true", help="whole experts, not halves of their hidden columns")
    ap.add_argument("--cases", nargs="*", default=list(CASES), choices=list(CASES))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mesh, res = R.open_mesh(1), {"args": vars(a), "runs": [], "ok": False}
    try:
        b = Bench(mesh, 0, a.experts)
        t, MG, w = b.ttnn, b.MG, weights(b, half=not a.whole)
        bits = lambda x: t.to_torch(x).contiguous().view(torch.int32).numpy().reshape(-1, 768)  # noqa: E731
        for rows in a.sizes:
            g = torch.Generator().manual_seed(rows)
            lat = t.from_torch(torch.randn(1, 1, rows, 768, generator=g).bfloat16(), dtype=t.bfloat16, layout=t.TILE_LAYOUT, device=mesh)
            rl = t.from_torch(torch.rand(1, 1, rows, b.E, generator=g) * 0.5 + 0.05, dtype=t.float32, layout=t.TILE_LAYOUT, device=mesh)
            x = torch.from_numpy(routes("mixed", rows, b.owned, np.random.default_rng(rows))).to(torch.int32).view(1, 1, rows, 10)
            x = t.from_torch(x, dtype=t.uint32, layout=t.TILE_LAYOUT, device=mesh)

            rounds = set()

            def call(value, leak):
                plant, keep = UnusedRows(value, ("sorted", "tokens") if value is not None else (), leak).install(), {}
                try:
                    o = MG.routed(lat, x, rl, b.owner, *w, clamp=16.0, keep=keep)  # noqa: B023
                finally:
                    plant.remove()
                d = keep["dispatch"]
                n, first, pages = unused(b.read(d.schedule), d.geo.max_passes, d.geo.cap_tiles)
                rounds.add(n)  # noqa: B023
                counts = plant.counts()
                t.deallocate(plant.tensor)
                out = bits(o), bits(keep["sorted"])[first * 32 :], b.read(d.sorted_tokens)[pages], counts
                b.free([o, keep["sorted"], d.row_map, d.sorted_tokens, d.schedule, d.passes])
                return out

            base, *_ = call(None, None)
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
