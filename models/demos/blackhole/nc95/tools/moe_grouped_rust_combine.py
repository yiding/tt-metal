# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""moe_grouped's combine (kernels/combine.rs) against a sum on the host, on the simulator or a card.

--sizes are rows of a form, one after the other, so that the one program is seen with what other sizes left. The row map
is that of moe_grouped_rust_check's model for its kinds of routes.

The sorted rows are random, 1 of 16 numbers is 0 or -0 and a few are very large or very small. Rows that no token has hold NaN or 3e38.
All numbers of all rows, bit for bit:

  plain        the sum on the host, one slot after the other in fp32; tokens that don't count are 0
  again        the same with rubbish in free L1 before
  few          the same with 1 or 3 cores
  trace        (--trace) calls of all sizes recorded, then replayed with other tokens and rows

One program serves all of it (`few` has its own). --expect-diff: with TT_METAL_RUST_FLAGS=--wrong, only the planted errors.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_RUST_TOOLCHAIN=DIR PYTHONPATH=$PWD:DIR/python QWEN38_TP=1 \\
        python models/demos/blackhole/nc95/tools/moe_grouped_rust_combine.py --sizes 256 32 --out x.json
"""

import argparse
import json
import sys
import time

import numpy as np
import torch

from models.demos.blackhole.nc95.tools.capture import capture
from models.demos.blackhole.nc95.tools.moe_grouped_rust_check import FORMS, NONE, OLD, ROUTES, Bench, model, routes
from models.demos.blackhole.nc95.tt import runtime as R

LATENT, UNIT = 768, 8


def values(rows, used, rng):
    """[rows, 768] sorted rows; rubbish where not used"""
    x = rng.standard_normal((rows, LATENT), np.float32)
    pick = rng.integers(0, 256, (rows, LATENT), np.uint8)
    for i, v in enumerate((-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1e30, 1e-30)):
        x[pick == i] = v
    # Tokens whose numbers are all -0 in some columns
    x[:, 100:110] = -0.0
    x[~used] = np.array([np.nan, 3e38], np.float32)[rng.integers(0, 2)]
    return x


def total(rows, sorted_):
    """The host's sum: rows [n, 10] of the row map. A token without slots has 0."""
    out = None
    for j in range(10):
        have = rows[:, j] != NONE
        x = np.where(have[:, None], sorted_[np.where(have, rows[:, j], 0)], np.float32(0))
        out = x if out is None else out + x
    return out


def bits(x):
    return np.ascontiguousarray(x).view(np.uint32)


class Combine:
    def __init__(self, b):
        self.b, self.t = b, b.ttnn

    def tensor(self, x, dtype, host=False):
        t, x = self.t, np.ascontiguousarray(x)
        x = torch.from_numpy(x.view(np.int32) if x.dtype == np.uint32 else x)
        return t.from_torch(x.view(1, 1, *x.shape), dtype=dtype, layout=t.ROW_MAJOR_LAYOUT, **({} if host else {"device": self.b.mesh}))

    def inputs(self, rows, real, kind, rng, host=False):
        """(geometry, the host's sum, the tensors)"""
        b, geo = self.b, self.b.geometry(rows, real)
        m = model(routes(kind, rows, rng), geo, b.limit, b.rust.JOBS_PAGE)
        map_, sorted_ = m["row map"], values(geo.cap_rows, m["sorted tokens"].reshape(-1) != NONE, rng)
        return geo, total(map_, sorted_), [self.tensor(map_.astype(np.uint32), self.t.uint32, host), self.tensor(sorted_, self.t.float32, host)]

    def out(self, rows, host=False):
        return self.tensor(np.full((rows, LATENT), OLD, np.uint32).view(np.float32), self.t.float32, host)

    def run(self, geo, on, out, cores=None):
        map_, sorted_ = on
        if cores:
            return self.b.rust.combine(sorted_, map_, out, cores=cores)
        self.b.MG.combine(sorted_, self.b.MG.Dispatch(geo, map_, None, None), out)

    def read(self, x):
        return self.t.to_torch(x).view(-1, LATENT).numpy()


def judge(got, want):
    """how many numbers are wrong"""
    return int((bits(got) != bits(want)).sum())


def planted(got, want):
    """--wrong exchanges two of a token's slots in the first unit: other bits there, and nowhere else"""
    rows = np.nonzero((bits(got) != bits(want)).any(1))[0]
    return {"rows": len(rows)} if (rows < UNIT).all() else {"not as planted": rows.tolist()[:20]}


def traced(c, sizes, kinds, rng):
    """One trace with all sizes; the replay gets other tokens and rows, and rubbish in the outputs. No program is built for it."""
    t, b, calls = c.t, c.b, []
    for i, rows in enumerate(sizes):
        geo, _, on = c.inputs(rows, rows - 3, kinds[i % len(kinds)], rng)
        calls.append((geo, on, c.out(rows), kinds[i % len(kinds)]))
    n = b.mesh.num_program_cache_entries()
    with capture(b.mesh) as tid:
        for geo, on, out, _ in calls:
            c.run(geo, on, out)
    bad = {}
    for turn in range(2):
        wants = []
        for geo, on, out, kind in calls:
            _, want, new = c.inputs(geo.rows, geo.tokens, kind, rng, host=True)
            wants.append(want)
            for x, y in zip([*new, c.out(geo.rows, host=True)], [*on, out]):
                t.copy_host_to_device_tensor(x, y)
        t.execute_trace(b.mesh, tid, cq_id=0, blocking=True)
        for i, ((geo, _, out, _), want) in enumerate(zip(calls, wants)):
            if x := judge(c.read(out), want):
                bad[f"turn {turn}, call {i}, {geo.rows} rows"] = x
    new = b.mesh.num_program_cache_entries() - n
    t.release_trace(b.mesh, tid)
    b.free([y for _, on, out, _ in calls for y in (*on, out)])
    return {"calls": len(calls), "bad": bad, "new programs": new, "ok": not bad and new == 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="*", default=FORMS)
    ap.add_argument("--real", type=int, nargs="*", default=None, help="tokens that count (default 1, 33 and form - 1)")
    ap.add_argument("--routes", nargs="*", default=["mixed"], choices=ROUTES)
    ap.add_argument("--arms", nargs="*", default=["plain", "again", "few"], choices=["plain", "again", "few"])
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--expect-diff", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mesh = R.open_mesh(1, trace_region_size=32 << 20) if a.trace else R.open_mesh(1)
    res, t0, numbers = {"args": vars(a), "cases": [], "ok": False}, time.time(), 0
    try:
        b = Bench(mesh, a.seed)
        c = Combine(b)
        entries, added, noticed = mesh.num_program_cache_entries, {"all": 0, "few": 0}, 0
        for rows in a.sizes:
            for real in [r for r in a.real or sorted({1, 33, rows - 1}) if r <= rows]:
                for kind in a.routes:
                    geo, want, on = c.inputs(rows, real, kind, b.rng)
                    case = {"rows": rows, "real": real, "routes": kind, "bad": {}}
                    for arm in a.arms:
                        if arm in ("again", "few"):
                            b.dirty()
                        out, n = c.out(rows), entries()
                        c.run(geo, on, out, (1 if rows <= 256 else 3) if arm == "few" else None)
                        added["few" if arm == "few" else "all"] += entries() - n
                        got = c.read(out).copy()
                        b.free([out])
                        numbers += got.size
                        if a.expect_diff:
                            seen = planted(got, want)
                            noticed += seen.get("rows", 0)
                            if "rows" not in seen:
                                case["bad"][arm] = seen
                        elif bad := judge(got, want):
                            case["bad"][arm] = bad
                    b.free(on)
                    res["cases"].append(case)
                    print("CASE", json.dumps(case), f"{time.time() - t0:.0f} s", flush=True)
        res["programs"], res["numbers"], res["noticed"] = added, numbers, noticed
        need = {"all": 1 if {"plain", "again"} & set(a.arms) else 0}
        if a.trace:
            res["trace"] = traced(c, a.sizes, a.routes, b.rng)
            print("TRACE", json.dumps(res["trace"]), flush=True)
        res["plans"], res["need"] = b.rust.STATS, need
        res["ok"] = bool(res["cases"]) and not any(x["bad"] for x in res["cases"]) and added["all"] == need["all"] and (not a.trace or res["trace"]["ok"]) and bool(noticed) == a.expect_diff
    finally:
        R.close_mesh(mesh)
        json.dump(res, open(a.out, "w"), indent=1)
    print("OK" if res["ok"] else "FAIL", len(res["cases"]), "cases,", numbers, "numbers, programs", res["programs"], "need", need, "plans", res["plans"], "noticed", noticed, flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
