# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""moe_grouped's combine in Rust (kernels/combine.rs) against the C++ kernels and a sum on the host, on the simulator or a card.

--sizes are rows of a form, one after the other, so that the one program is seen with what other sizes left. The row map and the
rounds are those of moe_grouped_rust_check's model for its kinds of routes, and `all`: every slot of a token is on this card.
--capacity: rows of the sorted buffer for each token, a small one needs a second round. All rounds run, each with sorted rows of its own.

The sorted rows are random, 1 of 16 numbers is 0 or -0 and a few are very large or very small. Rows that no token has hold NaN or 3e38.
For each round, all numbers of all rows, bit for bit:

  rust, again  as C++, with rubbish in free L1 before the second run
  few          the same with 1 or 3 cores
  model        C++ and Rust are the sum on the host, one slot after the other in fp32
  others       rows that belong to another round are as before
  trace        (--trace) calls of all sizes recorded, then replayed with other tokens and rows

One program serves all of it (`few` has its own). --expect-diff: with TT_METAL_RUST_FLAGS=--wrong, only the planted errors.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_RUST_TOOLCHAIN=DIR PYTHONPATH=$PWD:DIR/python QWEN38_TP=1 \\
        python models/demos/blackhole/nc95/tools/moe_grouped_rust_combine.py --sizes 256 32 --out x.json
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from models.demos.blackhole.nc95.tools.moe_grouped_rust_check import FORMS, NONE, OLD, ROUTES, Bench, model, routes
from models.demos.blackhole.nc95.tt import runtime as R

LATENT, UNIT = 768, 8
KINDS = (*ROUTES, "all")


def tokens(kind, rows, owned, rng):
    """[rows, 10] ids"""
    return np.stack([rng.choice(owned, 10, replace=False) for _ in range(rows)]) if kind == "all" else routes(kind, rows, owned, rng)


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
    """The host's sum: rows [n, 10] of the row map. C++ adds +0 for a slot that the card doesn't have."""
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
        """(geometry, what is on the host, the tensors)"""
        b, geo = self.b, self.b.geometry(rows, real)
        m = model(tokens(kind, rows, b.owned, rng), b.owned, geo, b.limit, b.MG.SCHED_WORDS)
        map_, rounds = m["row map"][0], m["rounds"][0]
        used = m["sorted tokens"][0].reshape(geo.max_passes, geo.cap_rows) != NONE
        sorted_ = [values(geo.cap_rows, used[k], rng) for k in range(geo.max_passes)]
        t = self.t
        on = [self.tensor(map_.astype(np.uint32), t.uint32, host), self.tensor(rounds.astype(np.uint32), t.uint32, host), *(self.tensor(x, t.float32, host) for x in sorted_)]
        want = [(int(a), int(e), total(map_[a:e], x) if e > a else np.zeros((0, LATENT), np.float32)) for (a, e), x in zip(rounds[:, :2], sorted_)]
        return geo, want, on

    def out(self, rows, host=False):
        return self.tensor(np.full((rows, LATENT), OLD, np.uint32).view(np.float32), self.t.float32, host)

    def run(self, arm, geo, on, out, k, cores=None):
        map_, rounds, *sorted_ = on
        if cores:
            return self.b.rust.combine(sorted_[k], map_, rounds, out, k, cores=cores)
        os.environ[self.b.rust.SWITCH] = "combine" if arm != "cpp" else "0"
        self.b.MG.combine(sorted_[k], self.b.MG.Dispatch(geo, map_, None, None, rounds), out, pass_index=k)

    def read(self, x):
        return self.t.to_torch(x).view(-1, LATENT).numpy()


def judge(got, want, done):
    """what is wrong: {name: numbers}. want: the rounds; done: how many of them ran"""
    bad, seen = {}, np.zeros(len(got), bool)
    for k, (a, e, x) in enumerate(want[:done]):
        seen[a:e] = True
        if n := int((bits(got[a:e]) != bits(x)).sum()):
            bad[f"round {k}"] = n
    if n := int((bits(got[~seen]) != OLD).sum()):
        bad["others"] = n
    return bad


def planted(got, cpp, want):
    """--wrong exchanges two of a token's slots in the first unit of a round: other bits there, and nowhere else"""
    rows = np.nonzero((bits(got) != bits(cpp)).any(1))[0]
    first = np.concatenate([np.arange(a, min(a + UNIT, e)) for a, e, _ in want])
    return {"rows": len(rows)} if set(rows.tolist()) <= set(first.tolist()) else {"not as planted": rows.tolist()[:20]}


def traced(c, sizes, kinds, rng):
    """One trace with the first round of each size; the replay gets other tokens and rows, and rubbish in the outputs. No program is built for it."""
    t, b, calls = c.t, c.b, []
    for i, rows in enumerate(sizes):
        geo, _, on = c.inputs(rows, rows - 3, kinds[i % len(kinds)], rng)
        calls.append((geo, on, c.out(rows), kinds[i % len(kinds)]))
    n = b.mesh.num_program_cache_entries()
    tid = t.begin_trace_capture(b.mesh, cq_id=0)
    for geo, on, out, _ in calls:
        c.run("rust", geo, on, out, 0)
    t.end_trace_capture(b.mesh, tid, cq_id=0)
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
            if x := judge(c.read(out), want, 1):
                bad[f"turn {turn}, call {i}, {geo.rows} rows"] = x
    new = b.mesh.num_program_cache_entries() - n
    t.release_trace(b.mesh, tid)
    b.free([y for _, on, out, _ in calls for y in (*on, out)])
    return {"calls": len(calls), "bad": bad, "new programs": new, "ok": not bad and new == 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="*", default=FORMS)
    ap.add_argument("--real", type=int, nargs="*", default=None, help="tokens that count (default 1, 33 and form - 1)")
    ap.add_argument("--routes", nargs="*", default=["mixed"], choices=KINDS)
    ap.add_argument("--experts", type=int, default=256, help="of this card")
    ap.add_argument("--capacity", type=float, default=0, help="rows of the sorted buffer for each token (default: the module's, 6)")
    ap.add_argument("--arms", nargs="*", default=["cpp", "rust", "again", "few"], choices=["cpp", "rust", "again", "few"])
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--expect-diff", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mesh = R.open_mesh(1, trace_region_size=32 << 20) if a.trace else R.open_mesh(1)
    res, t0, numbers = {"args": vars(a), "cases": [], "ok": False}, time.time(), 0
    try:
        b = Bench(mesh, a.seed, a.experts)
        c = Combine(b)
        if a.capacity:
            b.MG.CAPACITY_FACTOR = a.capacity
        entries, added, noticed = mesh.num_program_cache_entries, {"rust": 0, "few": 0}, 0
        for rows in a.sizes:
            for real in [r for r in a.real or sorted({1, 33, rows - 1}) if r <= rows]:
                for kind in a.routes:
                    if kind == "once" and real > b.E:
                        continue
                    geo, want, on = c.inputs(rows, real, kind, b.rng)
                    case = {"rows": rows, "real": real, "routes": kind, "rounds used": sum(e > s for s, e, _ in want), "of": geo.max_passes, "bad": {}}
                    got = {}
                    for arm in a.arms:
                        if arm in ("again", "few"):
                            b.dirty()
                        out, n = c.out(rows), entries()
                        for k in range(geo.max_passes):
                            c.run(arm, geo, on, out, k, (1 if rows <= 256 else 3) if arm == "few" else None)
                            if k + 1 < geo.max_passes and (bad := judge(c.read(out), want, k + 1)) and not a.expect_diff:
                                case["bad"][f"{arm}, after round {k}"] = bad
                        if arm != "cpp":
                            added["few" if arm == "few" else "rust"] += entries() - n
                        got[arm] = c.read(out).copy()
                        b.free([out])
                        numbers += got[arm].size
                        if a.expect_diff and arm != "cpp":
                            seen = planted(got[arm], got["cpp"], want)
                            noticed += seen.get("rows", 0)
                            if "rows" not in seen:
                                case["bad"][arm] = seen
                            continue
                        if bad := judge(got[arm], want, geo.max_passes):
                            case["bad"][f"{arm}, model"] = bad
                        if arm != "cpp" and "cpp" in got and (n := int((bits(got[arm]) != bits(got["cpp"])).sum())):
                            case["bad"][f"{arm}, C++"] = n
                    b.free(on)
                    res["cases"].append(case)
                    print("CASE", json.dumps(case), f"{time.time() - t0:.0f} s", flush=True)
        res["programs"], res["numbers"], res["noticed"] = added, numbers, noticed
        need = {"rust": 1 if {"rust", "again"} & set(a.arms) else 0}
        if a.trace:
            res["trace"] = traced(c, a.sizes, a.routes, b.rng)
            print("TRACE", json.dumps(res["trace"]), flush=True)
        res["ran"], res["plans"], res["need"] = b.rust.RAN, b.rust.STATS, need
        res["ok"] = bool(res["cases"]) and not any(x["bad"] for x in res["cases"]) and added["rust"] == need["rust"] and (not a.trace or res["trace"]["ok"]) and bool(noticed) == a.expect_diff
    finally:
        R.close_mesh(mesh)
        json.dump(res, open(a.out, "w"), indent=1)
    print("OK" if res["ok"] else "FAIL", len(res["cases"]), "cases,", numbers, "numbers, programs", res["programs"], "need", need, "plans", res["plans"], "noticed", noticed, flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
