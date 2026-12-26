# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""gdp_step's C++ and Rust kernels (and copies of the Rust kernel with a deliberate error, --also NAME=step.rs) on inputs
that tools/gdp_capture.py took from the model: one device. Each kernel runs on from the captured state with its own
state. Kept, for a comparison with float64 on the host: every output and, each --every steps of 3 rows, the state.
The C++ kernel in the captured form (3 rows) has to give the model's own outputs and last state bit by bit.

    ... gdp_rust_real.py --cap x_TEXT.pt --rows 3 1 --out y.json     # y_ROWS_ARM.pt: S [cases, kept, H, 128, 64], out
"""

import argparse
import json
import os
import sys
import time

import torch

from models.demos.blackhole.nc95.tools import gdp_rust_check as G
from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", required=True)
    ap.add_argument("--rows", type=int, nargs="+", default=[3], choices=(1, 3))
    ap.add_argument("--layers", type=int, nargs="*", help="numbers of GDP layers, 0 is the first (all)")
    ap.add_argument("--cards", type=int, nargs="*", default=[0, 1], help="whose heads")
    ap.add_argument("--steps", type=int, default=0, help="steps of 3 rows (all)")
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--also", nargs="*", default=[], help="NAME=another step.rs, with 3 rows and --also-layers only")
    ap.add_argument("--also-layers", type=int, nargs="*", default=[0, 10, 20, 31])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.seed, a.beta_shift, a.cos, a.dirty_kb = 0, 0.0, 0.0, 1024
    cap = torch.load(a.cap, mmap=True)
    steps, layers = a.steps or cap["P"].shape[0], a.layers or list(range(cap["P"].shape[1]))
    a.heads = cap["S0"].shape[2]
    kept = [n for n in range(steps) if (n + 1) % a.every == 0 or n + 1 == steps]
    also = {x.split("=")[0]: os.path.abspath(x.split("=")[1]) for x in a.also}
    R.set_tp(1)
    from models.demos.blackhole.nc95.tt.fused.gdp_step import rust

    rust.helper()
    own = rust.SOURCE
    mesh = R.open_mesh(1)
    res = {"args": vars(a), "load_start": load_avg(), "kept": kept, "cases": {}, "files": {}, "seconds": {}, "not_the_model": []}
    try:
        b = G.Bench(mesh, a)
        res["kernels"] = b.kernels()
        t = b.ttnn
        for rows in a.rows:
            keep = {}
            for arm in ("cpp", "rust", *(also if rows == 3 else ())):
                cases = [(l, c) for l in layers for c in a.cards if arm not in also or l in a.also_layers]
                keep[arm] = {"cases": cases, "S": torch.empty(len(cases), len(kept), a.heads, G.DK, G.DV),
                             "out": torch.empty(len(cases), steps, 3, a.heads * G.DV, dtype=torch.bfloat16)}
                res["seconds"][f"{rows} {arm}"] = 0.0
            for l in layers:
                for c in a.cards:
                    b.taps = [b.dev(cap["taps"][l, c, j].reshape(1, 1, 1, -1), t.bfloat16) for j in range(4)]
                    b.gc = b.dev(cap["gc"][l, c].reshape(1, 1, 32, 64), t.float32)
                    b.onw = b.dev(cap["onw"][l, c].reshape(1, 1, 1, -1), t.float32)
                    inputs = [(b.rows_dev(cap["P"][n, l, c, r : r + rows], False), b.rows_dev(cap["db"][n, l, c, r : r + rows], False))
                              for n in range(steps) for r in range(0, 3, rows)]
                    for arm, k in keep.items():
                        if (l, c) not in k["cases"]:
                            continue
                        rust.SOURCE = also.get(arm, own)
                        at, t0 = k["cases"].index((l, c)), time.time()
                        st = b.states([cap["S0"][l, c]], [cap["win0"][l, c]], rows, False, False)
                        for i, (P, db) in enumerate(inputs):
                            o = b.run("cpp" if arm == "cpp" else "rust", st, P, db, rows)[0]
                            n, r = i * rows // 3, i * rows % 3
                            k["out"][at, n, r : r + rows] = t.to_torch(o)[0, 0]
                            t.deallocate(o)
                            if r + rows == 3 and n in kept:
                                k["S"][at, kept.index(n)] = t.to_torch(st[0]["S"])[0]
                        if arm == "cpp":  # the replay is the model's: all of it only if all steps ran
                            same = torch.equal(k["out"][at], cap["out"][:steps, l, c])
                            if steps == cap["P"].shape[0]:
                                same &= torch.equal(k["S"][at, -1], cap["S1"][l, c])
                            if not same:
                                res["not_the_model"].append([rows, l, c])
                        res["seconds"][f"{rows} {arm}"] = round(res["seconds"][f"{rows} {arm}"] + time.time() - t0, 2)
            for arm, k in keep.items():
                file = a.out.replace(".json", f"_{rows}_{arm}.pt")
                torch.save(k, file)
                res["files"][f"{rows} {arm}"] = file
            print("rows", rows, json.dumps(res["seconds"]), "cases that aren't the model's bits", res["not_the_model"], flush=True)
        res["ran"] = rust.RAN
    finally:
        rust.SOURCE = own
        R.close_mesh(mesh)
    res |= {"ok": not res["not_the_model"], "load_end": load_avg()}
    json.dump(res, open(a.out, "w"), indent=1)
    print("ok", res["ok"], flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
