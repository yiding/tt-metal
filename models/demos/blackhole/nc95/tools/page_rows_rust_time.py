# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The time of one page_rows.translate, C++ and Rust, on one card.

For each of --sizes (rows of a call) and each kind of ids both programs are recorded, --calls launches each, and the traces are
replayed in turns C++, Rust, Rust, C++, --reps times. us per launch: median, 10th and 90th percentile, with what the device needs
to start a program. The calls are in place, over and over on the same ids, so the page table has a lane's blocks in another order.

  prompt    a prompt's first rows: row r has min(r + 1, 2048) ids, the rest is 0xFFFFFFFF. With fewer than 2048 rows, its last ones
  full      every row has 2048 ids: later chunks

The job fails if Rust is longer than C++ by more than the noise (what equal arms differ by) in one of them, or if the ids differ
from the host's.

    tt-hw -n page-rows-time python models/demos/blackhole/nc95/tools/rs_run.py models/demos/blackhole/nc95/tools/page_rows_rust_time.py --out t.json
"""

import argparse
import json
import sys

import numpy as np

from models.demos.blackhole.nc95.tools.moe_grouped_rust_time import Recorder, compared, longer, measure
from models.demos.blackhole.nc95.tools.page_rows_rust_check import K, NONE, Bench, pooled
from models.demos.blackhole.nc95.tt import runtime as R


def ids_of(kind, rows, n, rng):
    x = rng.integers(0, n, (rows, K))
    if kind == "prompt":
        live = np.minimum(np.arange(rows) + 1, K)
        x[np.arange(K)[None] >= live[:, None]] = NONE
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="*", default=[8192, 4096, 2048, 1024, 256, 64, 32, 12, 3, 1])
    ap.add_argument("--kinds", nargs="*", default=["prompt", "full"], choices=["prompt", "full"])
    ap.add_argument("--calls", type=int, default=20)
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mesh = R.open_mesh(1, trace_region_size=32 << 20)
    res = {"args": vars(a), "runs": [], "ok": False}
    try:
        b = Bench(mesh, 128, 128, 2048, 0)
        rec = Recorder(b)
        b.host = np.stack([b.rng.permutation(128) for _ in range(32)])
        b.ttnn.copy_host_to_device_tensor(b.tensor(b.host, b.ttnn.int32, host=True), b.table)
        for rows in a.sizes:
            for kind in a.kinds:
                ids, arms, bad = ids_of(kind, rows, 128 * 2048, b.rng), {}, {}
                x = b.tensor(ids)
                want = ids
                for arm in ("cpp", "rust"):
                    want = pooled(want, b.host[1], 2048)
                    (arms[arm],), _ = rec.record(lambda: b.call(arm, x, 1))
                    if n := int((b.read(x) != want).sum()):
                        bad[arm] = n
                r = {"rows": rows, "ids": kind, "bad": bad} | compared(measure(b, {n: arms[n.rstrip("2")] for n in ("cpp", "rust", "rust2", "cpp2")}, a.calls, a.reps))
                res["runs"].append(r)
                print("TIME", json.dumps(r), flush=True)
                b.ttnn.deallocate(x)
        res["ran"] = b.rust.RAN
    finally:
        R.close_mesh(mesh)
        json.dump(res, open(a.out, "w"), indent=1)
    res["longer"] = [[r["rows"], r["ids"], r["cpp"], r["rust"], r["noise"]] for r in res["runs"] if longer(r)]
    res["ok"] = bool(res["runs"]) and not res["longer"] and all(r["new_programs"] == 0 and not r["bad"] for r in res["runs"])
    json.dump(res, open(a.out, "w"), indent=1)
    print("OK" if res["ok"] else "FAIL", "longer:", res["longer"], flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
