# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The start of the DSA selection's Rust kernel on its own (tt/fused/dsa_select/kernels/deal_check.rs): one core reads the
lanes' positions and sends them with the deal to all others, and each core writes down its work. It has to be deal.py's,
for many random sets of positions, all with one program. Simulator or cards; needs the Rust toolchain.

The host test (tests/test_dsa_select_rust_no_device.py) compares many more sets, with deal.rs compiled for the host.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_RUST_TOOLCHAIN=DIR PYTHONPATH=$PWD:DIR/python \
        python models/demos/blackhole/nc95/tools/select_deal_check.py --out x.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import torch

from models.demos.blackhole.nc95.tools.capture import capture
from models.demos.blackhole.nc95.tt import runtime as R
from models.demos.blackhole.nc95.tt.fused.dsa_select import deal as D

EDGES = [0, 1, 2045, 2047, 2048, 8111, 9000, 32744, 65533, 65535, 65536, 122879, 131069, 131071, 131072, 196607, 249999, 262140]


def sets(lanes, n, rows, r):
    """n sets of positions of the lanes' first rows: all depths alike, and near where a chunk or a block begins"""
    one = lambda: r.choice((r.choice(EDGES), r.randrange(262145 - rows), r.randrange(1, 128) * 2048 - r.randrange(5), r.randrange(9000)))  # noqa: E731
    return [[max(0, one()) for _ in range(lanes)] for _ in range(n)]


def words(w):
    return [w.lane, w.row, w.block, w.place, w.first, w.chunks, w.tail, w.children, w.others, 1] if w else [0] * 10


def times(mesh, progs, io, reps, calls=30):
    """us per call, median, with the positions sent and with every core reading them, each measured twice"""
    import ttnn

    tids, us = {}, {}
    for n in ("sent", "alone", "sent2", "alone2"):
        us[n] = []
        with capture(mesh) as tids[n]:
            for _ in range(calls):
                ttnn.generic_op(io, progs[n.rstrip("2")])
    for rep in range(reps + 1):  # the first round does not count
        for n, t in tids.items():
            t0 = time.perf_counter()
            ttnn.execute_trace(mesh, t, cq_id=0, blocking=True)
            if rep:
                us[n].append((time.perf_counter() - t0) * 1e6 / calls)
    for t in tids.values():
        ttnn.release_trace(mesh, t)
    return {n: round(sorted(x)[len(x) // 2], 2) for n, x in us.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", type=int, default=40, help="for each number of lanes and rows")
    ap.add_argument("--lanes", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 3])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--time", type=int, default=0, help="replays of a trace of 30 calls for each way, twice")
    a = ap.parse_args(argv)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import resid
    from models.demos.blackhole.nc95.tt.fused.dsa_select import rust as SR

    rust = SR.helper()
    source = os.path.join(SR.KDIR, "deal_check.rs")
    res = {"args": vars(a), "cases": [], "error": None}
    mesh = R.open_mesh(1, trace_region_size=16 << 20)
    try:
        g = mesh.compute_with_storage_grid_size()
        n = g.x * g.y
        cores = resid.cores_for(mesh, n)
        n -= 1  # the last one deals
        up = lambda x: ttnn.from_torch(x, dtype=ttnn.int32, device=mesh)  # noqa: E731
        for lanes in a.lanes:
            for rows in a.rows:
                pos = [up(torch.zeros(1, dtype=torch.int32)) for _ in range(lanes)]
                k = rust.kernel(source, LANES=lanes, ROWS=rows, CORES=n, CHUNKS=128)
                out = ttnn.from_torch(torch.zeros(1, 1, n, 16, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh)
                r, t0, programs = random.Random(f"{a.seed} {lanes} {rows}"), time.perf_counter(), {}
                progs = {}
                for alone in (False, True):
                    role = k.Role.Alone() if alone else k.Role.Told()
                    parts = [k.part({"positions": SR.lane_list(pos), "out": out}, [((c.x, c.y), k.Args(core=i, role=role)) for i, c in enumerate(cores[:-1])])]
                    prog = rust.fused(parts + ([] if alone else [SR.dealer(pos, cores, rows=rows, chunks=128, mesh=mesh)]))
                    progs["alone" if alone else "sent"] = prog
                    wrong = 0
                    todo = sets(lanes, a.sets if not alone else 3, rows, r)
                    for ps in todo:
                        for t, p in zip(pos, ps):
                            ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([p], dtype=torch.int32), dtype=ttnn.int32), t)
                        ttnn.generic_op([*pos, out], prog)
                        got = ttnn.to_torch(out).view(n, 16)[:, :10].tolist()
                        shares = D.deal(ps, rows, n, 128)
                        want = [words(D.work(c, shares, ps, rows, 128)) for c in range(n)]
                        if got != want:
                            wrong += 1
                            if wrong == 1:
                                c = next(c for c in range(n) if got[c] != want[c])
                                print("WRONG", ps, "core", c, got[c], want[c], flush=True)
                    programs["alone" if alone else "sent"] = {"sets": len(todo), "wrong": wrong}
                if a.time:
                    programs["us"] = times(mesh, progs, [*pos, out], a.time)
                res["cases"].append({"lanes": lanes, "rows": rows, **programs, "s": round(time.perf_counter() - t0, 1)})
                print("CASE", res["cases"][-1], flush=True)
    except Exception as e:  # noqa: BLE001 (recorded; exit 3)
        import traceback

        res["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        R.close_mesh(mesh)
    res["ok"] = res["error"] is None and len(res["cases"]) == len(a.lanes) * len(a.rows) and all(
        c[x]["wrong"] == 0 for c in res["cases"] for x in ("sent", "alone"))
    json.dump(res, open(a.out, "w"), indent=1)
    print("select_deal_check ok", res["ok"], flush=True)
    return 0 if res["ok"] else 3


if __name__ == "__main__":
    sys.exit(main())
