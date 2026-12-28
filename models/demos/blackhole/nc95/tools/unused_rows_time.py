# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""What it costs to write 0 to the rows that nobody reads (REST of moe_grouped and experts_idx), in us of a launch in a recording. All arms in one
process, today's kernel twice ("today", "again"): the difference of these two is the noise. The recordings are replayed in turns, --reps times.

  experts   experts_idx with --rows, on both cards in the served form (gather) or with --cards 1 in the form with rows. Each row has half of its
            ten experts on each card. Arms: REST 0, 0, 1 (all four buffers), 2 (only what goes on, in Dst)
  moe       map + gemm on a card with --sizes. map tells gemm how many rows there are, so both change. Arms: REST 0, 0, 1

    python models/demos/blackhole/nc95/tools/rs_run.py models/demos/blackhole/nc95/tools/unused_rows_time.py --part experts --out t.json
"""

import argparse
import json
import random
import sys
import time

import numpy as np
import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R

ARMS = {"experts": {"today": 0, "zeros": 1, "in dst": 2, "again": 0}, "moe": {"today": 0, "zeros": 1, "again": 0}}


def replay(ttnn, mesh, arms, calls, reps):
    """arms: {name: what makes one launch}. {name: median us of a launch}, and each arm's 10th and 90th percentile"""
    tids, us = {}, {a: [] for a in arms}
    for a, call in arms.items():
        call()  # its programs are made outside of the recording
        tids[a] = ttnn.begin_trace_capture(mesh, cq_id=0)
        for _ in range(calls):
            call()
        ttnn.end_trace_capture(mesh, tids[a], cq_id=0)
    n = mesh.num_program_cache_entries()
    for rep in range(reps + 1):  # the first round does not count
        order = list(tids.items())
        for a, tid in order if rep % 2 else order[::-1]:
            t0 = time.perf_counter()
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
            if rep:
                us[a].append((time.perf_counter() - t0) * 1e6 / calls)
    for tid in tids.values():
        ttnn.release_trace(mesh, tid)
    assert mesh.num_program_cache_entries() == n
    return {a: [round(float(np.percentile(x, p)), 2) for p in (50, 10, 90)] for a, x in us.items()}


def summary(us):
    """us as of `replay`: today's time, the noise, and what each other arm costs"""
    today = (us["today"][0] + us["again"][0]) / 2
    return {"today": round(today, 2), "noise": round(abs(us["today"][0] - us["again"][0]), 2)} | {a: round(x[0] - today, 2) for a, x in us.items() if a not in ("today", "again")}


def experts(ttnn, mesh, a, note):
    from models.demos.blackhole.nc95.tt.fused import experts_idx as XI, xlayout as XL
    from models.demos.blackhole.nc95.tools.rs_xidx_check import H, K, L

    g, kw = torch.Generator().manual_seed(0), dict(device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    w = [ttnn.from_torch(torch.randn(1, a.experts, *s, generator=g) * 0.02, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), **kw) for s in ((L, H), (H, L))]
    w1, w2 = (XL.Banked(*XL.relayout(x, 1, q, 0)) for x, q in zip(w, (1, XI.Q)))
    for rows in a.rows:
        rng = random.Random(rows)
        ids = torch.tensor([e for _ in range(rows) for e in rng.sample(range(a.experts), K)], dtype=torch.int32)
        half = torch.tensor([x for _ in range(rows) for x in rng.sample([1.0] * (K // 2) + [0.0] * (K // 2), K)])
        ws = torch.stack([half, 1 - half][: a.cards]).view(a.cards, 1, -1, 1) * 0.1
        lat = ttnn.from_torch(torch.randn(1, 1, rows, L, generator=g), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), **kw)
        i = ttnn.from_torch(ids.view(1, 1, 1, -1), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), **kw)
        s = ttnn.from_torch(ws, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0), **kw)

        def launch(rest):
            XI.rust.REST = rest
            ttnn.deallocate(XI.run(lat, i, s, w1, w2, K, 16.0, rows_out=True, gather=a.cards == 2))  # noqa: B023

        us = replay(ttnn, mesh, {n: (lambda rest=rest: launch(rest)) for n, rest in ARMS["experts"].items()}, a.calls or 100, a.reps)
        note({"part": "experts", "rows": rows, "us": us} | summary(us))
        for x in (lat, i, s):
            ttnn.deallocate(x)


def moe(ttnn, mesh, a, note):
    from models.demos.blackhole.nc95.tools.moe_grouped_rust_check import Bench, routes
    from models.demos.blackhole.nc95.tools.moe_grouped_rust_time import weights

    b = Bench(mesh, 0, 256)
    MG, w = b.MG, weights(b)
    ids_of = torch.load(a.dump, map_location="cpu", weights_only=False)["prompt_ids"].long().numpy() & 511 if a.dump else None
    if a.dump:
        b.own(np.arange(256))
    for rows in a.sizes:
        ids, real = np.zeros((rows, 10), np.int64), min(rows, len(ids_of)) if a.dump else rows
        ids[:real] = ids_of[:real, a.layer] if a.dump else routes("mixed", rows, b.owned, b.rng)
        geo, x = b.geometry(rows, real), b.ids(ids, real, False)
        lat = ttnn.from_torch(torch.randn(1, 1, rows, 768).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh)
        rl = ttnn.from_torch(torch.rand(1, 1, rows, b.E), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh)
        out = MG.F.allocate((1, 1, geo.cap_rows, 768), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh)
        ds = {}

        def launch(rest):
            MG.rust.REST = rest
            d = MG.dispatch(x, b.owner, geo)  # noqa: B023
            for k in range(geo.max_passes):  # noqa: B023
                MG.gemm(lat, d, rl, *w, out, pass_index=k, clamp=16.0)  # noqa: B023
            if rest not in ds:  # noqa: B023
                ds[rest] = int(b.read(d.schedule)[: geo.columns, 1].sum())  # noqa: B023
            b.free([d.row_map, d.sorted_tokens, d.schedule, d.passes])

        us = replay(ttnn, mesh, {n: (lambda rest=rest: launch(rest)) for n, rest in ARMS["moe"].items()}, a.calls or 10, a.reps)
        tiles = ds[0]
        note({"part": "moe", "rows": rows, "sorted tile rows": tiles, "unused": geo.cap_tiles - tiles, "unused_mb": round((geo.cap_tiles - tiles) * 32 * 3072 / 1e6, 1), "us": us} | summary(us))
        b.free([x, lat, rl, out])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=list(ARMS))
    ap.add_argument("--rows", type=int, nargs="*", default=[3, 6, 9, 12])
    ap.add_argument("--sizes", type=int, nargs="*", default=[256, 1024, 8192])
    ap.add_argument("--cards", type=int, default=2, choices=[1, 2], help="experts; moe runs on one")
    ap.add_argument("--experts", type=int, default=64, help="slots of a layer")
    ap.add_argument("--dump", default="", help="moe: prompt_ids [tokens, layers, 10] of a prompt, else random routes")
    ap.add_argument("--layer", type=int, default=12)
    ap.add_argument("--calls", type=int, default=0, help="launches in a recording, 0: 100 or 10")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mesh = R.open_mesh(a.cards if a.part == "experts" else 1, trace_region_size=96 << 20)
    import ttnn

    res = {"args": vars(a), "runs": [], "ok": False, "load_start": load_avg()}

    def note(r):
        res["runs"].append(r)
        print("TIME", json.dumps(r), flush=True)

    try:
        {"experts": experts, "moe": moe}[a.part](ttnn, mesh, a, note)
        res["ok"] = len(res["runs"]) == len(a.rows if a.part == "experts" else a.sizes)
    finally:
        R.close_mesh(mesh)
        res["load_end"] = load_avg()
        json.dump(res, open(a.out, "w"), indent=1)
    print("RESULT", "ALL OK" if res["ok"] else "FAIL", flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
