# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Time per call of head_unshard and logit_mask on both cards, for each number of --rows, and their results against the host.

Families:
    unshard   head_unshard.run of the four chunks of a card's head (made up shards in the layout of the head's matmul)
    mask      logit_mask by a table of sets, for each of --kinds: every row has a set of this kind
    store     a new set into the table, by the host: a copy and a program
unshard and mask run --n times within one trace, and the time is execute_trace's by n, with the profiler off; store is timed in a loop of --n with
the wait for the device after it. After the runs the logits' bits, and the table's, have to be those worked out on the host.
Kinds: none (no row has a set), loose (3000 random tokens not permitted), half (every other token, by chance), strict (40 tokens permitted).

    python models/demos/blackhole/nc95/tools/mask_micro.py --out micro.json
"""

import argparse
import json
import os
import time

import numpy as np

from models.demos.blackhole.nc95.tools.common import load_avg

V, Vc, CHUNKS, PER = 262144, 131072, 4, 22  # columns of the logits, of a card's; the head's chunks (tt/head.DEFAULT), tiles of a core's shard
MINUS_INF = 0xFF800000


def permitted(kind, g):
    """[V] bool, or None: a row without a set"""
    if kind == "none":
        return None
    if kind == "half":
        return g.random(V) < 0.5
    b = np.full(V, kind == "loose")
    b[g.choice(V, {"loose": 3000, "strict": 40}[kind], replace=False)] ^= True
    return b


def words(b):
    return None if b is None else np.packbits(b, bitorder="little").view(np.int32).copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="*", default=["unshard", "mask"], choices=["unshard", "mask", "store"])
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3, 6, 12])
    ap.add_argument("--kinds", nargs="*", default=["none", "loose", "half", "strict"], choices=["none", "loose", "half", "strict"])
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    import ttnn

    from models.demos.blackhole.nc95.tt import grammar as GR
    from models.demos.blackhole.nc95.tt import runtime as R
    from models.demos.blackhole.nc95.tt.fused import head_unshard

    mesh = R.open_mesh(2, trace_region_size=R.TRACE_MB << 20)
    res = {"args": vars(a), "ok": False, "load_start": load_avg(), "us": {}, "bitwise": {}}
    g, D = np.random.default_rng(a.seed), ttnn.DRAM_MEMORY_CONFIG
    by_card, same = ttnn.ShardTensorToMesh(mesh, dim=3), ttnn.ReplicateTensorToMesh(mesh)
    bits = lambda *shape: g.integers(0, 1 << 32, shape, np.uint32)  # noqa: E731
    whole = lambda x: torch.from_numpy(x.view(np.float32).copy())  # noqa: E731
    host = lambda x, m: ttnn.from_torch(whole(x), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=m)  # noqa: E731
    back = lambda t: np.concatenate([ttnn.to_torch(d).contiguous().numpy().view(np.uint32) for d in ttnn.get_device_tensors(t)], axis=3)  # noqa: E731
    ok, table = True, None

    def trace(call):
        call()  # the program is there before the recording
        ttnn.synchronize_device(mesh)
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        for _ in range(a.n):
            call()
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        return tid

    def play(tid):
        t0 = time.perf_counter()
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        return time.perf_counter() - t0

    def note(key, run, right):
        """run() -> seconds of --n calls; right(): whether the results are the host's"""
        nonlocal ok
        t = [run() / a.n * 1e6 for _ in range(a.reps)]
        good = bool(right())
        ok &= good
        res["us"][key], res["bitwise"][key] = {"median": float(np.median(t)), "min": min(t), "max": max(t), "all": t}, {"calls": a.n, "ok": good}
        print(f"{key:22s} {np.median(t):8.2f} ({min(t):.2f}..{max(t):.2f}) us per call; {'right' if good else 'WRONG'}", flush=True)

    try:
        if set(a.families) & {"mask", "store"}:
            table = GR.MaskTable(mesh, V, 2)
        for T in a.rows:
            if "unshard" in a.families:
                tiles = Vc // 32 // CHUNKS
                grid = ttnn.num_cores_to_corerangeset(-(-tiles // PER), mesh.compute_with_storage_grid_size(), row_wise=True)
                l1 = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(grid, [32, PER * 32], ttnn.ShardOrientation.ROW_MAJOR))
                made = [bits(1, 1, T, tiles * 32) for _ in range(CHUNKS)]
                ys = [ttnn.to_device(host(x, same), mesh, memory_config=l1) for x in made]
                want = np.concatenate(made * 2, axis=3)
                lg = ttnn.to_device(host(np.zeros_like(want), by_card), mesh, memory_config=D)
                tid = trace(lambda: head_unshard.run(ys, [i * tiles for i in range(CHUNKS)], lg))
                ttnn.copy_host_to_device_tensor(host(np.zeros_like(want), by_card), lg)  # what the recording's runs write is compared
                note(f"T{T}_unshard", lambda: play(tid), lambda: np.array_equal(back(lg), want))
                ttnn.release_trace(mesh, tid)
                for t in [*ys, lg]:
                    ttnn.deallocate(t)
            if "mask" in a.families:
                x = bits(1, 1, T, V)
                lg = ttnn.to_device(host(x, by_card), mesh, memory_config=D)
                tid = trace(lambda: table.apply(lg))
                for kind in a.kinds:
                    sets, want = [permitted(kind, g) for _ in range(T)], x.copy()
                    for r, b in enumerate(sets):
                        if b is not None:
                            want[0, 0, r, ~b] = MINUS_INF
                    ttnn.copy_host_to_device_tensor(host(x, by_card), lg)
                    table.set_rows([words(b) for b in sets])
                    note(f"T{T}_{kind}_mask", lambda: play(tid), lambda: np.array_equal(back(lg), want))
                ttnn.release_trace(mesh, tid)
                ttnn.deallocate(lg)
        if "store" in a.families:
            sets = [words(permitted("half", g)) for _ in range(a.n)]

            def put():
                t0 = time.perf_counter()
                for i, s in enumerate(sets):
                    table._upload(i, s)
                ttnn.synchronize_device(mesh)
                return time.perf_counter() - t0

            def stored():  # a set's pages, card by card
                there = back(table.sets)[0, 0].reshape(-1, table.pages, V // 32 // table.pages)
                return all(np.array_equal(t, s.view(np.uint32).reshape(2, table.pages, -1).transpose(1, 0, 2).reshape(table.pages, -1)) for t, s in zip(there, sets))

            note("store", put, stored)
        res["ok"] = ok and len(res["us"]) > 0
    finally:
        R.close_mesh(mesh)
        res["load_end"] = load_avg()
        json.dump(res, open(a.out, "w"), indent=1)
    print("RESULT", "ALL OK" if res["ok"] else "WRONG", flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
