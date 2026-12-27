# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Time per call of the small data-movement kernels, C++ or Rust (NC95_SMALL_RUST, tt/fused/small_rust.py), on both cards, in the sizes that
the model passes. One process for an arm; small_rust_time_judge.py compares the runs of both.

For each call, us, the median of --reps:
- trace: --n calls in one trace, execute_trace's time by n: the cards alone. Not for slots and layout, which can't be recorded: one writes
  a list from the host, the other makes the tensor that it fills.
- program: the host's time until the program's description is there; launch: the same with the launch, until the host is free again, with idle
  cards before; whole: the same with the wait for the cards. Not for attend and kv, which the server only has in recordings.
`bits`: a hash of what the calls wrote on card 0. Both arms have to have the same: small_rust_check.py says whether it is right.

    python models/demos/blackhole/nc95/tools/small_rust_time.py --arm rust --out rust1.json
"""

import argparse
import hashlib
import json
import os
import time

import numpy as np

from models.demos.blackhole.nc95.tools.common import load_avg

FAMILIES = ("attend", "kv", "slots", "prompt", "pick", "commit", "prefix", "layout")
HQ, HD = 4, 256
GDP = dict(H=12, dk=128, dv=64, C=8448, layers=32)  # of a card


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="*", default=list(FAMILIES), choices=FAMILIES)
    ap.add_argument("--arm", required=True, choices=["cpp", "rust"])
    ap.add_argument("--n", type=int, default=32, help="calls in a trace")
    ap.add_argument("--reps", type=int, default=20, help="of a trace")
    ap.add_argument("--host", type=int, default=100, help="calls for each of the host's times")
    ap.add_argument("--cards", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.environ["NC95_SMALL_RUST"] = "1" if a.arm == "rust" else "0"
    import torch
    import ttnn

    from models.demos.blackhole.nc95.tt import banked_host as BH
    from models.demos.blackhole.nc95.tt import paged as P
    from models.demos.blackhole.nc95.tt import runtime as R
    from models.demos.blackhole.nc95.tt.fused import gdp_commit, kv_rows, kv_write, row_pick, small_rust, sparse_attend
    from models.demos.blackhole.nc95.tt.fused import xcache as XC
    from models.demos.blackhole.nc95.tt.fused import xlayout as XL

    mesh = R.open_mesh(a.cards, trace_region_size=R.TRACE_MB << 20)
    res = {"args": vars(a), "ok": False, "load_start": load_avg(), "us": {}, "bits": {}}
    TILE, RM, D = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG
    g = torch.Generator().manual_seed(a.seed)
    void = lambda _: None  # noqa: E731

    def up(shape, dtype=ttnn.bfloat16, layout=TILE):
        x = torch.randn(shape, generator=g, dtype=torch.float32)
        return ttnn.from_torch(x, dtype=dtype, layout=layout, device=mesh, memory_config=D, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))

    def ints(x, dtype=ttnn.int32):
        return ttnn.from_torch(torch.as_tensor(x, dtype=torch.int32), dtype=dtype, layout=RM, device=mesh, memory_config=D, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))

    def short(t, rows):
        s = list(t.shape)
        return ttnn.reshape(t, ttnn.Shape([1, 1, rows, s[3]]), ttnn.Shape([1, 1, 32, s[3]]))

    def bits(ts):
        h = hashlib.sha256()
        for t in ts:
            t = ttnn.get_device_tensors(t)[0]
            if t.dtype == ttnn.bfloat4_b:
                h.update(XC._writable(ttnn.from_device(t), 0).tobytes())
                continue
            full = ttnn.Shape(list(t.padded_shape))
            x = ttnn.to_torch(ttnn.reshape(t, full, full) if t.layout == TILE else t).contiguous()
            h.update(x.view(torch.int16 if x.dtype == torch.bfloat16 else torch.int32).numpy().tobytes())
        return h.hexdigest()[:16]

    def times(key, call, targets=(), trace=True, host=True, n=a.n):
        """call(): the outputs that it makes, or None. targets: the tensors that it writes"""
        us = res["us"][key] = {}

        def once():
            for t in call() or ():
                ttnn.deallocate(t)

        def note(what, ts):
            us[what] = {"median": float(np.median(ts)), "p10": float(np.percentile(ts, 10)), "p90": float(np.percentile(ts, 90))}

        made = call()
        if made is not None:
            res["bits"][key] = bits(made)
            free(*made)
        once()
        ttnn.synchronize_device(mesh)
        if trace:
            tid = ttnn.begin_trace_capture(mesh, cq_id=0)
            for _ in range(n):
                once()
            ttnn.end_trace_capture(mesh, tid, cq_id=0)
            ts = []
            for _ in range(a.reps + 1):
                t0 = time.perf_counter()
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                ts.append((time.perf_counter() - t0) / n * 1e6)
            ttnn.release_trace(mesh, tid)
            note("trace", ts[1:])
        if host:
            real, idle = ttnn.generic_op, lambda: ttnn.synchronize_device(mesh)
            for what, after in (("program", void), ("launch", void), ("whole", lambda _: idle())):
                if what == "program":
                    ttnn.generic_op = lambda io, d: io[-1]
                try:
                    ts = []
                    for _ in range(a.host + 1):
                        idle()
                        t0 = time.perf_counter()
                        x = call()
                        after(x)
                        ts.append((time.perf_counter() - t0) * 1e6)
                        free(*(x or ()))
                finally:
                    ttnn.generic_op = real
                note(what, ts[1:])
        if targets:
            res["bits"][key] = bits(targets)
        print(f"{key:28s}" + " | ".join(f"{w} {t['median']:9.2f} ({t['p10']:.2f}..{t['p90']:.2f})" for w, t in us.items()) + f" us, bits {res['bits'].get(key)}", flush=True)

    def free(*ts):
        for t in ts:
            ttnn.deallocate(t)

    def view(S, lanes):
        """(all rows of a pool for `lanes` lanes of S rows, with the null block, and their views)"""
        bs = 2048
        pools, width = P.BlockPool(lanes * (S // bs) + 1, bs, order=7), P.table_width(S // bs)
        for l in range(lanes):
            pools.assign(l, S)
        table = ints(torch.as_tensor(pools.table_rows(width)).view(1, 1, P.TABLE_ROWS, width))
        return pools.nblocks * bs, [P.PageView(table, l, bs, S, width, pools) for l in range(lanes)]

    def attend():
        for rows in ([3], [3, 3], [3] * 3, [3] * 4, [1], [6]):
            first = np.cumsum([0, *rows])
            calls = [(int(f), r) for f, r in zip(first, rows)]
            q = short(up((1, 1, 32, HQ * HD)), sum(rows))
            ys = [up((1, 32, r, HD), layout=RM) for r in rows]
            one, key = len(rows) == 1, f"{len(rows)}x{rows[0]}"
            times(f"{key}_q_rows", lambda: [sparse_attend.q_rows(q, HQ)] if one else list(sparse_attend.q_rows_lanes(q, HQ, calls)), host=False)  # noqa: B023
            times(f"{key}_o_rows", lambda: [sparse_attend.o_rows(ys[0], HQ) if one else sparse_attend.o_rows_lanes(ys, HQ, calls)], host=False)  # noqa: B023
            free(q, *ys)

    def kv():
        S, rows = 16384, 3
        total, pvs = view(S, 4)
        ik, kvp = up((1, 1, total, 128)), up((1, 1, total, 2 * HD), layout=RM)
        small = [[up((1, 1, 2048, HD)) for _ in "kv"] for _ in range(4)]
        for lanes in (1, 2, 3, 4):
            k, v, ki = (short(up((1, 1, 32, w)), lanes * rows) for w in (HD, HD, 128))
            for what, start in (("deep", 9000), ("small", 700)):  # the first 2048 rows go to the small caches too
                pos = [ints([start + 31 * l]) for l in range(lanes)]
                form = [([(k, small[l][0]), (v, small[l][1]), (ki, ik, None, pvs[l]), (v, kvp, 0, pvs[l]), (k, kvp, 2 * HD, pvs[l])], pos[l], l * rows) for l in range(lanes)]
                times(f"{lanes}x{rows}_{what}_kv", lambda: void(kv_write.run_lanes(form, rows)), [ik, kvp, *(t for p in small for t in p)], host=False)  # noqa: B023
                free(*pos)
            free(k, v, ki)
        free(pvs[0].table, ik, kvp, *(t for p in small for t in p))

    def slots():
        E, layers, staged = 16, 4, 8  # the server stages at most 8 for a copy, so 16 misses are two copies of 8
        lay = {(k, e): (lambda b: XL.Layout(b.E, b.KT, b.NT, b.BW, b.KS, b.order))(BH.matrix_layout(k, e)) for k in ("w1", "w2") for e in (1, E)}
        twin = lambda k, e: XC.banked_twin(mesh, a.cards, lay[k, e])  # noqa: E731
        staging, target = [twin(k, 1) for _ in range(staged) for k in ("w1", "w2")], [twin(k, E) for _ in range(layers) for k in ("w1", "w2")]
        rng = np.random.default_rng(a.seed)
        for t in staging:
            for x in t.views:
                x[:] = rng.integers(0, 256, x.size, np.uint8)
        for t in (*staging, *target):
            t.write()
        copier = XC.SlotCopier(mesh, a.cards, XC.expert_run(lay["w1", 1]), capacity=2 * staged)
        copier.know([t.banked for t in staging], [t.banked for t in target])
        for count in (1, 4, 8):
            items = [(staging[2 * j + w].banked, 0, target[2 * (j % layers) + w].banked, (3 * j + 1) % E) for j in range(count) for w in range(2)]
            times(f"{count}_misses_slots", lambda: void(copier.copy([items] * a.cards)), [t.banked.t for t in target], trace=False)  # noqa: B023
        copier.close()
        for t in (*staging, *target):
            t.deallocate()

    def prompt():
        S = 32768
        total, pvs = view(S, 2)
        pv = pvs[1]
        kvp, ik, small = up((1, 1, total, 2 * HD), layout=RM), up((1, 1, total, 128)), up((1, 1, 2048, HD))
        for Tp in (256, 1024, 8192):
            k, v, ki = up((1, 1, Tp, HD)), up((1, 1, Tp, HD)), up((1, 1, Tp, 128))
            n = min(a.n, 8) if Tp == 8192 else a.n
            for T, lo in ((Tp, 0), (Tp - 100, 17)):
                times(f"{Tp}_{'whole' if T == Tp else 'part'}_chunk_rows", lambda: void(kv_write.chunk_rows(k, v, kvp, 8192, T, lo=lo, pv=pv)), [kvp], n=n)  # noqa: B023
            times(f"{Tp}_index_tile_rows", lambda: void(kv_write.tile_rows(ki, ik, 8192, Tp, pv=pv)), [ik])  # noqa: B023
            if Tp == 8192:  # K or V of a pass that goes on behind the small caches
                times("2048_small_tile_rows", lambda: void(kv_write.tile_rows(k, small, 0, 2048)), [small])  # noqa: B023
            if Tp == 1024:
                times("17_small_keep_front", lambda: void(kv_write.keep_front(k, small, 640, 17)), [k])  # noqa: B023
                times("17_index_keep_front", lambda: void(kv_write.keep_front(ki, ik, 8192, 17, pv=pv)), [ki])  # noqa: B023
            free(k, v, ki)
        free(pv.table, kvp, ik, small)

    def pick():
        for dt, name in ((ttnn.bfloat16, "bf16"), (ttnn.float32, "fp32")):
            x = up((1, 1, 1024, 3072), dt)
            times(f"{name}_pick", lambda: [row_pick.run(x, 700)])  # noqa: B023
            free(x)

    def commit():
        H, dk, dv, C, R, n = GDP["H"], GDP["dk"], GDP["dv"], GDP["C"], 3, GDP["layers"]
        states = [dict(fused=True, S=up((1, H, dk, dv), ttnn.float32), snap=up((R, H, dk, dv), ttnn.float32), win=short(up((1, 1, 32, C)), 3),
                       hist=short(up((1, 1, 32, C)), R + 3)) for _ in range(n)]
        abuf = ints(torch.tensor([[1, 2] + [0] * 30]), ttnn.uint32)
        targets = [t for s in states for t in (s["S"], s["win"])]
        times("host_commit", lambda: void(gdp_commit.run(states, 0)), targets)
        times("told_commit", lambda: void(gdp_commit.run(states, [0] * n, abuf=abuf)), targets)
        times("all_accepted_commit", lambda: void(gdp_commit.run(states, [1] * n, abuf=abuf)), targets)
        free(abuf, *(s[x] for s in states for x in ("S", "snap", "win", "hist")))

    def prefix():
        S, layers, chunk = 8192, 9, 1024  # prefix_store.RowStaging: a piece of 1024 rows of all layers
        caches = [kv_rows.Pair(up((1, 1, S, 2 * HD), layout=RM), up((1, 1, S, 128))) for _ in range(layers)]
        stage = kv_rows.Pair(up((1, 1, layers * chunk, 2 * HD), layout=RM), up((1, 1, layers * chunk, 128)))
        for rows in (chunk, 64):
            save = [kv_rows.Job(p, 4096, stage, l * chunk, rows) for l, p in enumerate(caches)]
            load = [kv_rows.Job(stage, l * chunk, p, 2048, rows) for l, p in enumerate(caches)]
            times(f"{rows}_save_prefix", lambda: kv_rows.run(save), [stage.kv, stage.ik])  # noqa: B023
            times(f"{rows}_restore_prefix", lambda: kv_rows.run(load), [t for p in caches for t in (p.kv, p.ik)])  # noqa: B023
        free(*(t for p in (*caches, stage) for t in (p.kv, p.ik)))

    def layout():
        for kind in ("w1", "w2"):
            lay = BH.matrix_layout(kind, 64)
            w = up((1, lay.E, lay.KT * 32, lay.NT * 32), ttnn.bfloat4_b)
            times(f"{kind}_layout", lambda: [XL.relayout(w, lay.BW, lay.KS, lay.order)[0]], trace=False)  # noqa: B023
            free(w)

    try:
        for name, run in dict(attend=attend, kv=kv, slots=slots, prompt=prompt, pick=pick, commit=commit, prefix=prefix, layout=layout).items():
            if name in a.families:
                run()
        res["ok"] = len(res["us"]) > 0 and not any(r["cpp" if a.arm == "rust" else "rust"] for r in small_rust.RAN.values())
    finally:
        R.close_mesh(mesh)
        res["ran"], res["load_end"] = small_rust.RAN, load_avg()
        json.dump(res, open(a.out, "w"), indent=1)
    print("RESULT", "ALL OK" if res["ok"] else "WRONG", flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
