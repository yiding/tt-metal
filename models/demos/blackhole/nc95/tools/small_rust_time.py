# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Time per call of the small data-movement kernels, C++ against Rust (NC95_SMALL_RUST, tt/fused/small_rust.py), on both cards, in the sizes
of the server.

Two numbers for each call:
- trace: --n calls in one trace, execute_trace's time by n. The time on the cards, without the host. Not for slots and layout, which can't be
  recorded: one writes a list from the host, the other makes the tensor that it fills.
- loop: --n calls from Python, with the wait for the device after them. The server calls prompt, pick, commit, prefix and slots like this, so
  what the host does for a call counts, too.
The arms take turns, forward and backward: `both` (C++, as in i3_micro) and `rust`. Each has its own targets. After the runs the two arms'
targets, or outputs, have to have the same bits, in which case `mismatched` is 0. small_rust_check.py says whether they are the right ones.

    python models/demos/blackhole/nc95/tools/small_rust_time.py --out micro.json
"""

import argparse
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
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--reps", type=int, default=16)
    ap.add_argument("--cards", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    import ttnn

    from models.demos.blackhole.nc95.tt import banked_host as BH
    from models.demos.blackhole.nc95.tt import paged as P
    from models.demos.blackhole.nc95.tt import runtime as R
    from models.demos.blackhole.nc95.tt.fused import gdp_commit, kv_rows, kv_write, row_pick, small_rust, sparse_attend
    from models.demos.blackhole.nc95.tt.fused import xcache as XC
    from models.demos.blackhole.nc95.tt.fused import xlayout as XL

    mesh = R.open_mesh(a.cards, trace_region_size=R.TRACE_MB << 20)
    res = {"args": vars(a), "ok": False, "load_start": load_avg(), "us": {}, "bitwise": {}}
    TILE, RM, D, ok = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, True
    g = torch.Generator().manual_seed(a.seed)
    ARMS = ("both", "rust")
    void = lambda _: None  # noqa: E731

    def up(shape, dtype=ttnn.bfloat16, layout=TILE):
        x = torch.randn(shape, generator=g, dtype=torch.float32)
        return ttnn.from_torch(x, dtype=dtype, layout=layout, device=mesh, memory_config=D, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))

    def each(make):
        """A tensor for each arm, with the same numbers"""
        state, out = g.get_state(), {}
        for n in ARMS:
            g.set_state(state)
            out[n] = make()
        return out

    def ints(x, dtype=ttnn.int32):
        return ttnn.from_torch(torch.as_tensor(x, dtype=torch.int32), dtype=dtype, layout=RM, device=mesh, memory_config=D, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))

    def short(t, rows):
        s = list(t.shape)
        return ttnn.reshape(t, ttnn.Shape([1, 1, rows, s[3]]), ttnn.Shape([1, 1, 32, s[3]]))

    def back(t):
        full = ttnn.Shape(list(t.padded_shape))
        return [ttnn.to_torch(x) for x in ttnn.get_device_tensors(ttnn.reshape(t, full, full) if t.layout == TILE and t.dtype != ttnn.bfloat4_b else t)]

    def differ(xs, ys):
        bits = lambda t: t.contiguous().view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)  # noqa: E731
        return sum(not torch.equal(bits(p), bits(q)) for x, y in zip(xs, ys) for p, q in zip(back(x), back(y)))

    def turns(run):
        ts = {n: [] for n in ARMS}
        for r in range(a.reps):
            for n in ARMS[:: 1 if r % 2 == 0 else -1]:
                os.environ[small_rust.SWITCH] = "1" if n == "rust" else "0"
                ts[n].append(run(n))
        return ts

    def times(key, call, targets=None, trace=True, n=a.n, wrong=None):
        """call(arm): the outputs that it makes, or None. targets: {arm: tensors that it writes}"""
        nonlocal ok
        made, tid = {}, {}
        for arm in ARMS:
            os.environ[small_rust.SWITCH] = "1" if arm == "rust" else "0"
            made[arm] = call(arm)
        if made["both"] is not None:
            wrong = differ(made["both"], made["rust"])
            for t in (*made["both"], *made["rust"]):
                ttnn.deallocate(t)

        def many(arm):
            for _ in range(n):
                for t in call(arm) or ():
                    ttnn.deallocate(t)

        ttnn.synchronize_device(mesh)
        for arm in ARMS if trace else ():
            os.environ[small_rust.SWITCH] = "1" if arm == "rust" else "0"
            tid[arm] = ttnn.begin_trace_capture(mesh, cq_id=0)
            many(arm)
            ttnn.end_trace_capture(mesh, tid[arm], cq_id=0)

        def played(arm):
            t0 = time.perf_counter()
            ttnn.execute_trace(mesh, tid[arm], cq_id=0, blocking=True)
            return (time.perf_counter() - t0) / n * 1e6

        def looped(arm):
            t0 = time.perf_counter()
            many(arm)
            ttnn.synchronize_device(mesh)
            return (time.perf_counter() - t0) / n * 1e6

        for how, run in (("trace", played), ("loop", looped)) if trace else (("loop", looped),):
            ts = turns(run)
            res["us"][f"{key}_{how}"] = {m: {"median": float(np.median(t)), "min": min(t), "max": max(t), "all": t} for m, t in ts.items()}
            print(f"{key + '_' + how:34s}" + " | ".join(f"{m} {np.median(t):9.2f} ({min(t):.2f}..{max(t):.2f})" for m, t in ts.items()) + " us per call", flush=True)
        for t in tid.values():
            ttnn.release_trace(mesh, t)
        if targets:
            wrong = differ(targets["both"], targets["rust"])
        elif callable(wrong):
            wrong = wrong()
        assert wrong is not None, key
        ok &= not wrong
        for how in ("trace", "loop") if trace else ("loop",):
            res["bitwise"][f"{key}_{how}"] = {"calls": n, "mismatched": {"rust": wrong}}
        if wrong:
            print("DIFFERENT", key, wrong, flush=True)

    def free(*ts):
        for t in ts:
            ttnn.deallocate(t)

    def view(S, lanes, spare=0):
        """(all rows of a pool for `lanes` lanes of S rows, their views)"""
        bs = 2048
        pools, width = P.BlockPool(lanes * (S // bs) + spare, bs, order=7), P.table_width(S // bs)
        for l in range(lanes):
            pools.assign(l, S)
        table = ints(torch.as_tensor(pools.table_rows(width)).view(1, 1, P.TABLE_ROWS, width))
        return pools.nblocks * bs, [P.PageView(table, l, bs, S, width, pools) for l in range(lanes)]

    def attend():
        for rows in ([1], [3], [6], [3, 3], [3] * 4, [6] * 4):
            first = np.cumsum([0, *rows])
            calls = [(int(f), r) for f, r in zip(first, rows)]
            q = short(up((1, 1, 32, HQ * HD)), sum(rows))
            ys = [up((1, 32, r, HD), layout=RM) for r in rows]
            one = len(rows) == 1
            key = f"{len(rows)}x{rows[0]}"
            times(f"{key}_q_rows", lambda _: [sparse_attend.q_rows(q, HQ)] if one else list(sparse_attend.q_rows_lanes(q, HQ, calls)))
            times(f"{key}_o_rows", lambda _: [sparse_attend.o_rows(ys[0], HQ) if one else sparse_attend.o_rows_lanes(ys, HQ, calls)])
            free(q, *ys)

    def kv():
        S, rows = 16384, 3
        total, pvs = view(S, 4)
        ik, kvp = each(lambda: up((1, 1, total, 128))), each(lambda: up((1, 1, total, 2 * HD), layout=RM))
        small = each(lambda: [[up((1, 1, 2048, HD)) for _ in "kv"] for _ in range(4)])
        for lanes in (1, 2, 4):
            k, v, ki = (short(up((1, 1, 32, w)), lanes * rows) for w in (HD, HD, 128))
            for what, start in (("small", 700), ("deep", 9000)):  # the first rows go to the small caches too
                pos = [ints([start + 31 * l]) for l in range(lanes)]

                def call(arm):
                    kv_write.run_lanes([([(k, small[arm][l][0]), (v, small[arm][l][1]), (ki, ik[arm], None, pvs[l]),
                                          (v, kvp[arm], 0, pvs[l]), (k, kvp[arm], 2 * HD, pvs[l])], pos[l], l * rows) for l in range(lanes)], rows)  # noqa: B023

                times(f"{lanes}x{rows}_{what}_kv", call, {n: [ik[n], kvp[n], *(t for p in small[n] for t in p)] for n in ARMS})
                free(*pos)
            free(k, v, ki)
        free(pvs[0].table, *ik.values(), *kvp.values(), *(t for n in ARMS for p in small[n] for t in p))

    def slots():
        E, layers, staged = 16, 4, 8
        lay = {(k, e): BH.matrix_layout(k, e) for k in ("w1", "w2") for e in (1, E)}
        twin = lambda k, e: XC.banked_twin(mesh, a.cards, lay[k, e])  # noqa: E731
        staging = [twin(k, 1) for _ in range(staged) for k in ("w1", "w2")]
        rng = np.random.default_rng(a.seed)
        for t in staging:
            for view_ in t.views:
                view_[:] = rng.integers(0, 256, view_.size, np.uint8)
            t.write()
        target = {n: [twin(k, E) for _ in range(layers) for k in ("w1", "w2")] for n in ARMS}
        for ts in target.values():
            for t in ts:
                t.write()
        copier = {}
        for n in ARMS:
            os.environ[small_rust.SWITCH] = "1" if n == "rust" else "0"
            copier[n] = XC.SlotCopier(mesh, a.cards, XC.expert_run(lay["w1", 1]), capacity=2 * staged)
            copier[n].know([t.banked for t in staging], [t.banked for t in target[n]])
        for count in (1, 4, 8):
            items = {n: [(staging[2 * j + w].banked, 0, target[n][2 * (j % layers) + w].banked, (3 * j + 1) % E) for j in range(count) for w in range(2)] for n in ARMS}

            def differ_slots():
                return sum(not np.array_equal(XC._writable(ttnn.from_device(p.banked.t), d), XC._writable(ttnn.from_device(q.banked.t), d))
                           for p, q in zip(target["both"], target["rust"]) for d in range(a.cards))

            times(f"{count}_experts_slots", lambda n: void(copier[n].copy([items[n]] * a.cards)), trace=False, wrong=differ_slots)  # noqa: B023
        for n in ARMS:
            copier[n].close()
        for t in (*staging, *target["both"], *target["rust"]):
            t.deallocate()

    def prompt():
        Tp, S = 8192, 32768
        total, pvs = view(S, 2)
        pv = pvs[1]
        k, v, ki = up((1, 1, Tp, HD)), up((1, 1, Tp, HD)), up((1, 1, Tp, 128))
        kvp = each(lambda: up((1, 1, total, 2 * HD), layout=RM))
        for T, lo in ((8192, 0), (700, 0), (8192, 17)):
            times(f"{T}_{lo}_chunk_rows", lambda n: void(kv_write.chunk_rows(k, v, kvp[n], 8192, T, lo=lo, pv=pv)), {n: [kvp[n]] for n in ARMS}, n=max(1, a.n // 4))  # noqa: B023
        free(*kvp.values())
        ik, small = each(lambda: up((1, 1, total, 128))), each(lambda: up((1, 1, 2048, HD)))
        times("8192_index_tile_rows", lambda n: void(kv_write.tile_rows(ki, ik[n], 8192, 8192, pv=pv)), {n: [ik[n]] for n in ARMS})
        times("2048_small_tile_rows", lambda n: void(kv_write.tile_rows(k, small[n], 0, 2048)), {n: [small[n]] for n in ARMS})
        ks, kis = each(lambda: up((1, 1, 1024, HD))), each(lambda: up((1, 1, 1024, 128)))
        times("17_small_keep_front", lambda n: void(kv_write.keep_front(ks[n], small[n], 640, 17)), {n: [ks[n], small[n]] for n in ARMS})
        times("17_index_keep_front", lambda n: void(kv_write.keep_front(kis[n], ik[n], 8192, 17, pv=pv)), {n: [kis[n], ik[n]] for n in ARMS})
        free(pv.table, k, v, ki, *(t for d in (ik, small, ks, kis) for t in d.values()))

    def pick():
        for dt, name in ((ttnn.bfloat16, "bf16"), (ttnn.float32, "fp32")):
            x = up((1, 1, 1024, 3072), dt)
            times(f"{name}_pick", lambda _: [row_pick.run(x, 700)])  # noqa: B023
            free(x)

    def commit():
        H, dk, dv, C, R = GDP["H"], GDP["dk"], GDP["dv"], GDP["C"], 3
        states = each(lambda: [dict(fused=True, S=up((1, H, dk, dv), ttnn.float32), snap=up((R, H, dk, dv), ttnn.float32), win=short(up((1, 1, 32, C)), 3),
                                    hist=short(up((1, 1, 32, C)), R + 3)) for _ in range(GDP["layers"])])
        abuf = ints(torch.tensor([[1, 2] + [0] * 30]), ttnn.uint32)
        targets = {n: [t for s in states[n] for t in (s["S"], s["win"])] for n in ARMS}
        n = GDP["layers"]
        times("host_commit", lambda arm: void(gdp_commit.run(states[arm], 0)), targets)
        times("told_commit", lambda arm: void(gdp_commit.run(states[arm], [0] * n, abuf=abuf)), targets)
        times("all_accepted_commit", lambda arm: void(gdp_commit.run(states[arm], [1] * n, abuf=abuf)), targets)
        free(abuf, *(s[x] for m in ARMS for s in states[m] for x in ("S", "snap", "win", "hist")))

    def prefix():
        S, layers = 8192, 9
        caches = [kv_rows.Pair(up((1, 1, S, 2 * HD), layout=RM), up((1, 1, S, 128))) for _ in range(layers)]
        stage = each(lambda: kv_rows.Pair(up((1, 1, layers * 2048, 2 * HD), layout=RM), up((1, 1, layers * 2048, 128))))
        for rows, count in ((2048, 1), (2048, layers), (256, layers), (32, 1)):
            jobs = {n: [kv_rows.Job(caches[l], 4096, stage[n], l * 2048, rows) for l in range(count)] for n in ARMS}
            times(f"{count}x{rows}_prefix", lambda n: kv_rows.run(jobs[n]), {n: [stage[n].kv, stage[n].ik] for n in ARMS})  # noqa: B023
        free(*(t for p in (*caches, *stage.values()) for t in (p.kv, p.ik)))

    def layout():
        for kind in ("w1", "w2"):
            lay = BH.matrix_layout(kind, 64)
            w = up((1, lay.E, lay.KT * 32, lay.NT * 32), ttnn.bfloat4_b)
            outs = {}
            for arm in ARMS:
                os.environ[small_rust.SWITCH] = "1" if arm == "rust" else "0"
                outs[arm] = XL.relayout(w, lay.BW, lay.KS, lay.order)[0]
            wrong = sum(not np.array_equal(XC._writable(ttnn.from_device(outs["both"]), d), XC._writable(ttnn.from_device(outs["rust"]), d)) for d in range(a.cards))
            free(*outs.values())

            def call(_):
                free(XL.relayout(w, lay.BW, lay.KS, lay.order)[0])  # noqa: B023

            times(f"{kind}_layout", call, trace=False, n=2, wrong=wrong)
            free(w)

    try:
        for name, run in dict(attend=attend, kv=kv, slots=slots, prompt=prompt, pick=pick, commit=commit, prefix=prefix, layout=layout).items():
            if name in a.families:
                run()
        res["ok"] = ok and len(res["us"]) > 0 and not any(r["cpp_because"] for r in small_rust.RAN.values())
    finally:
        os.environ[small_rust.SWITCH] = "0"
        R.close_mesh(mesh)
        res["ran"], res["load_end"] = small_rust.RAN, load_avg()
        json.dump(res, open(a.out, "w"), indent=1)
    print("RESULT", "ALL OK" if res["ok"] else "WRONG", flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
