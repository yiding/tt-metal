# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Time per call of the kernels that NC95_SMALL_RUST (tt/fused/small_rust.py) chooses between, C++ or Rust, on both cards, in the sizes that
the model passes. One process for an arm; small_rust_time_judge.py compares the runs of both.

For each call, us, the median of --reps:
- trace: --n calls in one trace, execute_trace's time by n: the cards alone. Not for slots, which can't be recorded: it writes a list from the host.
- program: the host's time until the program's description is there; launch: the same with the launch, until the host is free again, with idle
  cards before; whole: the same with the wait for the cards.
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

FAMILIES = ("slots", "prompt")
HD = 256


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
    from models.demos.blackhole.nc95.tt.fused import kv_write
    from models.demos.blackhole.nc95.tt.fused import xcache as XC
    from models.demos.blackhole.nc95.tt.fused import xlayout as XL

    mesh = R.open_mesh(a.cards, trace_region_size=R.TRACE_MB << 20)
    res = {"args": vars(a), "ok": False, "load_start": load_avg(), "us": {}, "bits": {}}
    TILE, RM, D = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG
    g = torch.Generator().manual_seed(a.seed)

    def up(shape, dtype=ttnn.bfloat16, layout=TILE):
        x = torch.randn(shape, generator=g, dtype=torch.float32)
        return ttnn.from_torch(x, dtype=dtype, layout=layout, device=mesh, memory_config=D, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))

    def ints(x, dtype=ttnn.int32):
        return ttnn.from_torch(torch.as_tensor(x, dtype=torch.int32), dtype=dtype, layout=RM, device=mesh, memory_config=D, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))

    def bits(ts):
        h = hashlib.sha256()
        for t in ts:
            t = ttnn.get_device_tensors(t)[0]
            full = ttnn.Shape(list(t.padded_shape))
            x = ttnn.to_torch(ttnn.reshape(t, full, full) if t.layout == TILE else t).contiguous()
            h.update(x.view(torch.int16 if x.dtype == torch.bfloat16 else torch.int32).numpy().tobytes())
        return h.hexdigest()[:16]

    def times(key, call, targets, trace=True, n=a.n):
        """targets: the tensors that call() writes"""
        us = res["us"][key] = {}

        def note(what, ts):
            us[what] = {"median": float(np.median(ts)), "p10": float(np.percentile(ts, 10)), "p90": float(np.percentile(ts, 90))}

        call()
        ttnn.synchronize_device(mesh)
        if trace:
            tid = ttnn.begin_trace_capture(mesh, cq_id=0)
            for _ in range(n):
                call()
            ttnn.end_trace_capture(mesh, tid, cq_id=0)
            ts = []
            for _ in range(a.reps + 1):
                t0 = time.perf_counter()
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                ts.append((time.perf_counter() - t0) / n * 1e6)
            ttnn.release_trace(mesh, tid)
            note("trace", ts[1:])
        real = ttnn.generic_op
        for what in ("program", "launch", "whole"):
            if what == "program":
                ttnn.generic_op = lambda io, d: io[-1]
            try:
                ts = []
                for _ in range(a.host + 1):
                    ttnn.synchronize_device(mesh)
                    t0 = time.perf_counter()
                    call()
                    if what == "whole":
                        ttnn.synchronize_device(mesh)
                    ts.append((time.perf_counter() - t0) * 1e6)
            finally:
                ttnn.generic_op = real
            note(what, ts[1:])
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
            times(f"{count}_misses_slots", lambda: copier.copy([items] * a.cards), [t.banked.t for t in target], trace=False)  # noqa: B023
        copier.close()
        for t in (*staging, *target):
            t.deallocate()

    def prompt():
        S = 32768
        total, pvs = view(S, 2)
        pv = pvs[1]
        ik, small = up((1, 1, total, 128)), up((1, 1, 2048, HD))
        for Tp in (256, 1024, 8192):
            k, ki = up((1, 1, Tp, HD)), up((1, 1, Tp, 128))
            times(f"{Tp}_index_tile_rows", lambda: kv_write.tile_rows(ki, ik, 8192, Tp, pv=pv), [ik])  # noqa: B023
            if Tp == 8192:  # K or V of a pass that goes on behind the small caches
                times("2048_small_tile_rows", lambda: kv_write.tile_rows(k, small, 0, 2048), [small])  # noqa: B023
            if Tp == 1024:
                times("17_small_keep_front", lambda: kv_write.keep_front(k, small, 640, 17), [k])  # noqa: B023
                times("17_index_keep_front", lambda: kv_write.keep_front(ki, ik, 8192, 17, pv=pv), [ki])  # noqa: B023
            free(k, ki)
        free(pv.table, ik, small)

    try:
        for name, run in dict(slots=slots, prompt=prompt).items():
            if name in a.families:
                run()
        res["ok"] = len(res["us"]) > 0
    finally:
        R.close_mesh(mesh)
        res["load_end"] = load_avg()
        json.dump(res, open(a.out, "w"), indent=1)
    print("RESULT", "ALL OK" if res["ok"] else "WRONG", flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
