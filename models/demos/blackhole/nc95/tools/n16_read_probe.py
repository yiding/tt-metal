# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N16 item 1 probe: DRAM read rate of expert-weight read patterns (tt/fused/xprobe), one card, traced.

An expert matrix is [768, 4096] bfp4_b (24 x 128 tiles, 1.69 MB); every pattern reads `slots` whole experts (w1-like)
with the data discarded. Patterns:

  cur          interleaved, experts_idx's reader: 64 cores x 2 columns, 24 single-tile reads per (slot, column) at a
               128-tile stride (all in one bank), barrier per column
  cur_deep     the same reads, one barrier per core at the end (reads limited only by the NoC queue)
  colmaj       interleaved, column-major tile order (a column's 24 tiles on consecutive pages = 8 banks round robin)
  ds_r<R>      DRAM width-sharded over the 8 banks (bank b = columns 16b..16b+15, row-major tiles in the shard: the
               layout ttnn.to_memory_config gives), R cores per bank next to it, each its 16/R columns: 24 runs of
               16/R tiles at a 16-tile stride per slot
  dsc_r<R>     the same bank split but each core's columns contiguous in the bank (24 x 16/R tiles in one run per slot)
  ..._runs<N>  (dsc) the core's run as N consecutive reads (e.g. r8 runs2 = 13.8 KB reads: one column of 24 tiles)
  ..._split    half of the slots on the writer RISC (NoC1)
  ..._bar<B>   barrier every B columns (mode 0) / runs (mode 1) instead of the default

    python models/demos/blackhole/nc95/tools/n16_read_probe.py --slots 5 15 --out probe.json
"""

import argparse
import json
import os
import random
import time

from models.demos.blackhole.nc95.tt import runtime as R

LT, HT = 24, 128
BF4_TILE = 576
EXPERT_BYTES = LT * HT * BF4_TILE
BANKS = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts", type=int, default=256)
    ap.add_argument("--slots", type=int, nargs="*", default=[5, 15])
    ap.add_argument("--patterns", nargs="*", default=[
        "base", "cur", "cur_deep", "cur_split", "colmaj", "colmaj_deep",
        "ds_r1", "ds_r2", "ds_r4", "ds_r8", "ds_r2_split", "ds_r4_split",
        "dsc_r1", "dsc_r2", "dsc_r4", "dsc_r8", "dsc_r4_split", "dsc_r8_split", "dsc_r8_runs2",
        "dsc_r8_runs2_split", "dsc_r8_runs4", "dsc_r4_runs4"])
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--replays", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1, trace_region_size=(32 << 20))
    import ttnn

    from models.demos.blackhole.nc95.tt import fused as F
    from models.demos.blackhole.nc95.tt.fused import resid

    rng = random.Random(a.seed)
    E = a.experts
    shape = [1, E, LT * 32, HT * 32]
    w_il = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.bfloat4_b, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
    spec = ttnn.ShardSpec(ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(BANKS - 1, 0))]),
                          (E * LT * 32, HT * 32 // BANKS), ttnn.ShardOrientation.ROW_MAJOR)
    ds_mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)
    w_ds = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.bfloat4_b, ttnn.TILE_LAYOUT, mesh, ds_mc)
    bank_cols = HT // BANKS
    bank_expert_bytes = LT * bank_cols * BF4_TILE

    asg = mesh.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.RISCV_0_default, ttnn.MeshCoordinate(0, 0))
    bank_core = [(int(asg[b].x), int(asg[b].y)) for b in sorted(asg)]
    g = mesh.compute_with_storage_grid_size()
    allc = [(x, y) for x in range(g.x) for y in range(g.y)]

    def bank_cores(r):
        used, out = set(bank_core), []
        for b in range(BANKS):
            bx, by = bank_core[b]
            cs = [bank_core[b]]
            for c in sorted(allc, key=lambda c: (abs(c[0] - bx) + abs(c[1] - by), c)):
                if len(cs) == r:
                    break
                if c not in used:
                    used.add(c)
                    cs.append(c)
            out.append(cs)
        return out

    def pad(v, n=4 + 40):
        # fixed runtime-arg count: generic_op's program cache reuses a program with the first call's arg count
        assert len(v) <= n
        return v + [0] * (n - len(v))

    def build(pat, slots):
        parts = pat.split("_")
        name, flags = parts[0], parts[1:]
        split = "split" in flags
        bar = next((int(f[3:]) for f in flags if f.startswith("bar")), None)
        deep = "deep" in flags
        rr = next((int(f[1:]) for f in flags if f.startswith("r") and f[1:].isdigit()), 1)
        named = dict(lt=LT, ht=HT, tile_bytes=BF4_TILE, ring_bytes=96 * 1024, ncols=1, sk=0, sn=0, bar=1, runs=1,
                     run_bytes=BF4_TILE, stride_bytes=0, bank_expert_bytes=bank_expert_bytes)
        jobs = []  # (core (x, y), [n0|bank, core_off])
        if name in ("base", "cur", "colmaj"):
            named.update(mode=0, ncols=2, sk=HT if name != "colmaj" else 1, sn=1 if name != "colmaj" else LT)
            named["bar"] = bar or (2 * slots if deep else 1)
            cores = resid.cores_for(mesh, 64)
            jobs = [((c.x, c.y), [2 * i, 0]) for i, c in enumerate(cores)]
            t, nbytes = w_il, slots * EXPERT_BYTES
        elif name in ("ds", "dsc"):
            cols = bank_cols // rr
            if name == "ds":
                named.update(mode=1, runs=LT, run_bytes=cols * BF4_TILE, stride_bytes=bank_cols * BF4_TILE)
            else:
                nr = next((int(f[4:]) for f in flags if f.startswith("runs")), 1)  # the core's run in nr pieces
                named.update(mode=1, runs=nr, run_bytes=LT * cols * BF4_TILE // nr, stride_bytes=LT * cols * BF4_TILE // nr)
            named["bar"] = bar or (named["runs"] if not deep else named["runs"] * slots)
            for b, cs in enumerate(bank_cores(rr)):
                for j, c in enumerate(cs):
                    off = j * cols * BF4_TILE if name == "ds" else j * LT * cols * BF4_TILE
                    jobs.append((c, [b, off]))
            t, nbytes = w_ds, slots * EXPERT_BYTES
        else:
            raise ValueError(pat)
        if name == "base":
            slots_l, nbytes = [], 0
        else:
            slots_l = rng.sample(range(E), slots)
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c, _ in jobs])
        ct = F.accessor_args(t)
        h = (len(slots_l) + 1) // 2 if split else len(slots_l)
        r_rt = [(ttnn.CoreCoord(*c), pad([t.buffer_address(), *ja, h, *slots_l[:h]])) for c, ja in jobs]
        ks = [F.reader(F.kernel_source("xprobe", "read.cpp"), crs, ct, r_rt, named=named)]
        if split:
            w_rt = [(ttnn.CoreCoord(*c), pad([t.buffer_address(), *ja, len(slots_l) - h, *slots_l[h:]])) for c, ja in jobs]
            ks.append(F.writer(F.kernel_source("xprobe", "read.cpp"), crs, ct, w_rt, named=named))
        cbs = [F.cb(0, ttnn.bfloat16, 2048, 96 * 1024 // 2048, crs)]
        desc = F.program(ks, cbs)
        return (lambda: F.run([t, t], desc)), nbytes, len(jobs)

    def timed(fn):
        fn()
        ttnn.synchronize_device(mesh)
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        for _ in range(a.reps):
            fn()
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        t0 = time.perf_counter()
        for _ in range(a.replays):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        ttnn.release_trace(mesh, tid)
        return (time.perf_counter() - t0) / (a.reps * a.replays) * 1e6

    res = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "load": os.getloadavg(), "bank_core": bank_core,
           "results": []}
    try:
        for slots in a.slots:
            for pat in a.patterns:
                row = {"pattern": pat, "slots": slots}
                try:
                    fn, nbytes, ncores = build(pat, slots)
                    us = timed(fn)
                    row.update(us=round(us, 2), cores=ncores, mb=round(nbytes / 1e6, 2),
                               gbs=round(nbytes / us / 1e3, 1) if nbytes else None)
                except Exception as e:  # noqa: BLE001 - a refused program is a result
                    row["error"] = str(e).splitlines()[0][:200]
                print("ROW", json.dumps(row), flush=True)
                res["results"].append(row)
    finally:
        R.close_mesh(mesh)
        res["load_end"] = os.getloadavg()
        if a.out:
            json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
