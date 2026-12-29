# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N49 (B1 stage 1) card micro: one full-width all-reduce in the real program order, separate vs fused.

    DS matmul (dsa wo / moe sw2 plan: bf8 [2048, 3072], fp32 L1 width-sharded out) -> ar_rows.unshard
    -> ttnn.all_gather(dim 0)                    (sep: the N39 rows form of one card, as before N49)
    |  ar_rows.unshard(gather=True)              (fused: the gather inside the unshard, tt/fused/line_gather)
    -> resid.run(S, y=the gathered parts, reads=[norm])  (the residual write + next norm, as in decode)

per R in --rows, with no skew and with --skew-us of spin on one chip before each call (alternating chips, as the
expert imbalance makes one card late). --n calls run back to back in one captured trace (different inputs per call,
cycling --inputs); time = wall of execute_trace / n (profiler off), median of --reps, the arms interleaved. Per call
the late chip sets the end, so sep - fused is the late chip's saving from its producer's last write to the end of
resid, with the producer's own slowdown (the staging write + semaphore inc) inside it.

Bitwise: every one of the n calls' gathered parts, S' and resid read must equal the sep arm's, both cards
must hold the same gathered parts, and the two parts must differ. For this each arm is replayed once more after the
timed replays, and read before another arm runs: what an arm frees while it is recorded (sep's local rows) can lie
where a later arm keeps a result, so a replay of one arm can change what another has kept. Before that replay
the kept tensors are NaN. The replay before wrote the same rows to the same places, so a row that comes late or never
would otherwise look right. The gathered parts are read long after the calls, so a row that is only a little late can
show in S' alone. A third arm, `again`, isn't timed: all its calls' rows go to the same pages, one call's after the other's.
There a late row is the row of the call before, and S' and the read of that call are wrong.

L1: each round of --rows must leave as much allocated as it found. resid keeps one page in L1 from its first call on
(resid/rust.py, sums_page), so one resid.norm of the same width runs before the first round, and has to add exactly
that page. --leak keeps one page more per round: the run must then end in MISMATCH.

    python models/demos/blackhole/nc95/tools/n49_ar_micro.py --rows 1 3 6 --out micro.json
"""

import argparse
import json
import sys
import time

import torch

from models.demos.blackhole.nc95.tools.common import banked_experts, load_avg
from models.demos.blackhole.nc95.tt import runtime as R

CLOCK_MHZ = 1350  # Blackhole AICLK (spin cycles per us)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3, 6])
    ap.add_argument("--form", choices=["unshard", "xidx"], default="unshard",
                    help="xidx (stage 2): experts_idx (k 10 of --experts local experts, bf4) -> [all_gather] -> the latent "
                         "norm (resid.norm on the gathered parts), the MoE latent AR")
    ap.add_argument("--experts", type=int, default=80)
    ap.add_argument("--K", type=int, default=2048)
    ap.add_argument("--N", type=int, default=3072)
    ap.add_argument("--skew-us", type=float, default=20.0)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--inputs", type=int, default=4)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--seed", type=int, default=49)
    ap.add_argument("--leak", action="store_true", help="keep one page in L1 per round: the check has to fail")
    ap.add_argument("--out")
    a = ap.parse_args()
    res = {"args": vars(a), "load_start": load_avg(), "us": {}, "bitwise": {}}
    mesh = R.open_mesh(2, trace_region_size=R.TRACE_MB << 20)
    import ttnn

    from models.demos.blackhole.nc95.tt import dsmm
    from models.demos.blackhole.nc95.tt.fused import ar_rows
    from models.demos.blackhole.nc95.tt.fused import experts_idx
    from models.demos.blackhole.nc95.tt.fused import line_gather as LG
    from models.demos.blackhole.nc95.tt.fused import resid
    from models.demos.blackhole.nc95.tt.fused.resid.rust import PAGE

    DR = ttnn.DRAM_MEMORY_CONFIG
    FP32 = ttnn.float32
    g = torch.Generator().manual_seed(a.seed)
    ck = R.compute_configs(mesh)["hifi4"]
    plan = dsmm.PLANS[(a.K, a.N, "bf8")]
    shard = ttnn.ShardTensorToMesh(mesh, dim=0)
    rep = ttnn.ReplicateTensorToMesh(mesh)
    cc = R.collectives()
    skew = int(a.skew_us * CLOCK_MHZ)
    ok_all = True
    try:
        LG.prepare(mesh)
        w = ttnn.from_torch(torch.randn(2, 1, a.K, a.N, generator=g) * 0.02, dtype=ttnn.bfloat8_b,
                            layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=shard, memory_config=plan.weight_memory_config())
        nw = ttnn.from_torch(1 + 0.1 * torch.randn(1, 1, 32, a.N, generator=g), dtype=FP32, layout=ttnn.TILE_LAYOUT,
                             device=mesh, mesh_mapper=rep, memory_config=DR)
        L, Hx, E, kx = 768, 2048, a.experts, 10
        if a.form == "xidx":
            w1 = ttnn.from_torch(torch.randn(2, E, L, Hx, generator=g) * 0.05, dtype=ttnn.bfloat4_b,
                                 layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=shard, memory_config=DR)
            w2 = ttnn.from_torch(torch.randn(2, E, Hx, L, generator=g) * 0.02, dtype=ttnn.bfloat4_b,
                                 layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=shard, memory_config=DR)
            w1, w2 = banked_experts(w1, w2)
            nwl = resid.replicate_rows(1 + 0.1 * torch.randn(L, generator=g), mesh)

        def xidx_in(T):
            S_ = kx * T
            lat = ttnn.from_torch(torch.randn(2, 1, T, L, generator=g), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                  device=mesh, mesh_mapper=shard, memory_config=DR)
            ids_h = torch.randint(0, E, (2, 1, 1, S_), generator=g)
            ws_h = torch.rand(2, 1, S_, 1, generator=g) + 0.05
            off = torch.rand(2, 1, 1, S_, generator=g) < 0.5  # about half the slots' experts are on the other card
            ids_h[off] = 0
            ws_h[off.view(2, 1, S_, 1)] = 0
            ids = ttnn.from_torch(ids_h.to(torch.int32), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                  mesh_mapper=shard, memory_config=DR)
            ws = ttnn.from_torch(ws_h, dtype=FP32, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=shard,
                                 memory_config=DR)
            return lat, ids, ws

        def l1():
            return int(ttnn.get_memory_view(mesh, ttnn.BufferType.L1).total_bytes_allocated_per_bank)

        def l1_page():
            """one page of the size of resid's, on one core"""
            c = ttnn.CoreCoord(0, 0)
            spec = ttnn.ShardSpec(ttnn.CoreRangeSet([ttnn.CoreRange(c, c)]), [1, PAGE], ttnn.ShardOrientation.ROW_MAJOR)
            mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
            return ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, PAGE]), FP32, ttnn.ROW_MAJOR_LAYOUT, mesh, mc)

        before = l1()
        x = ttnn.from_torch(torch.ones(1, 1, 1, L if a.form == "xidx" else a.N), dtype=FP32, layout=ttnn.TILE_LAYOUT,
                            device=mesh, mesh_mapper=rep, memory_config=DR)
        for t in (resid.norm(x, nwl if a.form == "xidx" else nw), x):
            ttnn.deallocate(t)
        res["l1_resid_page"] = l1() - before
        print("L1 per bank that resid's first call keeps:", res["l1_resid_page"], flush=True)
        ok_all &= res["l1_resid_page"] == 4 * PAGE
        leaked = []
        for T in a.rows:
            l1_base = l1()
            xh = [torch.randn(2, 1, T, a.K, generator=g) for _ in range(a.inputs)]  # card c's T live rows
            if a.form == "xidx":
                xs = [xidx_in(T) for _ in range(a.inputs)]
            else:
                xs = [ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=shard,
                                      memory_config=plan.activation_memory_config()) for x in xh]
            S = ttnn.from_torch(torch.randn(1, 3, T, a.N, generator=g), dtype=FP32, layout=ttnn.TILE_LAYOUT,
                                device=mesh, mesh_mapper=rep, memory_config=DR)

            def call(i, fused, sk):
                if sk:
                    LG.spin(mesh, i % 2, skew, S)
                if a.form == "xidx":
                    lat, ids, ws = xs[i % a.inputs]
                    y = experts_idx.run(lat, ids, ws, w1, w2, kx, 16.0, rows_out=True, gather=fused)
                    gath = y if fused else cc.all_gather(y, dim=0, memory_config=DR)
                    if not fused:
                        ttnn.deallocate(y)
                    return gath, resid.norm(gath, nwl), []
                p = ttnn.matmul(xs[i % a.inputs], w, program_config=plan.program_config(), memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                                dtype=FP32, compute_kernel_config=ck)  # as dsmm.linear(rows=True), whose unshard always has the gather
                y = ar_rows.unshard(p, gather=fused)
                ttnn.deallocate(p)
                gath = y if fused else cc.all_gather(y, dim=0, memory_config=DR)
                if not fused:
                    ttnn.deallocate(y)
                Sn, outs = resid.run(S, y=gath, ret=(1.0, 0.5, 0.25), wr=(1.0, 1.0, 0.5),
                                     reads=[((1.0, 1.0, 1.0), nw)])  # a new S' (no in-place write)
                return gath, Sn, outs

            arms = {}
            for sk in (False, True):
                for arm in ("sep", "fused", "again"):
                    key, fused = f"R{T}_{'skew' if sk else 'flat'}_{arm}", arm != "sep"
                    for i in range(2):  # warm the program cache (both skew chips) before the capture
                        for t in call(i, fused, sk):
                            for u in (t if isinstance(t, list) else [t]):
                                ttnn.deallocate(u)
                    ttnn.synchronize_device(mesh)
                    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                    kept, places = [], set()
                    for i in range(a.n):
                        gath, Sn, outs = call(i, fused, sk)
                        if arm == "again":  # the next call's rows go to the same pages
                            places.add(gath.buffer_address())
                            ttnn.deallocate(gath)
                            gath = None
                        kept.append((gath, Sn, outs))
                    ttnn.end_trace_capture(mesh, tid, cq_id=0)
                    arms[key] = {"tid": tid, "kept": kept, "ts": []}
                    if arm == "again" and len(places) != 1:
                        print(f"{key}: the calls' rows go to {len(places)} places, not to one", flush=True)
                        ok_all = False
            keys = [k for k in arms if not k.endswith("again")]
            for rep_i in range(a.reps):  # interleaved: drift / load hit every arm alike
                for key in (keys if rep_i % 2 == 0 else keys[::-1]):
                    t0 = time.perf_counter()
                    ttnn.execute_trace(mesh, arms[key]["tid"], cq_id=0, blocking=True)
                    arms[key]["ts"].append((time.perf_counter() - t0) / a.n * 1e6)

            def host(t):
                return [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(t)]

            def results(key):
                """what an arm's calls keep: poison first, then one replay, read before another arm runs"""
                for kept in arms[key]["kept"]:
                    for t in (*kept[:2], *kept[2]):
                        if t is not None:
                            nan = ttnn.from_torch(torch.full(tuple(t.shape), float("nan")), dtype=t.dtype, layout=t.layout, mesh_mapper=rep)
                            ttnn.copy_host_to_device_tensor(nan, t)
                for _ in range(2 if key.endswith("again") else 1):  # twice: the first call then finds the last one's rows
                    ttnn.execute_trace(mesh, arms[key]["tid"], cq_id=0, blocking=True)
                return [(None if gath is None else (tuple(gath.shape), host(gath)), host(Sn), [host(o) for o in outs])
                        for gath, Sn, outs in arms[key]["kept"]]

            for sk in ("flat", "skew"):
                want = results(f"R{T}_{sk}_sep")
                wrong = [i for i, ((_, rs, ro), (_, ns, no)) in enumerate(zip(want, results(f"R{T}_{sk}_again")))
                         if not all(torch.equal(p, q) for x, y in zip([rs, *ro], [ns, *no]) for p, q in zip(x, y))]
                res.setdefault("again", {})[f"R{T}_{sk}"] = {"calls": a.n, "wrong": wrong}
                print(f"R{T} {sk}, all calls' rows in the same pages: S' or a read is wrong in calls {wrong}", flush=True)
                ok_all &= not wrong
                bad = 0
                for ((_, rg), rs, ro), ((shape, ng), ns, no) in zip(want, results(f"R{T}_{sk}_fused")):
                    shape_ok = shape == ((2, 1, T, L) if a.form == "xidx" else ar_rows.pages(2, T, a.N))
                    same = shape_ok and all(torch.equal(p, q) for p, q in zip(rg, ng))
                    same &= len(ro) == len(no) and all(torch.equal(p, q) for o1, o2 in zip(ro, no) for p, q in zip(o1, o2))
                    same &= all(torch.equal(p, q) for p, q in zip(rs, ns))
                    same &= torch.equal(rg[0], rg[1]) and bool(torch.isfinite(rg[0]).all())  # both cards: all parts
                    same &= not torch.equal(rg[0][0], rg[0][1])  # the two cards' parts differ (a slot mix-up shows)
                    bad += not same
                res["bitwise"][f"R{T}_{sk}"] = {"calls": a.n, "mismatched": bad}
                ok_all &= bad == 0
            for key, v in arms.items():
                if ts := sorted(v["ts"]):
                    res["us"][key] = {"median": ts[len(ts) // 2], "min": ts[0], "max": ts[-1], "all": v["ts"]}
                ttnn.release_trace(mesh, v["tid"])
                for gath, Sn, outs in v["kept"]:
                    for t in (gath, Sn, *outs):
                        if t is not None:
                            ttnn.deallocate(t)
            for sk in ("flat", "skew"):
                s, f = res["us"][f"R{T}_{sk}_sep"], res["us"][f"R{T}_{sk}_fused"]
                res["us"][f"R{T}_{sk}_saving"] = {"median": s["median"] - f["median"],
                                                  "low": s["min"] - f["max"],  # best sep vs worst fused
                                                  "high": s["max"] - f["min"]}
                print(f"R{T} {sk}: sep {s['median']:.2f} fused {f['median']:.2f} us/call; saving median "
                      f"{s['median'] - f['median']:.2f} low {s['min'] - f['max']:.2f} high {s['max'] - f['min']:.2f}; bitwise "
                      f"{res['bitwise'][f'R{T}_{sk}']}", flush=True)
            for x in xs:
                for u in (x if isinstance(x, tuple) else (x,)):
                    ttnn.deallocate(u)
            ttnn.deallocate(S)
            if a.leak:
                leaked.append(l1_page())
            res.setdefault("l1_per_bank", []).append({"R": T, "base": l1_base, "end": l1()})
            print(f"R{T} L1 per bank {l1_base} -> {l1()} after the arms", flush=True)
            ok_all &= l1() == l1_base
    finally:
        R.close_mesh(mesh)
    res["ok"] = bool(ok_all)
    res["load_end"] = load_avg()
    print("RESULT", "ALL OK" if ok_all else "MISMATCH", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
