# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N31: column-chunked DRAM-sharded LM head. The per-card head [3072, N] bf8 -> fp32 logits as C column chunks, each a
DRAM-sharded matmul (tt/dsmm plan: activation / output cores, single-pass r<R>w<W> or pipeline p<C>k<KB>) with its
L1 width-sharded output copied to DRAM; vs the current interleaved ttnn.matmul. Per plan: bitwise / max difference of
the assembled logits vs the current program (rows 1..4), and (cards) traced times of the chunk matmuls alone and with
the copies (to_memory_config per chunk, q38fn's form) and of the served head (tt/head.ChunkedHead: chunk matmuls +
head_unshard per group of G chunks into one interleaved lg). One device (one card's head). On the simulator use
--no-time. Plans: chunks:cores:variant[:G] (tt/head spec).

    python models/demos/blackhole/nc95/tools/n31_head_bench.py --plans 16:16:r2w2 16:16:r2w2:4 --rows 1 3 6 --out x.json
"""

import argparse
import json
import os
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3])
    ap.add_argument("--plans", nargs="*", default=["16:16:r2w2"], help="chunks:cores:variant[:G]")
    ap.add_argument("--n", type=int, default=131072)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--replays", type=int, default=5)
    ap.add_argument("--no-time", action="store_true")
    ap.add_argument("--no-current-time", action="store_true")
    ap.add_argument("--no-copies", action="store_true", help="skip the to_memory_config-copy arm")
    a = ap.parse_args()
    mesh = R.open_mesh(1, trace_region_size=64 << 20)
    import ttnn

    from models.demos.blackhole.nc95.tt import dsmm
    from models.demos.blackhole.nc95.tt import head as H

    ck = R.compute_configs(mesh)["hifi4"]
    k, n = 3072, a.n
    res = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "load": os.getloadavg(), "args": vars(a),
           "results": []}

    def timed(fn):
        if a.no_time:
            return None
        for t in fn():
            ttnn.deallocate(t)
        ttnn.synchronize_device(mesh)
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        for _ in range(a.reps):
            for t in fn():
                ttnn.deallocate(t)
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        t0 = time.perf_counter()
        for _ in range(a.replays):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        ttnn.release_trace(mesh, tid)
        return round((time.perf_counter() - t0) / (a.reps * a.replays) * 1e6, 2)

    def host(t, T):
        return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float().reshape(T, -1)

    try:
        g = torch.Generator().manual_seed(1)
        wt = torch.randn(1, 1, k, n, generator=g) * 0.02
        w = ttnn.from_torch(wt, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG)
        chunk_w = {}
        for T in a.rows:
            x = ttnn.from_torch(torch.randn(1, 1, T, k, generator=g).to(torch.bfloat16), dtype=ttnn.bfloat16,
                                layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            cur_f = lambda: [ttnn.matmul(x, w, dtype=ttnn.float32, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=ck)]  # noqa: E731
            o = cur_f()[0]
            cur = host(o, T)[:, :n]
            ttnn.deallocate(o)
            row = {"rows": T, "plan": "current", "us": None if a.no_current_time else timed(cur_f)}
            print("ROW", json.dumps(row), flush=True)
            res["results"].append(row)
            for spec in a.plans:
                row = {"rows": T, "plan": spec}
                try:
                    if spec not in chunk_w:
                        for hd in chunk_w.values():
                            for t in hd.chunks:
                                ttnn.deallocate(t)
                        chunk_w.clear()
                        wc = ttnn.clone(w, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                        chunk_w[spec] = H.ChunkedHead(wc, spec)
                    hd = chunk_w[spec]
                    plan, ws = hd.plan, hd.chunks
                    row["chunk_n"], row["chunks"], row["group"] = plan.n, hd.C, hd.G

                    def mm_only():
                        xs = dsmm.shard_x(x, plan)
                        ys = [ttnn.matmul(xs, wi, program_config=plan.program_config(),
                                          memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG, dtype=ttnn.float32,
                                          compute_kernel_config=ck) for wi in ws]
                        ttnn.deallocate(xs)
                        return ys

                    def with_copies():
                        xs = dsmm.shard_x(x, plan)
                        outs = []
                        for wi in ws:
                            y = ttnn.matmul(xs, wi, program_config=plan.program_config(),
                                            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG, dtype=ttnn.float32,
                                            compute_kernel_config=ck)
                            outs.append(ttnn.to_memory_config(y, ttnn.DRAM_MEMORY_CONFIG))
                            ttnn.deallocate(y)
                        ttnn.deallocate(xs)
                        return outs

                    def head():
                        return [hd(x, ttnn.float32, ck)]

                    o = head()[0]
                    out = host(o, T)[:, :n]
                    ttnn.deallocate(o)
                    row["bitwise_vs_current"] = bool(torch.equal(out, cur))
                    row["max_abs_vs_current"] = float((out - cur).abs().max())
                    row["argmax_same"] = bool(torch.equal(out.argmax(-1), cur.argmax(-1)))
                    row["us_mm"] = timed(mm_only)
                    if not a.no_copies:
                        row["us_copies"] = timed(with_copies)
                    row["us_head"] = timed(head)
                except Exception as e:  # noqa: BLE001 - a refused program is a result
                    row["error"] = str(e).splitlines()[0][:300]
                print("ROW", json.dumps(row), flush=True)
                res["results"].append(row)
            ttnn.deallocate(x)
    finally:
        R.close_mesh(mesh)
        res["load_end"] = os.getloadavg()
        open(a.out, "w").write(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
