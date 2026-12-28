# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N5a timing: the GDP mixer (GDPLayer.mix: conv .. gated norm) fused vs composed, one card, per-card heads, random
inputs. Times traced replays (device time per call incl. dispatch of the trace) and eager calls.

    tt-hw -n n5a-time python models/demos/blackhole/nc95/tools/n5a_step_time.py --rows 1 4
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 4])
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--calls", type=int, default=32, help="calls per trace")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--arms", nargs="*", default=["fused", "composed", "clone"],
                    help="fused, fused_nov (rows > 1 without snapshot / history writes), composed, clone")
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1, trace_region_size=64 << 20)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import gdp_step
    from models.demos.blackhole.nc95.tt.gdp import GDPLayer
    from models.demos.blackhole.nc95.tt.ops import Ops

    H, dk, dv, nh = a.heads, 128, 64, 3
    C = H * (dk + nh * dk + nh * dv)
    g = torch.Generator().manual_seed(0)
    rnd = lambda *s, scale=1.0: torch.randn(*s, generator=g) * scale  # noqa: E731

    def dev(x, dtype):
        return ttnn.from_torch(x.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    taps_h = rnd(4, C, scale=0.4).bfloat16()
    dt = rnd(H, scale=0.5).bfloat16().float()
    negA = -torch.exp(rnd(H, scale=0.5))
    onw = (1 + rnd(H * dv, scale=0.1)).bfloat16().float()
    gc = torch.zeros(1, 1, 32, 64)
    gc[0, 0, :, :H] = dt
    gc[0, 0, :, 32: 32 + H] = negA
    taps = [dev(taps_h[j].reshape(1, 1, 1, C), ttnn.bfloat16) for j in range(4)]
    own = dev(gdp_step.own_taps(taps_h, H).reshape(1, 1, 32, -1), ttnn.bfloat16)
    gc_d = dev(gc, ttnn.float32)
    onw_d = dev(onw.reshape(1, 1, 1, H * dv), ttnn.float32)
    L = GDPLayer.__new__(GDPLayer)
    L.ops, L.H, L.dk, L.dv, L.nh = Ops(mesh), H, dk, dv, nh
    L.nq, L.nk, L.nv, L.C = H * dk, H * nh * dk, H * nh * dv, C
    L.taps = [dev(taps_h[j].float().reshape(1, 1, 1, C), ttnn.float32) for j in range(4)]
    L.negA = dev(negA.reshape(1, 1, 1, H), ttnn.float32)
    L.dt_bias = dev(dt.reshape(1, 1, 1, H), ttnn.float32)
    L.o_norm = onw_d
    L.fused, L._fused_consts = False, (taps, gc_d)
    res = {"heads": H, "runs": []}
    try:
        for rows in a.rows:
            verify = rows > 1
            P_d = dev(rnd(rows, C + H * dv).bfloat16().reshape(1, 1, rows, -1), ttnn.bfloat16)
            db_h = torch.zeros(rows, 64)
            db_h[:, : H + nh * H] = rnd(rows, H + nh * H)
            db_d = dev(db_h.bfloat16().reshape(1, 1, rows, 64), ttnn.bfloat16)
            S_h = rnd(H, dk, dv, scale=0.05)
            win_h = rnd(3, C).bfloat16()
            for arm in a.arms:
                if arm in ("fused", "fused_nov"):  # N16 item 3: fused_nov = the same rows without snapshots / history
                    S_d = dev(S_h.reshape(1, H, dk, dv), ttnn.float32)
                    win_d = dev(win_h.reshape(1, 1, 3, C), ttnn.bfloat16)
                    vf = verify and arm == "fused"
                    snap = dev(torch.zeros(rows, H, dk, dv), ttnn.float32) if vf else None
                    hist = dev(torch.zeros(1, 1, rows + 3, C), ttnn.bfloat16) if vf else None
                    out = gdp_step.run(P_d, db_d, win_d, own, gc_d, onw_d, S_d, heads=H, rows=rows, snap=snap, hist=hist)

                    def call():
                        p, d = ttnn.clone(P_d), ttnn.clone(db_d)  # the same input copies as the composed arm
                        gdp_step.run(p, d, win_d, own, gc_d, onw_d, S_d, heads=H, rows=rows, snap=snap, hist=hist,
                                     out=out)
                        ttnn.deallocate(p)
                        ttnn.deallocate(d)
                elif arm == "clone":
                    def call():
                        ttnn.deallocate(ttnn.clone(P_d))
                        ttnn.deallocate(ttnn.clone(db_d))
                else:
                    cst = {"S": dev(S_h.transpose(1, 2).reshape(1, H, dv, dk), ttnn.float32),
                           "conv": [dev(win_h[j].float().reshape(1, 1, 1, C), ttnn.float32) for j in range(3)]}
                    if verify:
                        L.alloc_verify(cst, rows)

                    def call():
                        # mix consumes (deallocates) its inputs
                        ttnn.deallocate(L.mix(ttnn.clone(P_d), ttnn.clone(db_d), cst, verify=verify, chunked=False))
                for _ in range(3):
                    call()
                ttnn.synchronize_device(mesh)
                t0 = time.perf_counter()
                for _ in range(a.calls):
                    call()
                ttnn.synchronize_device(mesh)
                eager = (time.perf_counter() - t0) / a.calls
                tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                for _ in range(a.calls):
                    call()
                ttnn.end_trace_capture(mesh, tid, cq_id=0)
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                t0 = time.perf_counter()
                for _ in range(a.reps):
                    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(mesh)
                traced = (time.perf_counter() - t0) / (a.reps * a.calls)
                ttnn.release_trace(mesh, tid)
                r = {"rows": rows, "arm": arm, "traced_us": round(traced * 1e6, 1), "eager_us": round(eager * 1e6, 1)}
                print(json.dumps(r), flush=True)
                res["runs"].append(r)
    finally:
        R.close_mesh(mesh)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
