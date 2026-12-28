# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N11 items 4 + 6 check: tt/fused/kv_write (decode / verify DSA cache rows) and tt/fused/gdp_commit (speculative
commit of every GDP state) against the composed paths (per-row slice + to_memory_config + paged_update_cache;
GDPLayer.commit's slice + copy), bitwise, on random data, one device; optional traced timings.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n11_write_check.py
"""

import argparse
import json
import sys
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3, 4, 8])
    ap.add_argument("--pos", type=int, nargs="*", default=[0, 29, 100])
    ap.add_argument("--keys", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2, help="GDP states for the commit check (32 on the model)")
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--chan", type=int, default=8448)
    ap.add_argument("--time", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1, trace_region_size=(64 << 20) if a.time else 0)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import gdp_commit, kv_write
    from models.demos.blackhole.nc95.tt.gdp import GDPLayer

    def row_shard(w):
        """a row of tiles on one core: what paged_update_cache takes"""
        return ttnn.create_sharded_memory_config((32, w), ttnn.CoreGrid(y=1, x=1), ttnn.ShardStrategy.HEIGHT,
                                                 ttnn.ShardOrientation.ROW_MAJOR, use_height_and_width_as_shard_shape=True)

    g = torch.Generator().manual_seed(11)
    DR = ttnn.DRAM_MEMORY_CONFIG

    def dev(t, dt=ttnn.bfloat16):
        return ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DR)

    def host(t):
        return ttnn.to_torch(t).float()

    def timed(fn):
        fn()
        ttnn.synchronize_device(mesh)
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        for _ in range(a.time):
            fn()
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        t0 = time.perf_counter()
        for _ in range(5):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        ttnn.release_trace(mesh, tid)
        return round((time.perf_counter() - t0) / (5 * a.time) * 1e6, 1)

    res, ok = [], True
    try:
        widths = (256, 256, 128)
        for T in a.rows:
            for p in a.pos:
                xs = [torch.randn(1, 1, T, w, generator=g) for w in widths]
                c0 = [torch.randn(1, 1, a.keys, w, generator=g) for w in widths]
                ca, cb = [dev(c) for c in c0], [dev(c) for c in c0]
                xd = [dev(x) for x in xs]
                pi = [ttnn.from_torch(torch.tensor([p + r], dtype=torch.int32), dtype=ttnn.int32, device=mesh) for r in range(T)]

                def composed():
                    for x, c in zip(xd, ca):
                        w = int(tuple(x.shape)[-1])
                        for r in range(T):
                            xr = x if T == 1 else ttnn.slice(x, [0, 0, r, 0], [1, 1, r + 1, w])
                            s = ttnn.to_memory_config(xr, row_shard(w))
                            ttnn.experimental.paged_update_cache(c, s, update_idxs_tensor=pi[r])
                            ttnn.deallocate(s)

                def fused():
                    kv_write.run(list(zip(xd, cb)), pi[0])

                composed()
                fused()
                eq = all(torch.equal(host(u), host(v)) for u, v in zip(ca, cb))
                # the rows really landed (host reference)
                ref = all(torch.equal(host(v)[0, 0, p:p + T], host(dev(x))[0, 0]) for v, x in zip(cb, xs))
                untouched = all(torch.equal(torch.cat([host(v)[0, 0, :p], host(v)[0, 0, p + T:]]),
                                            torch.cat([host(dev(c))[0, 0, :p], host(dev(c))[0, 0, p + T:]])) for v, c in zip(cb, c0))
                row = {"check": "kv_write", "rows": T, "pos": p, "bitwise_vs_composed": eq, "rows_ok": ref, "others_untouched": untouched}
                if a.time:
                    row["composed_us"], row["fused_us"] = timed(composed), timed(fused)
                ok &= eq and ref and untouched
                res.append(row)
                print(json.dumps(row), flush=True)
        H, dk, dv, C = a.heads, 128, 64, a.chan
        for Rr in (3, 4):
            for acc in range(Rr - 1):
                sts = []
                for _ in range(2):
                    sts.append([])
                gen = [(torch.randn(1, H, dk, dv, generator=g), torch.randn(Rr, H, dk, dv, generator=g),
                        torch.randn(1, 1, 3, C, generator=g), torch.randn(1, 1, Rr + 3, C, generator=g)) for _ in range(a.layers)]
                for k in range(2):
                    for S, snap, win, hist in gen:
                        sts[k].append({"fused": True, "S": dev(S, ttnn.float32), "snap": dev(snap, ttnn.float32),
                                       "win": dev(win), "hist": dev(hist)})

                def composed():
                    for s in sts[0]:
                        GDPLayer.commit(s, acc)

                def fused():
                    gdp_commit.run(sts[1], acc)

                composed()
                fused()
                eq = all(torch.equal(host(u["S"]), host(v["S"])) and torch.equal(host(u["win"]), host(v["win"]))
                         for u, v in zip(*sts))
                ref = all(torch.equal(host(v["S"]), host(dev(snap, ttnn.float32))[acc:acc + 1]) and
                          torch.equal(host(v["win"]), host(dev(hist))[:, :, acc + 1:acc + 4]) for v, (S, snap, win, hist) in zip(sts[1], gen))
                row = {"check": "gdp_commit", "R": Rr, "a": acc, "layers": a.layers, "bitwise_vs_composed": eq, "ref_ok": ref}
                if a.time:
                    row["composed_us"], row["fused_us"] = timed(composed), timed(fused)
                ok &= eq and ref
                res.append(row)
                print(json.dumps(row), flush=True)
    finally:
        R.close_mesh(mesh)
    print("ALL PASS" if ok else "FAIL", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
