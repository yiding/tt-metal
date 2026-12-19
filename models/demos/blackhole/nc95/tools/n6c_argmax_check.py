# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N6c item 3 check: tt/fused/head_argmax against the composed head_top1 reduction (max, eq, where, min, concat) on
random fp32 logits with planted ties (equal maxima at several indices, -0/+0, all-negative rows), one device;
optional traced timings.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n6c_argmax_check.py
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 4, 8, 16])
    ap.add_argument("--vocab", type=int, default=8192, help="columns on this device (131072 on a TP2 card)")
    ap.add_argument("--offset", type=float, default=131072.0, help="global index of column 0")
    ap.add_argument("--time", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1, trace_region_size=(32 << 20) if a.time else 0)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import head_argmax

    g = torch.Generator().manual_seed(5)
    V = a.vocab
    kw = dict(dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ar = ttnn.from_torch(torch.arange(V, dtype=torch.float32).view(1, 1, 1, V) + a.offset, **kw)
    res = []

    def composed(lg):
        mx = ttnn.max(lg, dim=-1, keepdim=True)
        idx = ttnn.min(ttnn.where(ttnn.eq(lg, mx), ar, 1e9), dim=-1, keepdim=True)
        return ttnn.concat([mx, idx], dim=-1)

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

    try:
        for T in a.rows:
            x = torch.randn(T, V, generator=g) * 4
            for t in range(T):
                kind = t % 4
                if kind == 1:  # tie: the maximum at three indices
                    m = float(x[t].max()) + 1
                    for j in torch.randint(0, V, (3,), generator=g).tolist():
                        x[t, j] = m
                elif kind == 2:  # all negative, maximum -0 and +0 at two indices
                    x[t] = -x[t].abs() - 1
                    i0, i1 = sorted(torch.randint(0, V, (2,), generator=g).tolist())
                    x[t, i0], x[t, i1] = -0.0, 0.0
                elif kind == 3:  # maximum in the last column
                    x[t, V - 1] = float(x[t].max()) + 1
            lg = ttnn.from_torch(x.view(1, 1, T, V), **kw)
            f = ttnn.to_torch(head_argmax.run(lg, ar)).reshape(T, 2)
            c = ttnn.to_torch(composed(lg)).reshape(T, 2)
            ref_i = torch.tensor([int((x[t] == x[t].max()).nonzero()[0]) for t in range(T)], dtype=torch.float64) + a.offset
            r_ = {"rows": T, "vocab": V,
                  "idx_equal_composed": bool(torch.equal(f[:, 1], c[:, 1])),
                  "max_equal_composed": bool(torch.equal(f[:, 0], c[:, 0])),
                  "idx_equal_ref": bool(torch.equal(f[:, 1].double(), ref_i)),
                  "max_bits_equal_ref": bool(torch.equal(f[:, 0].view(torch.int32), x.max(-1).values.view(torch.int32))
                                             or torch.equal(f[:, 0], x.max(-1).values))}
            if not (r_["idx_equal_composed"] and r_["idx_equal_ref"]):
                r_["fused"], r_["composed"], r_["ref"] = f[:, 1].tolist(), c[:, 1].tolist(), ref_i.tolist()
            if a.time:
                r_["fused_us"] = timed(lambda: head_argmax.run(lg, ar))
                r_["composed_us"] = timed(lambda: composed(lg))
            print(json.dumps(r_), flush=True)
            res.append(r_)
    finally:
        R.close_mesh(mesh)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
