# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N6a check: tt/fused/resid against the composed Ops.write / Ops.read on random inputs (one device; simulator or
card). Reports bitwise equality / max errors of S' and the reads, and optional timings.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n6a_resid_check.py
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 4])
    ap.add_argument("--cores", type=int, nargs="*", default=[24])
    ap.add_argument("--forms", nargs="*", default=["w2", "w1", "r2"], help="w2: write+2 reads, w1: write+1, r2: 2 reads, w0; suffix p: y = 2 gathered parts")
    ap.add_argument("--time", type=int, default=0, help="timed traced calls (card)")
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1, trace_region_size=(32 << 20) if a.time else 0)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import resid
    from models.demos.blackhole.nc95.tt.ops import Ops

    ops = Ops(mesh)
    D = 3072
    g = torch.Generator().manual_seed(0)
    res = []

    def dev(x, dtype=ttnn.float32):
        return ttnn.from_torch(x.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def host(x):
        return ttnn.to_torch(x).float()

    try:
        for rows in a.rows:
            S_h = torch.randn(1, 3, rows, D, generator=g) * torch.tensor([1.0, 3.0, 0.3]).view(1, 3, 1, 1)
            y_h = torch.randn(1, 1, rows, D, generator=g) * 2
            yp_h = torch.randn(2, 1, rows, D, generator=g) * 2  # gathered TP partials (forms ending in p)
            ret, wr = [0.9, 1.1, 0.7], [0.3, 0.5, 1.2]
            fs = [[0.2, 0.5, 0.9], [0.6, 0.1, 0.33]]
            nw = [1 + 0.1 * torch.randn(D, generator=g), 0.5 + 0.2 * torch.randn(D, generator=g)]
            S = dev(S_h)
            y1 = dev(y_h)
            yp = dev(yp_h)
            fac = lambda v: ops.factors(v)  # noqa: E731
            nw_d = [dev(w.reshape(1, 1, 1, D)) for w in nw]
            nw_rep = [resid.replicate_rows(w, mesh) for w in nw]
            for form in a.forms:
                write = form.startswith("w")
                nr = int(form[1])
                y = yp if form.endswith("p") else y1
                yc = ttnn.add(ttnn.slice(yp, [0, 0, 0, 0], [1, 1, rows, D]), ttnn.slice(yp, [1, 0, 0, 0], [2, 1, rows, D])) if form.endswith("p") else y1
                # composed
                Sc = ops.write(S, fac(ret), fac(wr), yc) if write else S
                rc = [ops.read(Sc, fac(fs[r]), nw_d[r]) for r in range(nr)]
                for cores in a.cores:
                    Sn, outs = resid.run(S, y=y if write else None, ret=ret, wr=wr,
                                         reads=[(fs[r], nw_rep[r]) for r in range(nr)], cores=cores)
                    r_ = {"rows": rows, "form": form, "cores": cores}
                    if write:
                        d = (host(Sn) - host(Sc)).abs()
                        r_["S_equal"] = bool(d.max() == 0)
                        r_["S_maxdiff"] = float(d.max())
                    for i in range(nr):
                        x, c = host(outs[i]), host(rc[i])
                        r_[f"r{i}_equal_frac"] = float((x == c).float().mean())
                        r_[f"r{i}_maxdiff"] = float((x - c).abs().max())
                    if a.time:
                        def call():
                            o = resid.run(S, y=y if write else None, ret=ret, wr=wr,
                                          reads=[(fs[r], nw_rep[r]) for r in range(nr)], cores=cores)
                            return o

                        def comp():
                            s2 = ops.write(S, fac_t["ret"], fac_t["wr"], ops.all_reduce(y) if form.endswith("p") else y) if write else S
                            return [ops.read(s2, fac_t[r], nw_d[r]) for r in range(nr)]
                        fac_t = {"ret": fac(ret), "wr": fac(wr), 0: fac(fs[0]), 1: fac(fs[1])}
                        for nm, fn in (("fused", call), ("composed", comp)):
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
                            r_[f"{nm}_us"] = round((time.perf_counter() - t0) / (5 * a.time) * 1e6, 1)
                            ttnn.release_trace(mesh, tid)
                    print(json.dumps(r_), flush=True)
                    res.append(r_)
    finally:
        R.close_mesh(mesh)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
