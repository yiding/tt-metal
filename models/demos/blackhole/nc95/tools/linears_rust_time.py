# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Time of the GDP step's two linears on one card, today's (ttnn.matmul and the move to DRAM, twice) and tt/fused/linears, each in a trace of --calls launches, the traces replayed
in turn.

    python models/demos/blackhole/nc95/tools/linears_rust_time.py --out x.json [--rows 3 12] [--rounds 9]

us per pair: the median, least and most of the rounds. "alone": one weight only, both ways."""

import argparse
import json
import os
import statistics
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, nargs="*", default=[3, 12])
    ap.add_argument("--calls", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--alone", action="store_true")
    a = ap.parse_args()
    mesh = R.open_mesh(1, trace_region_size=192 << 20)
    import ttnn

    from models.demos.blackhole.nc95.tt import dsmm
    from models.demos.blackhole.nc95.tt.fused import linears

    res = {"load": os.getloadavg(), "args": vars(a), "us": {}}
    ck, g = R.compute_configs(mesh)["hifi4"], torch.Generator().manual_seed(1)
    plans = [dsmm.Plan(3072, 9216, 8, "r3w6"), dsmm.Plan(3072, 64, 8, "r1w12")]
    up = lambda x, dt, c: ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=c)  # noqa: E731
    try:
        weights = [ttnn.to_memory_config(up(torch.randn(1, 1, 3072, p.n, generator=g) * 0.02, dt, ttnn.DRAM_MEMORY_CONFIG), p.weight_memory_config())
                   for p, dt in zip(plans, (ttnn.bfloat8_b, ttnn.bfloat16))]
        for rows in a.rows:
            x = up(torch.nn.functional.pad(torch.randn(1, 1, rows, 3072, generator=g), (0, 0, 0, 32 - rows)).to(torch.bfloat16), ttnn.bfloat16, plans[0].activation_memory_config())
            x = ttnn.reshape(x, ttnn.Shape([1, 1, rows, 3072]), ttnn.Shape([1, 1, 32, 3072]))
            some = {"pair": (0, 1), **({"qkvz": (0,), "db": (1,)} if a.alone else {})}
            traces = {}
            for name, which in some.items():
                w, p = [weights[i] for i in which], [plans[i] for i in which]
                for kind, run in (("ttnn", lambda: [dsmm.linear(None, u, q, dtype=ttnn.bfloat16, ck=ck, xs=x) for u, q in zip(w, p)]), ("rust", lambda: linears.run(x, w, p))):
                    for tid in (None, ttnn.begin_trace_capture):  # first without a trace, so that all programs are made
                        t = tid and tid(mesh, cq_id=0)
                        for _ in range(a.calls if tid else 1):
                            [ttnn.deallocate(y) for y in run()]
                    ttnn.end_trace_capture(mesh, t, cq_id=0)
                    traces[f"{name} {kind}"] = t
            us = {n: [] for n in traces}
            for i in range(a.rounds + 1):
                for n, t in traces.items():
                    t0 = time.perf_counter()
                    ttnn.execute_trace(mesh, t, cq_id=0, blocking=True)
                    if i:  # the first round warms up
                        us[n].append((time.perf_counter() - t0) * 1e6 / a.calls)
            for n, t in traces.items():
                ttnn.release_trace(mesh, t)
                res["us"][f"{n} rows {rows}"] = r = dict(median=round(statistics.median(us[n]), 2), least=round(min(us[n]), 2), most=round(max(us[n]), 2))
                print("CASE", n, "rows", rows, r, flush=True)
            ttnn.deallocate(x)
        res["load_end"] = os.getloadavg()
    finally:
        R.close_mesh(mesh)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
