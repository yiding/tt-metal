# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Time of two linears of the same input (--pair: the GDP step's, the MoE layers' down and gate, or the DSA layer's qkv with its four slices and iwp) on one card, ttnn's (matmul and the move to DRAM, twice) and tt/fused/linears, each in a trace of --calls launches, the traces replayed
in turn.

    python models/demos/blackhole/nc95/tools/linears_rust_time.py --out x.json [--pair moe] [--rows 3 12] [--rounds 9]

us per pair: the median, least and most of the rounds. "alone": one weight only, both ways."""

import argparse
import dataclasses
import itertools
import json
import os
import statistics
import time

import torch

from models.demos.blackhole.nc95.tools.linears_rust_check import FP32, PAIRS, SPLITS, SPREAD
from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, nargs="*", default=[3, 12])
    ap.add_argument("--calls", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--pair", choices=["gdp", "moe", "dsa"], default="gdp")
    ap.add_argument("--alone", action="store_true")
    a = ap.parse_args()
    mesh = R.open_mesh(1, trace_region_size=192 << 20)
    import ttnn

    from models.demos.blackhole.nc95.tt import dsmm
    from models.demos.blackhole.nc95.tt.fused import linears

    res = {"load": os.getloadavg(), "args": vars(a), "us": {}}
    ck, g = R.compute_configs(mesh)["hifi4"], torch.Generator().manual_seed(1)
    pair = PAIRS[a.pair]
    plans, dtypes, outs_in = [dsmm.Plan(k, n, 8, v) for _, k, n, _, v in pair], [getattr(ttnn, p[3]) for p in pair], [ttnn.float32 if p[0] in FP32 else ttnn.bfloat16 for p in pair]
    splits, ours = [SPLITS.get(p[0]) for p in pair], [dataclasses.replace(p, spread=q[0] in SPREAD) for p, q in zip(plans, pair)]

    def today(x, i):
        """ttnn's matmul, the move to DRAM and, for a weight of several parts, their slices, as in tt/dsa.py"""
        y = dsmm.linear(None, weights[i], plans[i], dtype=outs_in[i], ck=ck, xs=x)
        if splits[i] is None:
            return [y]
        ends = list(itertools.accumulate(splits[i]))
        parts = [ttnn.slice(y, [0, 0, 0, end - n], [1, 1, int(tuple(x.shape)[-2]), end]) for n, end in zip(splits[i], ends)]
        ttnn.deallocate(y)
        return parts

    def rust(x, which):
        outs = linears.run(x, *([v[i] for i in which] for v in (mine, ours, outs_in, splits)))
        return [t for out in outs for t in (out if isinstance(out, list) else [out])]

    up = lambda x, dt, c: ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=c)  # noqa: E731
    try:
        weights, mine = [], []
        for p, own, dt in zip(plans, ours, dtypes):  # one after the other, as nothing else may lie between them: the times depend on where the weights lie
            w = up(torch.randn(1, 1, 3072, p.n, generator=g) * 0.02, dt, ttnn.DRAM_MEMORY_CONFIG)
            weights.append(ttnn.to_memory_config(w, p.weight_memory_config()))
            mine.append(dsmm.spread(w, own) if own.spread else weights[-1])
            ttnn.deallocate(w)
        for rows in a.rows:
            x = up(torch.nn.functional.pad(torch.randn(1, 1, rows, 3072, generator=g), (0, 0, 0, 32 - rows)).to(torch.bfloat16), ttnn.bfloat16, plans[0].activation_memory_config())
            x = ttnn.reshape(x, ttnn.Shape([1, 1, rows, 3072]), ttnn.Shape([1, 1, 32, 3072]))
            some = {"pair": (0, 1), **({pair[0][0]: (0,), pair[1][0]: (1,)} if a.alone else {})}
            traces = {}
            for name, which in some.items():
                for kind, run in (("ttnn", lambda: [y for i in which for y in today(x, i)]), ("rust", lambda: rust(x, which))):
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
