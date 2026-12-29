# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""tt/fused/linears against ttnn's matmul on one card or the simulator: the bits of each linear, and the rows of the outputs that aren't live, which have to be 0
with anything in x's.

    python models/demos/blackhole/nc95/tools/linears_rust_check.py --out x.json [--pair small] [--rows 1 3 12] [--trace]

--pair small: a weight with fewer rows and columns, for the simulator. --trace: also repeated runs, from a trace. x has ordinary numbers, or ("order") small whole numbers and a pair of
+-2^40, whose sum says which numbers were added before which. Each case also with the padding rows of x NaN, inf and 3e38.
An interleaved weight has NaN in the rows behind its own (dsmm.spread writes zeros there); it is also multiplied as for a prompt."""

import argparse
import dataclasses
import json
import os

import torch

from models.demos.blackhole.nc95.tt import runtime as R

TILE = 32
# (name, K, N, format, plan): as tt/dsmm.py. The step runs only the first pair with this kernel.
FP32 = ("gate",)  # outputs in fp32, the others in bf16
PAIRS = dict(gdp=[("qkvz", 3072, 9216, "bfloat8_b", "r3w6"), ("db", 3072, 64, "bfloat16", "r1w12")],
             small=[("qkvz", 1536, 768, "bfloat8_b", "r3w6"), ("db", 1536, 64, "bfloat16", "r1w12")],
             dsa=[("qkv", 3072, 2688, "bfloat8_b", "r3w12"), ("iwp", 3072, 32, "bfloat16", "r1w12")],
             moe=[("down", 3072, 768, "bfloat8_b", "r3w12"), ("gate", 3072, 512, "bfloat16", "r2w12")])
SPLITS = dict(qkv=(2048, 256, 256, 128))  # the outputs that a weight's columns go to: q, k, v and the index key of the DSA layer, which it cuts out of one output with ttnn's matmul
SPREAD = ("iwp",)  # interleaved for the Rust kernel, in width shards for ttnn's matmul


def host(t):
    """all rows of the last tiles, those behind the live ones too"""
    full = R.ttnn.Shape(list(t.padded_shape))
    return R.ttnn.to_torch(R.ttnn.reshape(t, full, full)).reshape(-1, int(t.padded_shape[-1])).contiguous()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3, 6, 9, 12, 32])
    ap.add_argument("--prompts", type=int, nargs="*", default=[64, 2048], help="more than 32 rows: a weight with rows behind its own, by the prompts' matmul")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--orders", type=int, default=8, help="how many of the cases of the order of the sums")
    ap.add_argument("--pair", choices=list(PAIRS), default="gdp")
    ap.add_argument("--readers", type=int, help="cores per bank for the first weight in the Rust kernel, in place of linears.READERS or its plan")
    ap.add_argument("--source", help="another kernel, for a deliberate error")
    a = ap.parse_args()
    mesh = R.open_mesh(1, trace_region_size=64 << 20)
    import ttnn

    R.ttnn = ttnn
    from models.demos.blackhole.nc95.tt import dsmm
    from models.demos.blackhole.nc95.tt.fused import linears

    res = {"load": os.getloadavg(), "cases": [], "ok": False}
    splits, wide_of = [SPLITS.get(p[0]) for p in PAIRS[a.pair]], [SPLITS.get(p[0], (p[2],)) for p in PAIRS[a.pair]]
    ck = R.compute_configs(mesh)["hifi4"]
    if a.source:
        linears.SOURCE = os.path.abspath(a.source)
    outs_in = [ttnn.float32 if p[0] in FP32 else ttnn.bfloat16 for p in PAIRS[a.pair]]
    k, names = PAIRS[a.pair][0][1], [f"{p[0]}[{i}]" if len(s) > 1 else p[0] for p, s in zip(PAIRS[a.pair], wide_of) for i in range(len(s))]
    plans, dtypes = [dsmm.Plan(k, n, 8, v) for _, _, n, _, v in PAIRS[a.pair]], [getattr(ttnn, p[3]) for p in PAIRS[a.pair]]

    ours = [dataclasses.replace(p, spread=q[0] in SPREAD) for p, q in zip(plans, PAIRS[a.pair])]

    def linears_run(x, weights):
        """tt/fused/linears, all outputs in one list"""
        outs = linears.run(x, weights, ours, outs_in, splits)
        return [t for out in outs for t in (out if isinstance(out, list) else [out])]

    if a.readers:
        linears.READERS = {**linears.READERS, (k // TILE, plans[0].n // TILE): a.readers}

    def up(x, dtype, config=ttnn.DRAM_MEMORY_CONFIG):
        return ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=config)

    def note(name, **kw):
        res["cases"].append(dict(case=name, **kw))
        print("CASE", name, kw, flush=True)

    try:
        for seed in [*(f"order {i}" for i in range(a.orders)), *range(a.seeds)]:
            order = isinstance(seed, str)
            g = torch.Generator().manual_seed(100 + int(seed[6:]) if order else seed)
            # Rows of very different sizes, so that the order of a sum shows in its bits
            wide = lambda *s: torch.randn(s, generator=g) * torch.exp2(torch.randint(-6, 7, (*s[:-1], 1), generator=g).float())  # noqa: E731
            ones = lambda n: torch.zeros(1, 1, k, n).index_fill_(2, torch.arange(0, k, TILE), 1.0)  # noqa: E731
            plain = [up(ones(p.n) if order else wide(1, 1, k, p.n) * 0.02, dt) for p, dt in zip(plans, dtypes)]
            weights = [ttnn.to_memory_config(w, p.weight_memory_config()) for w, p in zip(plain, plans)]
            mine, behind = [], None
            for w, p, s in zip(plain, ours, weights):
                if p.spread:  # with NaN in the rows behind the weight's own, which nobody may read
                    all_rows, own = ttnn.to_torch(dsmm.spread(w, p)), ttnn.to_torch(w)
                    assert torch.equal(all_rows[..., :k, :], own) and not all_rows[..., k:, :].any(), "dsmm.spread"
                    all_rows[..., k:, :], behind = float("nan"), len(mine)
                    s = up(all_rows, ttnn.bfloat16)
                    assert torch.isnan(ttnn.to_torch(s)[..., k:, :]).all()
                mine.append(s)
            for rows in a.prompts if behind is not None and not order else ():
                x = up(torch.randn(1, 1, rows, k, generator=g), ttnn.bfloat16)
                y, z = (host(dsmm.prefill_linear(x, w[behind], dtype=outs_in[behind], ck=ck)) for w in (mine, weights))
                note(f"{PAIRS[a.pair][behind][0]} prompt of {rows} rows, NaN behind the weight, seed {seed}", differ=int((y.view(torch.int16) != z.view(torch.int16)).sum()), of=z.numel(), unused_not_zero=0, finite=bool(torch.isfinite(y).all()))
                ttnn.deallocate(x)
            for rows in [32] if order else a.rows:
                live = torch.randn(1, 1, 32, k, generator=g) * torch.exp2(torch.randint(-8, 9, (1, 1, 1, k), generator=g).float())
                if order:
                    small = torch.randint(1, 3, (32, k // TILE), generator=g).float()
                    for t in range(32):  # in half of the rows the two large numbers are close to each other
                        i = int(torch.randint(0, k // TILE - 1, (1,), generator=g))
                        j = int(torch.randint(i + 1, min(k // TILE, i + 4) if t % 2 else k // TILE, (1,), generator=g))
                        small[t, i], small[t, j] = 2.0**40, -(2.0**40)
                    live = torch.zeros(1, 1, 32, k)
                    live[0, 0, :, ::TILE] = small
                want = None
                for padding in ("zero", "nan", "inf", "3e38") if rows < 32 and not order else ("zero",):
                    x = live.clone()
                    x[:, :, rows:] = float(padding) if padding != "zero" else 0.0
                    x = ttnn.reshape(up(x.to(torch.bfloat16), ttnn.bfloat16, plans[0].activation_memory_config()), ttnn.Shape([1, 1, rows, k]), ttnn.Shape([1, 1, 32, k]))
                    if want is None:
                        want = [host(dsmm.linear(None, w, p, dtype=d, ck=ck, xs=x))[:rows, : p.n].split(s, 1) for w, p, d, s in zip(weights, plans, outs_in, wide_of)]
                        want = [part.contiguous() for parts in want for part in parts]
                    # The outputs lie where NaN was, so that rows without a write show
                    stale = [up(torch.full((1, 1, 32, n), float("nan")).to(torch.bfloat16), d) for s, d in zip(wide_of, outs_in) for n in s]
                    at = [t.buffer_address() for t in stale]
                    [ttnn.deallocate(t) for t in stale]
                    outs = linears_run(x, mine)
                    res["on_stale"] = res.get("on_stale", True) and at == [t.buffer_address() for t in outs]
                    got = [host(y) for y in outs]
                    for name, y, z in zip(names, got, want):
                        bits = lambda v: v.contiguous().view(torch.int32 if v.dtype == torch.float32 else torch.int16)  # noqa: E731
                        z = z[:, : y.shape[-1]]
                        note(f"{name} rows {rows} seed {seed} padding {padding}", differ=int((bits(y[:rows]) != bits(z)).sum()), of=z.numel(), numbers=len(torch.unique(z)),
                             unused_not_zero=int((bits(y[rows:]) != 0).sum()), finite=bool(torch.isfinite(z).all()))
                    if a.trace and padding in ("zero", "nan"):
                        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                        many = [linears_run(x, mine) for _ in range(3)]
                        ttnn.end_trace_capture(mesh, tid, cq_id=0)
                        for _ in range(20):
                            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                        same = all(torch.equal(bits(host(y)), bits(z)) for ys in many for y, z in zip(ys, got))
                        ttnn.release_trace(mesh, tid)
                        note(f"trace rows {rows} seed {seed} padding {padding}", differ=int(not same), unused_not_zero=0)
                        [ttnn.deallocate(y) for ys in many for y in ys]
                    [ttnn.deallocate(y) for y in (*outs, x)]
            [ttnn.deallocate(w) for w in (*weights, *(m for m, p in zip(mine, ours) if p.spread), *plain)]
        res["programs"] = dict(linears.PROGRAMS.stats)
        res["ok"] = bool(res["cases"]) and res["on_stale"] and all(c["differ"] == 0 and c["unused_not_zero"] == 0 for c in res["cases"])
    finally:
        R.close_mesh(mesh)
        json.dump(res, open(a.out, "w"), indent=1)
    print("RESULT", "ok" if res["ok"] else "DIFFERENT", len(res["cases"]), "cases", res["programs"], "outputs on stale memory:", res["on_stale"])
    raise SystemExit(not res["ok"])


if __name__ == "__main__":
    main()
