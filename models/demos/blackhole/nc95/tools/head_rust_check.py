# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The LM head (tt/head.py: chunks of columns, tt/fused/linears) against ttnn.matmul on the interleaved head, on one card or the simulator: the bits of the logits, and their rows without data, which
have to be 0 with anything in x's.

    python models/demos/blackhole/nc95/tools/head_rust_check.py --out x.json [--vc 65536] [--rows 1 3 12] [--trace]

--vc: columns, at least one chunk; fewer than the model's for the simulator. --trace: also repeated runs, from a trace. The weights and x are ordinary numbers of very different sizes, or ("order") x has
small whole numbers and a pair of +-2^40, whose sum says which numbers were added before which. Each case also with NaN and 3e38 in the padding rows of x, and the logits lie where NaN was. Rows above 32
go the way of the tools, over an interleaved copy of the head."""

import argparse
import json
import os

import torch

from models.demos.blackhole.nc95.tt import runtime as R

TILE, K = 32, 3072


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--vc", type=int, default=131072)
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3, 6, 9, 12, 32, 40])
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--orders", type=int, default=4, help="how many of the cases of the order of the sums")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--weight", choices=("bf8", "bf4"), default="bf8", help="bf4: the draft passes' head in a test (tt/draft_head.py), against ttnn.matmul with HiFi3")
    ap.add_argument("--source", help="another kernel, for a deliberate error")
    a = ap.parse_args()
    mesh = R.open_mesh(1, trace_region_size=64 << 20)
    import ttnn

    from models.demos.blackhole.nc95.tt import dsmm, mmcfg
    from models.demos.blackhole.nc95.tt import head as H
    from models.demos.blackhole.nc95.tt.fused import linears

    if a.source:
        linears.SOURCE = os.path.abspath(a.source)
    D, ck = ttnn.DRAM_MEMORY_CONFIG, R.compute_configs(mesh)["hifi4" if a.weight == "bf8" else "hifi3"]
    weight = ttnn.bfloat8_b if a.weight == "bf8" else ttnn.bfloat4_b
    res = {"args": vars(a), "load": os.getloadavg(), "cases": [], "on_stale": True, "ok": False}
    bits = lambda v: v.contiguous().view(torch.int32)  # noqa: E731

    def up(x, dtype, config=D):
        return ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=config)

    def host(t):
        """all rows of the last tiles, those behind the live ones too"""
        full = ttnn.Shape(list(t.padded_shape))
        return ttnn.to_torch(ttnn.reshape(t, full, full)).reshape(-1, a.vc).contiguous()

    def note(name, **kw):
        res["cases"].append(dict(case=name, **kw))
        print("CASE", name, kw, flush=True)

    try:
        for seed in [*(f"order {i}" for i in range(a.orders)), *range(a.seeds)]:
            order = isinstance(seed, str)
            g = torch.Generator().manual_seed(100 + int(seed[6:]) if order else seed)
            wide = lambda *s: torch.randn(s, generator=g) * torch.exp2(torch.randint(-6, 7, (*s[:-1], 1), generator=g).float())  # noqa: E731
            w = torch.zeros(K, a.vc).index_fill_(0, torch.arange(0, K, TILE), 1.0) if order else wide(K, a.vc) * 0.02
            plain, head = up(w, weight), H.ChunkedHead(up(w, weight))
            for rows in [32] if order else a.rows:
                full = -(-rows // TILE) * TILE
                live = torch.randn(1, 1, full, K, generator=g) * torch.exp2(torch.randint(-8, 9, (1, 1, 1, K), generator=g).float())
                if order:
                    small = torch.randint(1, 3, (32, K // TILE), generator=g).float()
                    for t in range(32):  # in half of the rows the two large numbers are close to each other
                        i = int(torch.randint(0, K // TILE - 1, (1,), generator=g))
                        j = int(torch.randint(i + 1, min(K // TILE, i + 4) if t % 2 else K // TILE, (1,), generator=g))
                        small[t, i], small[t, j] = 2.0**40, -(2.0**40)
                    live = torch.zeros(1, 1, 32, K)
                    live[0, 0, :, ::TILE] = small
                want = None
                for padding in ("zero",) if order or rows >= 32 else ("zero", "nan", "3e38"):
                    x = live.clone()
                    x[:, :, rows:] = 0.0 if padding == "zero" else float(padding)
                    x = ttnn.reshape(up(x.to(torch.bfloat16), ttnn.bfloat16), ttnn.Shape([1, 1, rows, K]), ttnn.Shape([1, 1, full, K]))
                    if want is None:
                        y = ttnn.matmul(x, plain, dtype=ttnn.float32, memory_config=D, compute_kernel_config=ck, program_config=mmcfg.linear_config(x, plain) if rows > 32 else None)
                        want = host(y)[:rows]
                        ttnn.deallocate(y)
                    # NaN where the logits come to lie, so that rows without a write show
                    stale = up(torch.full((1, 1, full, a.vc), float("nan")), ttnn.float32)
                    at = stale.buffer_address()
                    ttnn.deallocate(stale)
                    xs = dsmm.shard_x(x, head.plan) if rows <= 32 and padding != "zero" else None  # as a producer that writes the shard
                    y = head(x, ttnn.float32, ck, xs)
                    if rows <= 32:
                        res["on_stale"] &= at == y.buffer_address()
                    got = host(y)
                    note(f"rows {rows} seed {seed} padding {padding}", differ=int((bits(got[:rows]) != bits(want)).sum()), of=want.numel(), numbers=len(torch.unique(want)), finite=bool(torch.isfinite(want).all()),
                         unused_not_zero=int((bits(got[rows:]) != 0).sum()) if rows <= 32 else 0)
                    if a.trace and rows <= 32 and padding in ("zero", "nan"):
                        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                        many = [head(x, ttnn.float32, ck, xs) for _ in range(3)]
                        ttnn.end_trace_capture(mesh, tid, cq_id=0)
                        for _ in range(20):
                            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                        same = all(torch.equal(bits(host(z)), bits(got)) for z in many)
                        ttnn.release_trace(mesh, tid)
                        note(f"trace rows {rows} seed {seed} padding {padding}", differ=int(not same), unused_not_zero=0)
                        [ttnn.deallocate(z) for z in many]
                    [ttnn.deallocate(t) for t in (x, y, xs) if t is not None]
            [ttnn.deallocate(t) for t in (plain, *head.chunks, head.unused)]
        res["programs"] = dict(linears.PROGRAMS.stats)
        res["ok"] = bool(res["cases"]) and res["on_stale"] and all(c["differ"] == 0 and c["unused_not_zero"] == 0 for c in res["cases"])
    finally:
        R.close_mesh(mesh)
        json.dump(res, open(a.out, "w"), indent=1)
    print("RESULT", "ok" if res["ok"] else "DIFFERENT", len(res["cases"]), "cases", res.get("programs"), "logits on stale memory:", res["on_stale"])
    raise SystemExit(not res["ok"])


if __name__ == "__main__":
    main()
