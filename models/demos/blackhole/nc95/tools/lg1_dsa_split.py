# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""LG1 check (simulator or card): one DSA layer's prefill, cold (one pass over N rows from 0) vs a tile-aligned
continuation split at a (a pass over [0, a), then one over [a, N)): attention rows and caches bitwise? The nc95
replay (post3b) shows continuations bitwise exactly when the start is a multiple of 64. Forms: the power-of-two
rows >= the pass's real rows. On the simulator topk_large_indices is a host top-k.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_DISABLE_SFPLOADMACRO=1 \\
        python models/demos/blackhole/nc95/tools/lg1_dsa_split.py --out x.json

(the N34 docstring this file started from follows)
N34 check (simulator or card): one DSA layer's prefill cache write + attention for a continuation pass with front
rows (PrefillPos front f: rows < f are history already in the cache), bitwise against the same pass with those rows
real (front 0, rows < f = the history's own k / v / ik rows), NC95_DSA_KVP on and off:

  ref    cache rows [0, a) written; then one pass at a: rows 0..f+n-1 real (k / v / ik of the history rows a..a+f-1
         and of the n new tokens), attention of rows f..f+n-1
  front  cache rows [0, a) and [a, a+f) written (the latter by a pass at a with f real rows: the earlier turn); then
         the pass at a with rows < f garbage (random k / v / ik / q: the front rows' projections), front = f,
         real end f + n

The caches (small K / V, ik, kvp) over [0, a+f+n) and the attention rows f..f+n-1 must be bitwise equal. Attention is
prefill_select when a + F > topk, else the dense chunks at the fixed continuation width (dsa.dense_cont_keys) as
DSALayer.__call__ runs them. On the simulator topk_large_indices is a host top-k (n7_dsa_prefill_check.host_topk).

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_DISABLE_SFPLOADMACRO=1 \\
        python models/demos/blackhole/nc95/tools/n34_dsa_front_check.py --out x.json
"""

import argparse
import json

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smax", type=int, default=4096)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--splits", type=int, nargs="+", default=[32, 64, 96, 128])
    ap.add_argument("--kvp", type=int, nargs="+", default=[1, 0])
    ap.add_argument("--hq", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--select", type=int, default=2, help="dsa.PREFILL_SELECT (1: dense first segment, debug)")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt import dsa as D
    from models.demos.blackhole.nc95.tt.ops import Ops

    if mesh.nc95_mode == "sim":
        from models.demos.blackhole.nc95.tools.n7_dsa_prefill_check import host_topk

        ttnn.experimental.topk_large_indices = host_topk(ttnn, mesh)
    hd, S, hq = 256, a.smax, a.hq
    g = torch.Generator().manual_seed(34)
    DR = ttnn.DRAM_MEMORY_CONFIG
    up = lambda x, dt=ttnn.bfloat16: R.upload(mesh, x, dtype=dt)  # noqa: E731

    def bits(t, rows=None):
        x = ttnn.to_torch(ttnn.get_device_tensors(t)[0]).contiguous()
        x = x.view(torch.int16) if x.dtype == torch.bfloat16 else x.view(torch.int32)
        return x if rows is None else x[0, 0, :rows]

    W_k, W_v, W_i, W_q, W_qi = ((torch.randn(1, 1, 64, w, generator=g) * 0.3).bfloat16()
                               for w in (hd, hd, 128, hq * hd, 512))

    def proj(xh, W):  # packer-produced bf16 rows (as the model's projections)
        return ttnn.matmul(up(xh), up(W), dtype=ttnn.bfloat16, memory_config=DR)

    lay = D.DSALayer.__new__(D.DSALayer)
    lay.ops, lay.Hq, lay.hd, lay.ihd, lay.ih, lay.topk, lay.max_ctx = Ops(mesh), hq, hd, 128, 4, 2048, S
    res, ok = {"args": vars(a), "checks": []}, True

    def check(name, x, y, **kw):
        nonlocal ok
        same = bool(torch.equal(x, y))
        r = {"check": name, "bitwise": same, **kw}
        if not same:
            r["ndiff"] = int((x != y).sum())
        ok &= same
        res["checks"].append(r)
        print(json.dumps(r), flush=True)

    def rowmask(F, lo, hi):
        r = torch.arange(F)
        return up(((r >= lo) & (r < hi)).float().view(1, 1, F, 1))

    def write(st, x, pos):
        lay.write_cache(st, pos, proj(x, W_k), proj(x, W_v), proj(x, W_i))

    def attend(st, xq, pos, T):
        q, qi = proj(xq, W_q), proj(xq, W_qi)
        wts = up(torch.full((1, 1, T, 4), 0.05), ttnn.float32)
        if pos + T > lay.topk or a.select >= 2:  # SELECT=2 (default since N33): every prefill row selects
            return lay.prefill_select(q, qi, wts, st, pos)
        Sp = D.dense_cont_keys(st, lay.topk) if pos > 0 else D.prefill_keys(pos + T, S)
        outs = []
        for c0 in range(0, T, 128):
            c1 = min(T, c0 + 128)
            m = torch.where(torch.arange(Sp).view(1, -1) <= torch.arange(pos + c0, pos + c1).view(-1, 1), 0.0, float("-inf"))
            sl = lambda t: ttnn.slice(t, [0, 0, c0, 0], [1, 1, c1, int(tuple(t.shape)[-1])])  # noqa: E731
            outs.append(lay.attend(sl(q), sl(qi), sl(wts), st, Sp, up(m.view(1, 1, c1 - c0, Sp), ttnn.float32), False))
        return outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=2)

    try:
        D.PREFILL_SELECT = a.select
        for kvp in a.kvp:
            D.KVP = bool(kvp)
            N, gran = a.n, 8192
            xs = torch.randn(1, 1, N, 64, generator=g).bfloat16()

            def pad_to(x, F):
                return torch.cat([x, torch.zeros(1, 1, F - x.shape[2], 64).bfloat16()], 2)

            def form(rows):
                return max(32, 1 << (rows - 1).bit_length())

            st = lay.new_state()
            F0 = form(N)
            pos = D.PrefillPos(0, N, gran, rowmask(F0, 0, N))
            write(st, pad_to(xs, F0), pos)
            cold = bits(attend(st, pad_to(xs, F0), pos, F0))[0, 0, :N]
            cold_st = st
            for sp in a.splits:
                st = lay.new_state()
                F1 = form(sp)
                p1 = D.PrefillPos(0, sp, gran, rowmask(F1, 0, sp))
                write(st, pad_to(xs[:, :, :sp], F1), p1)
                o1 = bits(attend(st, pad_to(xs[:, :, :sp], F1), p1, F1))[0, 0, :sp]
                F2 = form(N - sp)
                p2 = D.PrefillPos(sp, N - sp, gran, rowmask(F2, 0, N - sp))
                write(st, pad_to(xs[:, :, sp:], F2), p2)
                o2 = bits(attend(st, pad_to(xs[:, :, sp:], F2), p2, F2))[0, 0, : N - sp]
                kw = {"kvp": kvp, "split": sp, "mod64": sp % 64, "F": [F0, F1, F2]}
                check("first pass rows", o1, cold[:sp], **kw)
                d = (o2 != cold[sp:]).any(-1).nonzero().flatten()
                check("continuation rows", o2, cold[sp:], first_diff_row=(sp + int(d[0])) if d.numel() else None,
                      rows_differ=int(d.numel()), **kw)
                small = min(N, int(tuple(st["k"].shape)[-2]))
                check("k", bits(st["k"], small), bits(cold_st["k"], small), **kw)
                check("ik", bits(st["ik"], N), bits(cold_st["ik"], N), **kw)
    finally:
        res["all_bitwise"] = ok
        print("all_bitwise", ok, flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)


if __name__ == "__main__":
    main()
