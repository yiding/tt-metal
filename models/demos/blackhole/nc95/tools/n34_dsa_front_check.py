# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N34 check (simulator or card): one DSA layer's prefill cache write + attention for a continuation pass with front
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
    ap.add_argument("--cases", nargs="+", default=["0:5:20:64", "96:17:100:128", "2016:31:30:64", "2048:3:40:64"],
                    help="a:f:n:F (pass start, front rows, new tokens, form rows)")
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
            for case in a.cases:
                p0, f, n, F = (int(x) for x in case.split(":"))
                assert p0 % 32 == 0 and 0 < f < 32 and f + n <= F and p0 + F <= S
                gran = 8192
                hist = torch.randn(1, 1, p0 + f, 64, generator=g).bfloat16()  # the history rows' inputs
                new = torch.randn(1, 1, n, 64, generator=g).bfloat16()
                junk = torch.randn(1, 1, f, 64, generator=g).bfloat16() * 3
                padr = torch.zeros(1, 1, F - f - n, 64).bfloat16()
                sts = []
                for arm in ("ref", "front"):
                    st = lay.new_state()
                    for c0 in range(0, p0, 512):  # the history before the pass's tile row (whole passes)
                        T = min(512, p0 - c0)
                        write(st, hist[:, :, c0 : c0 + T], D.PrefillPos(c0, T, gran))
                    if arm == "ref":
                        x = torch.cat([hist[:, :, p0:], new, padr], 2)
                        pos = D.PrefillPos(p0, f + n, gran, rowmask(F, 0, f + n))
                    else:  # the earlier turn wrote rows a..a+f-1 (a pass of f real rows), then the continuation
                        x0 = torch.cat([hist[:, :, p0:], torch.zeros(1, 1, F - f, 64).bfloat16()], 2)
                        write(st, x0, D.PrefillPos(p0, f, gran, rowmask(F, 0, f)))
                        x = torch.cat([junk, new, padr], 2)
                        pos = D.PrefillPos(p0, f + n, gran, rowmask(F, f, f + n), f)
                    write(st, x, pos)
                    o = attend(st, x, pos, F)
                    sts.append((st, bits(o)[0, 0, f : f + n]))
                (sr, orf), (sf, ofr) = sts
                end = p0 + f + n
                kw = {"kvp": kvp, "case": case}
                small = int(tuple(sr["k"].shape)[-2])
                check("k", bits(sf["k"], min(end, small)), bits(sr["k"], min(end, small)), **kw)
                check("v", bits(sf["v"], min(end, small)), bits(sr["v"], min(end, small)), **kw)
                check("ik", bits(sf["ik"], end), bits(sr["ik"], end), **kw)
                if "kvp" in sr:
                    check("kvp", bits(sf["kvp"], end), bits(sr["kvp"], end), **kw)
                check("attention rows", ofr, orf, **kw)
    finally:
        res["all_bitwise"] = ok
        print("all_bitwise", ok, flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)


if __name__ == "__main__":
    main()
