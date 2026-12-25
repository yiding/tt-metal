# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N30 stage 1 check (simulator or card): one DSA layer with the packed persistent cache (NC95_DSA_KVP=1) vs the old
tile K / V caches (0), same inputs, bitwise:

  1. prefill chunks (host positions) through write_cache: the caches' contents (kvp halves vs the old K / V rows;
     the small tile K / V vs the old rows < 2048; ik), then prefill attention of the last chunk (prefill_select,
     sparse_sdpa over kvp vs over kv_pack's copy) and of a chunk below 2048 keys (dense);
  2. decode / verify rows (DevPos, R rows, kv_write) at a position past 2048 (select path: gather_packed vs gather)
     and straddling 2048 (the small caches take the rows below 2048 only), lanes (two states, kv_write.run_lanes);
  3. kv_rows / kv_write on special values (denormals, -0, NaN): the packed rows vs the inputs.

K / V / IK inputs are device matmul outputs (packer-produced bf16, as the model's projections) unless noted.
On the simulator topk_large_indices is replaced by a host top-k (tools/n7_dsa_prefill_check.host_topk).

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_DISABLE_SFPLOADMACRO=1 \\
        python models/demos/blackhole/nc95/tools/n30_kvp_e2e.py --out x.json
"""

import argparse
import json

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smax", type=int, default=4096)
    ap.add_argument("--chunks", nargs="+", default=["0:1024", "1024:1024", "2048:552"], help="prefill pos:T")
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--hq", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt import dsa as D
    from models.demos.blackhole.nc95.tt.fused import kv_write
    from models.demos.blackhole.nc95.tt.ops import Ops

    if mesh.nc95_mode == "sim":
        from models.demos.blackhole.nc95.tools.n7_dsa_prefill_check import host_topk

        ttnn.experimental.topk_large_indices = host_topk(ttnn, mesh)
    hd, S, hq = 256, a.smax, a.hq
    g = torch.Generator().manual_seed(30)
    DR = ttnn.DRAM_MEMORY_CONFIG
    up = lambda x, dt=ttnn.bfloat16: R.upload(mesh, x, dtype=dt)  # noqa: E731

    def i16(t):  # raw bits of card 0's tensor (int16 for bf16, int32 for fp32)
        x = ttnn.to_torch(ttnn.get_device_tensors(t)[0]).contiguous()
        return x.view(torch.int16) if x.dtype == torch.bfloat16 else x.view(torch.int32)

    def proj(T, w):  # packer-produced bf16 rows: x [T, 64] @ W [64, w] on the device
        x = up(torch.randn(1, 1, T, 64, generator=g).bfloat16())
        W = up((torch.randn(1, 1, 64, w, generator=g) * 0.3).bfloat16())
        return ttnn.matmul(x, W, dtype=ttnn.bfloat16, memory_config=DR)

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

    def states():
        D.KVP = False
        old = lay.new_state()
        D.KVP = True
        new = lay.new_state()
        return old, new

    def cmp_caches(tag, old, new, n):
        ko, vo, kvp = i16(old["k"])[0, 0, :n], i16(old["v"])[0, 0, :n], i16(new["kvp"])[0, 0, :n]
        check(tag + " kvp V", kvp[:, :hd], vo)
        check(tag + " kvp K", kvp[:, hd:], ko)
        sm = min(n, int(tuple(new["k"].shape)[-2]))
        check(tag + " small K", i16(new["k"])[0, 0, :sm], ko[:sm])
        check(tag + " small V", i16(new["v"])[0, 0, :sm], vo[:sm])
        check(tag + " ik", i16(new["ik"])[0, 0, :n], i16(old["ik"])[0, 0, :n])

    def devpos(p, Rr, Sp):
        i32 = [ttnn.from_torch(torch.tensor([p + r], dtype=torch.int32), dtype=ttnn.int32, device=mesh) for r in range(Rr)]
        pf = up(torch.arange(p, p + Rr, dtype=torch.float32).view(1, 1, Rr, 1), ttnn.float32)
        m = torch.where(torch.arange(Sp).view(1, -1) <= torch.arange(p, p + Rr).view(-1, 1), 0.0, float("-inf"))
        return D.DevPos(i32, up(m.view(1, 1, Rr, Sp), ttnn.float32), Sp, pf)

    def qrows(T):
        return (proj(T, hq * hd), proj(T, 512), up((torch.randn(1, 1, T, 4, generator=g) * 0.05), ttnn.float32))

    try:
        D.PREFILL_SELECT = 1
        old, new = states()
        n = 0
        last = None
        for c in a.chunks:
            pos, T = (int(x) for x in c.split(":"))
            k, v, ki = proj(T, hd), proj(T, hd), proj(T, 128)
            for st in (old, new):
                lay.write_cache(st, pos, k, v, ki)
            n = pos + T
            last = (pos, T)
        cmp_caches("prefill", old, new, n)
        # prefill attention: the last chunk (select) and the first one (dense, < 2048 keys)
        for pos, T in (last, (0, 128)):
            q, qi, wts = qrows(T)
            outs = []
            for st in (old, new):
                if pos + T > lay.topk:
                    o = lay.prefill_select(q, qi, wts, st, pos)
                else:
                    o = lay.attend(q, qi, wts, st, D.prefill_keys(pos + T, S), up(torch.where(
                        torch.arange(D.prefill_keys(pos + T, S)).view(1, -1) <= torch.arange(pos, pos + T).view(-1, 1),
                        0.0, float("-inf")).view(1, 1, T, -1), ttnn.float32), False)
                outs.append(i16(o))
            check("prefill attention", outs[0], outs[1], pos=pos, T=T)
        # decode / verify rows past 2048 (select) at the end of the prompt
        p = n
        for Rr in a.rows:
            k, v, ki = proj(Rr, hd), proj(Rr, hd), proj(Rr, 128)
            q, qi, wts = qrows(Rr)
            Sp = -(-(p + Rr) // 512) * 512
            outs = []
            for st in (old, new):
                dp = devpos(p, Rr, Sp)
                lay.write_cache(st, dp, k, v, ki)
                outs.append(i16(lay.attend_selected(q, qi, wts, st, dp)))
            check("decode select", outs[0], outs[1], pos=p, R=Rr)
            p += Rr
        cmp_caches("after decode", old, new, p)
        # rows straddling 2048 (fresh states): small caches take rows < 2048 only; dense decode below 2048
        old, new = states()
        k, v, ki = proj(2016, hd), proj(2016, hd), proj(2016, 128)
        for st in (old, new):
            lay.write_cache(st, 0, k, v, ki)
        for p, Rr in ((2016, 4), (2046, 4)):
            k, v, ki = proj(Rr, hd), proj(Rr, hd), proj(Rr, 128)
            q, qi, wts = qrows(Rr)
            Sp = 2048 if p + Rr <= 2048 else 2560
            outs = []
            for st in (old, new):
                dp = devpos(p, Rr, Sp)
                lay.write_cache(st, dp, k, v, ki)
                if Sp <= 2048:
                    outs.append(i16(lay.attend(q, qi, wts, st, Sp, dp.mask, False, dev=True)))
                else:
                    outs.append(i16(lay.attend_selected(q, qi, wts, st, dp)))
            check("decode straddle", outs[0], outs[1], pos=p, R=Rr, Sp=Sp)
        cmp_caches("straddle", old, new, 2050)
        # lanes: two states each, one kv_write program
        (o0, n0), (o1, n1) = states(), states()
        R2 = 3
        k, v, ki = proj(2 * R2, hd), proj(2 * R2, hd), proj(2 * R2, 128)
        dps = [devpos(100, R2, 128), devpos(3000, R2, 3072)]
        for sts in ((o0, o1), (n0, n1)):
            kv_write.run_lanes([(lay._write_pairs(s, k, v, ki), dp.i32[0], l * R2) for l, (s, dp) in enumerate(zip(sts, dps))], R2)
        for tag, (o, nn), p in (("lane0", (o0, n0), 100), ("lane1", (o1, n1), 3000)):
            for nm, lo in (("V", 0), ("K", hd)):
                check(tag + " kvp " + nm, i16(nn["kvp"])[0, 0, p:p + R2, lo:lo + hd], i16(o[nm.lower()])[0, 0, p:p + R2])
            if p < 2048:
                check(tag + " small K", i16(nn["k"])[0, 0, p:p + R2], i16(o["k"])[0, 0, p:p + R2])
        # special values (denormals, -0, NaN) through chunk_rows and kv_write: the packed rows vs the device inputs
        spec = torch.tensor([0x0001, 0x8001, 0x8000, 0x7FC1, 0xFF80, 0x007F], dtype=torch.int32).to(torch.int16)
        kr = torch.randn(1, 1, 64, hd, generator=g).bfloat16()
        vr = torch.randn(1, 1, 64, hd, generator=g).bfloat16()
        kr.view(torch.int16)[0, 0, :, :6] = spec
        vr.view(torch.int16)[0, 0, :, 10:16] = spec
        kt, vt = up(kr), up(vr)
        kd, vd = i16(kt)[0, 0], i16(vt)[0, 0]
        res["upload_exact"] = bool(torch.equal(kd, kr.view(torch.int16)[0, 0]))
        kvp = ttnn.from_torch(torch.zeros(1, 1, 128, 2 * hd).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                              device=mesh, memory_config=DR)
        kv_write.chunk_rows(kt, vt, kvp, 32, 50)
        dp = devpos(90, 4, 128)
        k4, v4 = ttnn.slice(kt, [0, 0, 0, 0], [1, 1, 4, hd]), ttnn.slice(vt, [0, 0, 0, 0], [1, 1, 4, hd])
        kv_write.run([(v4, kvp, 0), (k4, kvp, 2 * hd)], dp.i32[0])  # col0 in bytes
        got = i16(kvp)[0, 0]
        ref = torch.cat([vd, kd], -1)
        check("special chunk_rows", got[32:82], ref[:50])
        check("special kv_write", got[90:94], torch.cat([i16(v4)[0, 0], i16(k4)[0, 0]], -1))
        check("special untouched rows zero", got[82:90], torch.zeros_like(got[82:90]))
    finally:
        res["all_bitwise"] = ok
        print("all_bitwise", ok, flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)


if __name__ == "__main__":
    main()
