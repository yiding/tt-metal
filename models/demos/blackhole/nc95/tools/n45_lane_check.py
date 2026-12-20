# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N45 check: a request's sampled tokens do not depend on its lane or its partner. One device (simulator or card); the
tp "cards" of the vocabulary run on the one device in turn and the gathers are fabricated on the host (as
n23_ctl_check). Per case one "test request" (params, positions, logits rows) is generated from a per-case generator and
run through the device programs:
  B=1           the request alone (lane 0 of a one-lane ctl: the B=1 decoder's programs);
  B=2 lane 0    the request on lane 0, a different partner request (other seed / params / logits) on lane 1;
  B=2 lane 1    the request on lane 1, the partner on lane 0;
  B=2 dup       the request on both lanes (two concurrent requests with one seed).
Units: `plain` (head_sample.rows R=1 + the host card merge, the plain decode step) and `spec` (k draft picks:
head_sample.rows draft + spec_ctl.pick + samp_ctl.pick; then verify: head_sample.rows + accept + residual + final).
Pass: every arm's test-request tokens (plain token; drafts, accepted count, emitted tokens) equal the B=1 arm's and the
lane-free host mirror's. --out writes the tokens (to compare runs against other kernel sources, e.g. the pre-N45 ones).

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n45_lane_check.py
"""

import argparse
import json
import time

import numpy as np
import torch

from models.demos.blackhole.nc95.tt import runtime as R
from models.demos.blackhole.nc95.tt import sampling as S

TEST_P = [S.RECOMMENDED, S.SamplingParams(temperature=0.8, min_p=0.02, seed=987654321)]
PARTNER_P = S.SamplingParams(temperature=1.2, min_p=0.01, seed=0xABCDEF012345)


def request(seed, V, k, rows_scale):
    """one request's data from its own generator: positions, draft logits [k, V], verify logits [k+1, V]"""
    g = torch.Generator().manual_seed(seed)
    ps = int(torch.randint(0, 50000, (1,), generator=g))
    acc_prev = int(torch.randint(0, k + 1, (1,), generator=g))
    qlog = torch.randn(k, V, generator=g) * 3
    qlog[:, 11] += 4.0
    vlog = torch.randn(k + 1, V, generator=g) * rows_scale
    plain = torch.randn(V, generator=g) * 3
    return dict(ps=ps, acc_prev=acc_prev, qlog=qlog, vlog=vlog, plain=plain)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vc", type=int, default=2048)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--cores", type=int, default=3)
    ap.add_argument("--cases", type=int, default=3)
    ap.add_argument("--depths", type=int, nargs="*", default=[2])
    ap.add_argument("--emb", type=int, default=1)
    ap.add_argument("--seed", type=int, default=45)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import head_sample
    from models.demos.blackhole.nc95.tt.fused.samp_ctl import SampCtl
    from models.demos.blackhole.nc95.tt.fused.spec_ctl import Ctl

    Dm = ttnn.DRAM_MEMORY_CONFIG
    tp, Vc, cores = a.tp, a.vc, a.cores
    V = tp * Vc

    def dev(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(x.contiguous(), dtype=dtype, layout=layout, device=mesh, memory_config=Dm)

    def put(t, x, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT):
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(x.contiguous(), dtype=dtype, layout=layout), t)

    def i32(v):
        return dev(torch.tensor([v], dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)

    def gathered(parts):
        return dev(torch.cat([ttnn.to_torch(p).reshape(1, 1, -1, 16) for p in parts], 0))

    def pairs(x):
        pair = torch.zeros(tp, 1, x.shape[0], 2)
        for c in range(tp):
            sl = x[:, c * Vc : (c + 1) * Vc]
            pair[c, 0, :, 0], pair[c, 0, :, 1] = sl.max(-1).values, (sl.argmax(-1) + c * Vc).float()
        return dev(pair)

    def mbits(x):
        return int(S.f32_bits(x.max().reshape(1).numpy())[0])

    ar = [dev(torch.arange(c * Vc, (c + 1) * Vc, dtype=torch.float32).view(1, 1, 1, Vc)) for c in range(tp)]
    t0 = time.time()
    ctls = {}

    def ctl_for(B, k):
        if (B, k) not in ctls:
            Rr = k + 1
            p_i = [i32(0) for _ in range(B)]
            oh = [dev(torch.zeros(1, 1, B * Rr, 1)) for _ in range(B)]
            cf = [dev(torch.zeros(1, 1, 1, 1)) for _ in range(B)]
            ci = [i32(0) for _ in range(B)]
            vp = {}
            if a.emb:
                vp = dict(vpos_f=[dev(torch.zeros(1, 1, Rr, 1)) for _ in range(B)],
                          vpos_i=[[i32(0) for _ in range(Rr)] for _ in range(B)])
            ctl = Ctl(mesh, B, Rr, k, p_i, oh, cf, ci, **vp)
            sc = SampCtl(ctl, V, tp)
            qcs = [dev(torch.zeros(1, 1, 32, Vc)) for _ in range(tp)]
            ctls[(B, k)] = (ctl, sc, qcs, p_i, ci)
        return ctls[(B, k)]

    def run(reqs, pv, k, pm, near_all):
        """one plain draw + one spec step of len(reqs) lanes; per lane {plain, drafts, a, emitted}"""
        B, Rr = len(reqs), k + 1
        ctl, sc, qcs, p_i, ci = ctl_for(B, k)
        sc.set_params(pv)
        out = [dict() for _ in range(B)]
        # plain decode step (R = 1): rows + host card merge with key row 0 (lanes.py / decode.py)
        x = torch.stack([r["plain"] for r in reqs])
        for l in range(B):
            put(p_i[l], torch.tensor([reqs[l]["ps"]], dtype=torch.int32))
        pd = pairs(x)
        st = gathered([head_sample.rows(dev(x[:, c * Vc : (c + 1) * Vc].reshape(1, 1, B, Vc)), pd, sc.sp, ctl.drafts,
                                        ar[c], p_i, B=B, R=1, K=k, cores=cores) for c in range(tp)])
        sth = ttnn.to_torch(st).float()
        for l in range(B):
            out[l]["plain"] = S.host_pick(sth, l, pv[l].seed, reqs[l]["ps"] + 1, S.DOM_TGT, krow=0)
        # draft picks
        for l in range(B):
            put(ci[l], torch.tensor([reqs[l]["ps"] - k - 1 + reqs[l]["acc_prev"]], dtype=torch.int32))
        ctl.set_drafts([[0] * k for _ in range(B)])
        sc.invalidate()
        for n in range(k):
            q = torch.stack([r["qlog"][n] for r in reqs])
            pd = pairs(q)
            parts = [head_sample.rows(dev(q[:, c * Vc : (c + 1) * Vc].reshape(1, 1, B, Vc)), pd, sc.sp, ctl.drafts,
                                      ar[c], ci, B=B, R=1, K=k, draft=True, qc=qcs[c], cores=cores) for c in range(tp)]
            st = gathered(parts)
            ctl.pick(pd, bump=n > 0)
            sc.pick(st, pd)
        drafts = ctl.picked(ctl.read(), k)
        if pm:
            ctl.set_drafts(drafts)
            sc.invalidate()
        # verify
        v = torch.cat([r["vlog"] for r in reqs])
        for l in range(B):  # likely accepts on some rows (all rows for near_all: bonus draws): the target near the drafts
            for r in range(k):
                if near_all or (reqs[l]["ps"] + r) % 2 == 0:
                    v[l * Rr + r] = v[l * Rr + r] * 0.1
                    v[l * Rr + r, drafts[l][r]] += 6.0
        pd = pairs(v)
        lgs = [dev(v[:, c * Vc : (c + 1) * Vc].reshape(1, 1, B * Rr, Vc)) for c in range(tp)]
        st = gathered([head_sample.rows(lgs[c], pd, sc.sp, ctl.drafts, ar[c], p_i, B=B, R=Rr, K=k, probe=True,
                                        cores=cores) for c in range(tp)])
        ctl.accept(pd)
        sc.accept(st)
        res = gathered([head_sample.residual(lgs[c], pd, sc.sp, ctl.drafts, ar[c], p_i, B=B, R=Rr, K=k, qc=qcs[c],
                                             abuf=ctl.abuf, qbuf=sc.qbuf, stats=st, cores=cores) for c in range(tp)])
        sc.final(st, res)
        rec = ctl.read()
        tg, accd = ctl.tgt(rec), ctl.acc(rec)
        for l in range(B):
            out[l].update(drafts=list(drafts[l]), a=int(accd[l]), emitted=list(tg[l][: accd[l] + 1]))
        # the lane-free host mirror of lane l
        mir = []
        for l in range(B):
            p = pv[l]
            W = S.weights(S.f32_bits(x[l].numpy()), mbits(x[l]), p)
            m = dict(plain=S.sample_mirror(W, p.seed, reqs[l]["ps"] + 1, 0, tp, cores, "tgt")[0])
            cp, dr_ref, Wqs = reqs[l]["ps"] - k - 1 + reqs[l]["acc_prev"], [], []
            for n in range(k):
                Wq = S.weights(S.f32_bits(reqs[l]["qlog"][n].numpy()), mbits(reqs[l]["qlog"][n]), p)
                dr_ref.append(S.draft_mirror(Wq, p.seed, cp + n + 1, l, tp, cores)[0])  # chain bumped after picks 1..
                Wqs.append(None if pm else Wq)
            Wps = [S.weights(S.f32_bits(v[l * Rr + r].numpy()), mbits(v[l * Rr + r]), p) for r in range(Rr)]
            em, aa = S.spec_mirror(Wps, Wqs, dr_ref, p.seed, reqs[l]["ps"], tp, cores, lane=l)
            m.update(drafts=dr_ref, a=aa, emitted=em)
            mir.append(m)
        return out, mir

    results, bad = [], 0
    for k in a.depths:
        for case in range(a.cases):
            p_test = TEST_P[case % 2]
            pm = case % 3 == 2
            test = request(a.seed * 100003 + k * 1009 + case, V, k, 3.0)
            partner = request(a.seed * 100003 + k * 1009 + case + 50000, V, k, 3.0)
            arms = {"b1": ([test], [p_test], 0), "l0": ([test, partner], [p_test, PARTNER_P], 0),
                    "l1": ([partner, test], [PARTNER_P, p_test], 1), "dup": ([test, test], [p_test, p_test], 1)}
            got, ok = {}, True
            for name, (reqs, pv, li) in arms.items():
                out, mir = run(reqs, pv, k, pm, case % 4 == 0)
                got[name] = out[li]
                if out != mir:  # every lane (partner too) = the lane-free mirror
                    ok = False
                    print(json.dumps({"arm": name, "mismatch": [[o, m] for o, m in zip(out, mir) if o != m]}), flush=True)
                if name == "dup":
                    ok &= out[0] == out[1]
            ok &= all(got[n] == got["b1"] for n in got)
            bad += not ok
            results.append({"k": k, "case": case, "pm": pm, "seed": p_test.seed, "ok": bool(ok), "tokens": got})
            print(json.dumps(results[-1]), flush=True)
    R.close_mesh(mesh)
    summ = {"cases": len(results), "bad": bad, "wall_s": time.time() - t0,
            "acc": [r["tokens"]["b1"]["a"] for r in results]}
    print(json.dumps(summ), flush=True)
    if a.out:
        json.dump({"summary": summ, "results": results}, open(a.out, "w"), indent=1)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
