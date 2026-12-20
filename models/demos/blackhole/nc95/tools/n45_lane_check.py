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
    ap.add_argument("--no-share", action="store_true", help="per-ctl draft-law stores (pre-N45b; no switch arms)")
    ap.add_argument("--reset-at-switch", action="store_true",
                    help="negative control: point mass after a switch (pre-N45b decoders); switch arms should differ")
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import head_sample
    from models.demos.blackhole.nc95.tt.fused.samp_ctl import SampCtl, SharedLaws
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
    ctls, laws = {}, {}

    def laws_for(k):
        """N45b: one lane-major draft-law store per depth (qbuf + this tool's per-"card" qcache slices), shared by the
        two-lane ctl and both lanes' B=1 ctls (--no-share: every ctl its own, the pre-N45b layout)"""
        if k not in laws:
            laws[k] = (SharedLaws(mesh, V, tp, 2, k), [dev(torch.zeros(1, 1, 32, Vc)) for _ in range(tp)])
        return laws[k]

    def ctl_for(B, k, lane0=0):
        if (B, k, lane0) not in ctls:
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
            if a.no_share:
                sc, qcs = SampCtl(ctl, V, tp), [dev(torch.zeros(1, 1, 32, Vc)) for _ in range(tp)]
            else:
                lw, qcs = laws_for(k)
                sc = SampCtl(ctl, V, tp, laws=lw, lane=lane0)
            ctls[(B, k, lane0)] = (ctl, sc, qcs, p_i, ci)
        return ctls[(B, k, lane0)]

    def plain(reqs, pv, k, lane0):
        """the plain decode step (R = 1): rows + host card merge with key row 0 (lanes.py / decode.py)"""
        B = len(reqs)
        ctl, sc, qcs, p_i, ci = ctl_for(B, k, lane0)
        sc.set_params(pv)
        x = torch.stack([r["plain"] for r in reqs])
        for l in range(B):
            put(p_i[l], torch.tensor([reqs[l]["ps"]], dtype=torch.int32))
        pd = pairs(x)
        st = gathered([head_sample.rows(dev(x[:, c * Vc : (c + 1) * Vc].reshape(1, 1, B, Vc)), pd, sc.sp, ctl.drafts,
                                        ar[c], p_i, B=B, R=1, K=k, cores=cores, qbase=sc.qbase) for c in range(tp)])
        sth = ttnn.to_torch(st).float()
        return [S.host_pick(sth, l, pv[l].seed, reqs[l]["ps"] + 1, S.DOM_TGT, krow=0) for l in range(B)]

    def picks(reqs, pv, k, lane0):
        """the previous step's k draft picks of every lane on ctl (B, lane0): drafts / qbuf slots / qcache rows"""
        B = len(reqs)
        ctl, sc, qcs, p_i, ci = ctl_for(B, k, lane0)
        sc.set_params(pv)
        for l in range(B):
            put(ci[l], torch.tensor([reqs[l]["ps"] - k - 1 + reqs[l]["acc_prev"]], dtype=torch.int32))
        ctl.set_drafts([[0] * k for _ in range(B)])
        sc.invalidate()
        for n in range(k):
            q = torch.stack([r["qlog"][n] for r in reqs])
            pd = pairs(q)
            parts = [head_sample.rows(dev(q[:, c * Vc : (c + 1) * Vc].reshape(1, 1, B, Vc)), pd, sc.sp, ctl.drafts,
                                      ar[c], ci, B=B, R=1, K=k, draft=True, qc=qcs[c], cores=cores, qbase=sc.qbase)
                     for c in range(tp)]
            st = gathered(parts)
            ctl.pick(pd, bump=n > 0)
            sc.pick(st, pd)
        return [list(d) for d in ctl.picked(ctl.read(), k)]

    def verify(reqs, pv, k, lane0, drafts, keep, near_all):
        """one verify step of the lanes on ctl (B, lane0) with host-set drafts; keep[l]: lane l's slots hold its drafts'
        laws (N45b switch), else point mass for it. Per lane {a, emitted}."""
        B, Rr = len(reqs), k + 1
        ctl, sc, qcs, p_i, ci = ctl_for(B, k, lane0)
        sc.set_params(pv)
        for l in range(B):
            put(p_i[l], torch.tensor([reqs[l]["ps"]], dtype=torch.int32))
        ctl.set_drafts(drafts)
        sc.invalidate([l for l in range(B) if not keep[l]])
        v = torch.cat([r["vlog"] for r in reqs])
        for l in range(B):  # likely accepts on some rows (all rows for near_all: bonus draws): the target near the drafts
            for r in range(k):
                if near_all or (reqs[l]["ps"] + r) % 2 == 0:
                    v[l * Rr + r] = v[l * Rr + r] * 0.1
                    v[l * Rr + r, drafts[l][r]] += 6.0
        pd = pairs(v)
        lgs = [dev(v[:, c * Vc : (c + 1) * Vc].reshape(1, 1, B * Rr, Vc)) for c in range(tp)]
        st = gathered([head_sample.rows(lgs[c], pd, sc.sp, ctl.drafts, ar[c], p_i, B=B, R=Rr, K=k, probe=True,
                                        cores=cores, qbase=sc.qbase) for c in range(tp)])
        ctl.accept(pd)
        sc.accept(st)
        res = gathered([head_sample.residual(lgs[c], pd, sc.sp, ctl.drafts, ar[c], p_i, B=B, R=Rr, K=k, qc=qcs[c],
                                             abuf=ctl.abuf, qbuf=sc.qbuf, stats=st, cores=cores, qbase=sc.qbase)
                        for c in range(tp)])
        sc.final(st, res)
        rec = ctl.read()
        tg, accd = ctl.tgt(rec), ctl.acc(rec)
        return [dict(a=int(accd[l]), emitted=list(tg[l][: accd[l] + 1])) for l in range(B)], v

    def mirror(req, p, k, v_rows, drafts, pm, lane):
        """the lane-free host mirror of one request's step (pm: point-mass accept of `drafts`)"""
        W = S.weights(S.f32_bits(req["plain"].numpy()), mbits(req["plain"]), p)
        m = dict(plain=S.sample_mirror(W, p.seed, req["ps"] + 1, 0, tp, cores, "tgt")[0])
        cp, dr_ref, Wqs = req["ps"] - k - 1 + req["acc_prev"], [], []
        for n in range(k):
            Wq = S.weights(S.f32_bits(req["qlog"][n].numpy()), mbits(req["qlog"][n]), p)
            dr_ref.append(S.draft_mirror(Wq, p.seed, cp + n + 1, lane, tp, cores)[0])  # chain bumped after picks 1..
            Wqs.append(None if pm else Wq)
        dd = drafts if pm else dr_ref
        Wps = [S.weights(S.f32_bits(v_rows[r].numpy()), mbits(v_rows[r]), p) for r in range(k + 1)]
        em, aa = S.spec_mirror(Wps, Wqs, dd, p.seed, req["ps"], tp, cores, lane=lane)
        m.update(drafts=dr_ref, a=aa, emitted=em)
        return m

    def arm(pick_on, verify_on, reqs, pv, k, pm, near_all, host_drafts=None):
        """pick_on / verify_on: ("B", None) the two-lane ctl, or ("1", lane) a lane's B=1 ctl. Returns per lane of
        `reqs` {plain, drafts, a, emitted} and the mirror's."""
        B = len(reqs)
        out = [dict() for _ in range(B)]
        if verify_on[0] == "B":
            pl = plain(reqs, pv, k, 0)
        else:
            pl = plain(reqs[verify_on[1]: verify_on[1] + 1], pv[verify_on[1]: verify_on[1] + 1], k, verify_on[1])
            pl = [pl[0] if l == verify_on[1] else None for l in range(B)]
        if pick_on[0] == "B":
            dr = picks(reqs, pv, k, 0)
        else:
            L = pick_on[1]
            dr = [None] * B
            dr[L] = picks([reqs[L]], [pv[L]], k, L)[0]
        keep = [not pm and dr[l] is not None and (not a.reset_at_switch or pick_on == verify_on) for l in range(B)]
        drafts = [dr[l] if dr[l] is not None else host_drafts for l in range(B)]
        if verify_on[0] == "B":
            vo, v = verify(reqs, pv, k, 0, drafts, keep, near_all)
            lanes = range(B)
        else:
            L = verify_on[1]
            vo1, v = verify([reqs[L]], [pv[L]], k, L, [drafts[L]], [keep[L]], near_all)
            vo, lanes = [vo1[0] if l == L else None for l in range(B)], [L]
            v = torch.cat([v if l == L else torch.zeros(k + 1, V) for l in range(B)])
        mir = []
        for l in lanes:
            out[l] = dict(plain=pl[l], drafts=dr[l] if dr[l] is not None else None, **vo[l])
            mm = mirror(reqs[l], pv[l], k, v[l * (k + 1):(l + 1) * (k + 1)], drafts[l], not keep[l], l)
            if dr[l] is None:
                mm["drafts"] = None
            mir.append((l, mm))
        return out, mir

    results, bad = [], 0
    hd = [3, 5, 7, 9]  # host-written (point-mass) drafts of a partner admitted at a switch
    for k in a.depths:
        for case in range(a.cases):
            p_test = TEST_P[case % 2]
            pm = case % 3 == 2
            near = case % 4 == 0
            X = request(a.seed * 100003 + k * 1009 + case, V, k, 3.0)
            Y = request(a.seed * 100003 + k * 1009 + case + 50000, V, k, 3.0)
            px, py = p_test, PARTNER_P
            arms = {  # name: (pick on, verify on, reqs, params, test lane)
                "b1": (("1", 0), ("1", 0), [X], [px], 0),
                "b1L1": (("1", 1), ("1", 1), [Y, X], [py, px], 1),
                "l0": (("B", None), ("B", None), [X, Y], [px, py], 0),
                "l1": (("B", None), ("B", None), [Y, X], [py, px], 1),
                "dup": (("B", None), ("B", None), [X, X], [px, px], 1),
                "sw21_0": (("B", None), ("1", 0), [X, Y], [px, py], 0),
                "sw21_1": (("B", None), ("1", 1), [Y, X], [py, px], 1),
                "sw12_0": (("1", 0), ("B", None), [X, Y], [px, py], 0),
                "sw12_1": (("1", 1), ("B", None), [Y, X], [py, px], 1),
            }
            if a.no_share:  # pre-N45b layout: switch arms are expected to differ (point mass after a switch)
                arms = {n: v for n, v in arms.items() if not n.startswith("sw") and n != "b1L1"}
            got, ok = {}, True
            for name, (po, vo, reqs, pv, li) in arms.items():
                out, mir = arm(po, vo, reqs, pv, k, pm, near, host_drafts=hd[:k])
                got[name] = {x: y for x, y in out[li].items() if x != "drafts" or y is not None}
                for l, mm in mir:
                    o = {x: y for x, y in out[l].items()}
                    if mm["drafts"] is None:
                        mm = {x: y for x, y in mm.items() if x != "drafts"}
                        o = {x: y for x, y in o.items() if x != "drafts"}
                    if o != mm:
                        ok = False
                        print(json.dumps({"arm": name, "lane": l, "dev": o, "mirror": mm}), flush=True)
            ref = {x: y for x, y in got["b1"].items()}
            for name, g in got.items():
                for f in ("plain", "drafts", "a", "emitted"):
                    if g.get(f) != ref.get(f):
                        ok = False
                        print(json.dumps({"arm": name, "field": f, "got": g.get(f), "b1": ref.get(f)}), flush=True)
            bad += not ok
            results.append({"k": k, "case": case, "pm": pm, "seed": p_test.seed, "ok": bool(ok), "tokens": got})
            print(json.dumps({x: y for x, y in results[-1].items() if x != "tokens"} | {"a": ref["a"]}), flush=True)
    R.close_mesh(mesh)
    summ = {"cases": len(results), "bad": bad, "wall_s": time.time() - t0,
            "acc": [r["tokens"]["b1"]["a"] for r in results]}
    print(json.dumps(summ), flush=True)
    if a.out:
        json.dump({"summary": summ, "results": results}, open(a.out, "w"), indent=1)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
