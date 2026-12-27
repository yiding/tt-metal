# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N23 check: a sampled speculative step's device decisions (head_sample rows / residual + spec_ctl + samp_ctl) and
the draft picks against the host mirror (sampling.spec_mirror / draft_mirror), one device (simulator or card); the tp
"cards" of the vocabulary run on the one device in turn and the gathers are fabricated on the host.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n23_ctl_check.py
"""

import argparse
import json
import time

import numpy as np
import torch

from models.demos.blackhole.nc95.tt import runtime as R
from models.demos.blackhole.nc95.tt import sampling as S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vc", type=int, default=4096)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--cores", type=int, default=4)
    ap.add_argument("--cases", type=int, default=6)
    ap.add_argument("--depths", type=int, nargs="*", default=[2, 3])
    ap.add_argument("--lanes", type=int, nargs="*", default=[1, 2])
    ap.add_argument("--emb", type=int, nargs="*", default=[0, 1])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import head_sample
    from models.demos.blackhole.nc95.tt.fused.samp_ctl import SampCtl
    from models.demos.blackhole.nc95.tt.fused.spec_ctl import Ctl

    g = torch.Generator().manual_seed(a.seed)
    Dm = ttnn.DRAM_MEMORY_CONFIG
    tp, Vc, cores = a.tp, a.vc, a.cores
    V = tp * Vc

    def dev(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(x.contiguous(), dtype=dtype, layout=layout, device=mesh, memory_config=Dm)

    def put(t, x, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT):
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(x.contiguous(), dtype=dtype, layout=layout), t)

    def i32(v):
        return dev(torch.tensor([v], dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)

    ar = [dev(torch.arange(c * Vc, (c + 1) * Vc, dtype=torch.float32).view(1, 1, 1, Vc)) for c in range(tp)]
    lanes_params = [S.RECOMMENDED, S.SamplingParams(temperature=0.8, min_p=0.02, seed=987654321)]
    results, bad = [], 0
    t0 = time.time()

    def gathered(parts):  # per-card out tensors [1, 1, O, 16] -> device [tp, 1, O, 16]
        return dev(torch.cat([ttnn.to_torch(p).reshape(1, 1, -1, 16) for p in parts], 0))

    for emb in a.emb:
        for B in a.lanes:
            for k in a.depths:
                Rr = k + 1
                p_i = [i32(0) for _ in range(B)]
                oh = [dev(torch.zeros(1, 1, B * Rr, 1)) for _ in range(B)]
                cf = [dev(torch.zeros(1, 1, 1, 1)) for _ in range(B)]
                ci = [i32(0) for _ in range(B)]
                vp = {}
                if emb:
                    vp = dict(vpos_f=[dev(torch.zeros(1, 1, Rr, 1)) for _ in range(B)],
                              vpos_i=[[i32(0) for _ in range(Rr)] for _ in range(B)])
                ctl = Ctl(mesh, B, Rr, k, p_i, oh, cf, ci, **vp)
                sc = SampCtl(ctl, V, tp)
                # SampCtl.qcache is one [1, 1, 32, V] tensor on this device; per "card" we use slices
                qcs = [dev(torch.zeros(1, 1, 32, Vc)) for _ in range(tp)]
                pv = [lanes_params[l % 2] for l in range(B)]
                sc.set_params(pv)
                for case in range(a.cases):
                    ps = [int(torch.randint(0, 50000, (1,), generator=g)) for _ in range(B)]
                    for l in range(B):
                        put(p_i[l], torch.tensor([ps[l]], dtype=torch.int32))
                    # --- 1. the previous step's draft picks (k of them), filling drafts / qbuf / qcache
                    acc_prev = [int(torch.randint(0, k + 1, (1,), generator=g)) for _ in range(B)]
                    for l in range(B):  # chain position as the accept left it: the draft rows' p + a + 1
                        put(ci[l], torch.tensor([ps[l] - k - 1 + acc_prev[l]], dtype=torch.int32))
                    ctl.set_drafts([[0] * k for _ in range(B)])
                    sc.invalidate()
                    qrows, drafts_ref, qinfo = {}, [[] for _ in range(B)], {}
                    for n in range(k):
                        qlog = torch.randn(B, V, generator=g) * 3
                        qlog[:, 11] += 4.0  # overlap with p
                        pair = torch.zeros(tp, 1, B, 2)
                        for c in range(tp):
                            sl = qlog[:, c * Vc : (c + 1) * Vc]
                            pair[c, 0, :, 0], pair[c, 0, :, 1] = sl.max(-1).values, (sl.argmax(-1) + c * Vc).float()
                        pair_d = dev(pair)
                        cpos = [int(ttnn.to_torch(ci[l]).reshape(-1)[0]) for l in range(B)]
                        parts = [head_sample.rows(dev(qlog[:, c * Vc : (c + 1) * Vc].reshape(1, 1, B, Vc)), pair_d, sc.sp,
                                                  ctl.drafts, ar[c], ci, B=B, R=1, K=k, draft=True, qc=qcs[c],
                                                  cores=cores) for c in range(tp)]
                        st = gathered(parts)
                        qrows[n] = qlog.clone()
                        ctl.pick(pair_d, bump=n > 0)
                        sc.pick(st, pair_d)
                        for l in range(B):
                            Wq = S.weights(S.f32_bits(qlog[l].numpy()), int(S.f32_bits(qlog[l].max().reshape(1).numpy())[0]), pv[l])
                            tok_pos = cpos[l] + (1 if n == 0 else 2)
                            t, Sq, wt = S.draft_mirror(Wq, pv[l].seed, tok_pos, l, tp, cores)
                            drafts_ref[l].append(t)
                            qinfo[(l, n)] = (Wq, Sq, wt, int(S.f32_bits(qlog[l].max().reshape(1).numpy())[0]))
                    rec = ctl.read()
                    got_d = ctl.picked(rec, k)
                    qb = sc.read_qbuf()
                    ok_pick = got_d == drafts_ref
                    for l in range(B):
                        for n in range(k):
                            Wq, Sq, wt, mb = qinfo[(l, n)]
                            w = qb[(l * k + n) * 8 : (l * k + n) * 8 + 5].tolist()
                            ok_pick &= w == [1, Sq & 0xFFFFFFFF, Sq >> 32, wt, mb]
                    # --- 2. verify: rows l*R + r, drafts as picked (or host-written for point-mass cases)
                    pm = case % 3 == 2
                    drafts = [list(d) for d in drafts_ref]
                    if pm:  # host-written drafts: invalid qbuf -> point mass
                        ctl.set_drafts(drafts)
                        sc.invalidate()
                    vlog = torch.randn(B * Rr, V, generator=g) * 3
                    for l in range(B):
                        for r in range(k):
                            # make acceptance likely for some rows: target row near the draft law
                            if case % 3 == 0:
                                vlog[l * Rr + r] = torch.from_numpy(np.zeros(V, np.float32)) + 0.0
                                vlog[l * Rr + r] = (torch.randn(V, generator=g) * 0.3).float()
                                vlog[l * Rr + r, drafts[l][r]] += 6.0
                    pair = torch.zeros(tp, 1, B * Rr, 2)
                    for c in range(tp):
                        sl = vlog[:, c * Vc : (c + 1) * Vc]
                        pair[c, 0, :, 0], pair[c, 0, :, 1] = sl.max(-1).values, (sl.argmax(-1) + c * Vc).float()
                    pair_d = dev(pair)
                    lgs = [dev(vlog[:, c * Vc : (c + 1) * Vc].reshape(1, 1, B * Rr, Vc)) for c in range(tp)]
                    st = gathered([head_sample.rows(lgs[c], pair_d, sc.sp, ctl.drafts, ar[c], p_i, B=B, R=Rr, K=k,
                                                    probe=True, cores=cores) for c in range(tp)])
                    ctl.accept(pair_d)
                    sc.accept(st)
                    res = gathered([head_sample.residual(lgs[c], pair_d, sc.sp, ctl.drafts, ar[c], p_i, B=B, R=Rr, K=k,
                                                         qc=qcs[c], abuf=ctl.abuf, qbuf=sc.qbuf, stats=st, cores=cores)
                                    for c in range(tp)])
                    sc.final(st, res)
                    rec = ctl.read()
                    tg, accd = ctl.tgt(rec), ctl.acc(rec)
                    ok = ok_pick
                    exp_l = []
                    for l in range(B):
                        mb = [int(S.f32_bits(vlog[l * Rr + r].max().reshape(1).numpy())[0]) for r in range(Rr)]
                        Wps = [S.weights(S.f32_bits(vlog[l * Rr + r].numpy()), mb[r], pv[l]) for r in range(Rr)]
                        Wqs = [None if pm else qinfo[(l, r)][0] for r in range(k)]
                        em, aa = S.spec_mirror(Wps, Wqs, drafts[l], pv[l].seed, ps[l], tp, cores, lane=l)
                        exp_l.append((em, aa))
                        ok &= accd[l] == aa and tg[l][: aa + 1] == em
                        if emb:
                            idx_d = ttnn.to_torch(ctl.idx_d).reshape(-1).long().tolist()
                            idx_v = ttnn.to_torch(ctl.idx_v).reshape(-1).long().tolist()
                            ok &= idx_d[l * Rr : l * Rr + aa + 1] == em and idx_v[l * Rr] == em[-1]
                        cpos = int(ttnn.to_torch(ci[l]).reshape(-1)[0])
                        ohv = ttnn.to_torch(oh[l]).reshape(-1)[: B * Rr]
                        ok &= cpos == ps[l] + aa + 1 and int(ohv.argmax()) == l * Rr + aa and float(ohv.sum()) == 1.0
                    bad += not ok
                    results.append({"emb": emb, "B": B, "k": k, "case": case, "pm": pm, "ok": bool(ok),
                                    "pick_ok": bool(ok_pick), "acc": accd, "exp": [e[1] for e in exp_l]})
                    if not ok:
                        results[-1].update(got=[tg[l] for l in range(B)], exp_em=[e[0] for e in exp_l])
                        rh = ttnn.to_torch(res).reshape(tp, -1, 16)[:, :B, :8].long().tolist()
                        sth = ttnn.to_torch(st).reshape(tp, -1, 16)[:, :, :8].long().tolist()
                        dbg = []
                        for l in range(B):
                            aa = accd[l]
                            if aa < k:
                                mb = int(S.f32_bits(vlog[l * Rr + aa].max().reshape(1).numpy())[0])
                                Wp = S.weights(S.f32_bits(vlog[l * Rr + aa].numpy()), mb, pv[l])
                                q = None if pm else qinfo[(l, aa)][0]
                                Rw = S.residual_weights(Wp, q, int(Wp.sum()), 0 if q is None else int(q.sum()), drafts[l][aa])
                                dbg.append([S.card_draw(Rw[c * Vc:(c + 1) * Vc], pv[l].seed, ps[l] + aa + 1, 0, c, cores,
                                                        S.DOM_RES_CORE, S.DOM_RES_CARD) for c in range(tp)])
                                dbg.append(["Sp", int(Wp.sum()), "dev", [sth[c][l * Rr + aa][2:4] for c in range(tp)]])
                        qc_ok = [[bool(torch.equal(ttnn.to_torch(qcs[c]).reshape(32, Vc)[l * k + n], qrows[n][l, c * Vc:(c + 1) * Vc]))
                                  for n in range(k) for l in range(B)] for c in range(tp)]
                        rerun = []
                        for c in range(tp):
                            o2 = head_sample.residual(lgs[c], pair_d, sc.sp, ctl.drafts, ar[c], p_i, B=B, R=Rr, K=k,
                                                      qc=qcs[c], abuf=ctl.abuf, qbuf=sc.qbuf, stats=st, cores=cores)
                            rerun.append(ttnn.to_torch(o2).reshape(-1, 16)[:B, :8].long().tolist())
                        results[-1].update(res_dev=rh, res_mirror=dbg, qc_ok=qc_ok, rerun=rerun,
                                           abuf=ttnn.to_torch(ctl.abuf).reshape(-1)[:4].tolist(),
                                           qb=sc.read_qbuf()[:24].tolist(), drafts=drafts)
                    print(json.dumps(results[-1]), flush=True)
    R.close_mesh(mesh)
    summ = {"cases": len(results), "bad": bad, "wall_s": time.time() - t0,
            "acc_hist": np.bincount([x for r in results for x in r["acc"]], minlength=4).tolist()}
    print(json.dumps(summ), flush=True)
    if a.out:
        json.dump({"ok": bool(results) and not bad, "summary": summ, "results": results}, open(a.out, "w"), indent=1)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
