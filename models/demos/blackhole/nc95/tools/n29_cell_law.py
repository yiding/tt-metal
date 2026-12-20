# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""exact output law of the device's integer accept / residual rule at the row deciding x2 (path s2: step-2 verify
row 0, draft d1' drawn from the step-1 draft row) vs the target law; per replay of n29_cell"""
import sys, json, torch, numpy as np
from models.demos.blackhole.nc95.tt import sampling as S
P_ = S.SamplingParams(temperature=1.0, min_p=0.005, seed=0)
def W(lg): return S.weights_t(lg.float(), P_).astype(np.int64)
for fp in sys.argv[1:]:
    rows = torch.load(fp)
    for rp in rows["replays"]:
        if rp["path"] != "s2": continue
        caps = rp["rows"]; k = sum(1 for c in caps[:1+8] if c["draft"]) if False else None
        ver = [i for i, c in enumerate(caps) if not c["draft"]]
        v1, v2 = ver[0], ver[1]
        dq = caps[v1 + 1]["lg"][0]           # step-1 draft row: the law of d1'
        Wp = W(caps[v2]["lg"][0]); Wq = W(dq)
        Sp, Sq = int(Wp.sum()), int(Wq.sum())
        p, q = Wp / Sp, Wq / Sq
        # accept prob of draft d: min(1, p/q) via accept_test's integer rule (u32 uniform): P = #{u: u*Wq_d*Sp < Wp_d<<32*Sq}/2^32
        acc = np.zeros_like(p)
        nz = Wq > 0
        thr = (Wp[nz].astype(object) * (1 << 32) * Sq)
        den = (Wq[nz].astype(object) * Sp)
        acc_nz = np.array([min(1.0, float(-(-t // d)) / 2**32) for t, d in zip(thr, den)])
        acc[nz] = acc_nz
        Rw = S.residual_weights(Wp, Wq, Sp, Sq, 0).astype(np.float64)
        beta = float((q * acc).sum())
        out = q * acc + (1 - beta) * Rw / Rw.sum()
        tv = 0.5 * np.abs(out - p).sum()
        top = np.argsort(-p)[:8]
        d_tr = rp["trial"]["steps"][1][0]
        print(fp, rp["arm"], rp["x1"], "seed", rp["seed"], "step2 drafts", d_tr, "q(d1')", round(float(q[d_tr[0]]), 4),
              "| TV(out law, p) =", f"{tv:.2e}", "beta", round(beta, 4), "kept p/q/R", int((Wp>0).sum()), int((Wq>0).sum()), int((Rw>0).sum()))
        print("   top p:", [(int(t), round(float(p[t]), 4), round(float(q[t]), 4), round(float(out[t]), 4)) for t in top])
        print("   tail (outside top 8): p", round(float(np.sort(p)[::-1][8:].sum()), 4), "out", round(float(np.sort(out)[::-1][8:].sum()), 4),
              "q", round(float(q[np.argsort(-p)[8:]].sum()), 4))
