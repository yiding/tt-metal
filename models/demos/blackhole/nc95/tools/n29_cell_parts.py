# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""component tests for pos2|x1 on path s2 (x1 from the step-1 residual; step-2 row 0 decides x2 with draft d1'):
d1' draws vs q (the step-1 draft row law), accept rate per d1' vs min(1, p/q), residual draws vs R / sum R, x2 vs p.
p, q from an eager replay of the same file (fixed for a given x1)."""
import sys, json, torch, numpy as np
from collections import Counter
from scipy import stats as sst
from models.demos.blackhole.nc95.tools.n23_stat_gate import test_counts
from models.demos.blackhole.nc95.tt import sampling as S
P_ = S.SamplingParams(temperature=1.0, min_p=0.005, seed=0)
def W(lg): return S.weights_t(lg.float(), P_).astype(np.int64)
def short(r): return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items() if k in ("n","chi2","dof","p_chi2","p_chi2_mc","p_tv","small_pool")}
args = sys.argv[1:]
pool = {}
for fj, fp in zip(args[::2], args[1::2]):
    d, rows = json.load(open(fj)), torch.load(fp)
    for rp in rows["replays"]:
        if rp["path"] != "s2": continue
        arm, x1 = rp["arm"], rp["x1"]
        if (fj, arm, x1) in pool: continue
        caps = rp["rows"]; ver = [i for i, c in enumerate(caps) if not c["draft"]]
        Wp, Wq = W(caps[ver[1]]["lg"][0]), W(caps[ver[0] + 1]["lg"][0])
        Sp, Sq = int(Wp.sum()), int(Wq.sum()); p, q = Wp / Sp, Wq / Sq
        Rw = S.residual_weights(Wp, Wq, Sp, Sq, 0).astype(np.float64); r = Rw / Rw.sum()
        tr = [t for t in d["arms"][arm]["trials"] if t["x"][0] == x1 and len(t["steps"][0][1]) == 1]
        dr = Counter(t["steps"][1][0][0] for t in tr)
        acc = [(t["steps"][1][0][0], len(t["steps"][1][1]) >= 2 or t["steps"][1][1][0] == t["steps"][1][0][0]) for t in tr]
        # accepted iff the step-2 emitted list starts with d1' as an accepted draft: emitted length >= 2, or length 1 with x2 == d1' (ambiguous: residual can't emit d1' when q(d1') >= p(d1'))
        res = Counter(t["x"][1] for t, (dd, a) in zip(tr, acc) if not a)
        print("==", fj, arm, "x1", x1, "trials on path s2", len(tr))
        print("  d1' draws vs q:", short(test_counts(dr, torch.from_numpy(q), rng=np.random.default_rng(0))))
        na = Counter(); nn = Counter()
        for dd, a in acc: nn[dd] += 1; na[dd] += a
        rows_ = []
        for dd, n in nn.most_common(6):
            e = min(1.0, p[dd] / q[dd]) if q[dd] > 0 else float("nan")
            rows_.append((int(dd), n, na[dd], round(e * n, 1), round(float(sst.binomtest(na[dd], n, min(e, 1.0)).pvalue), 4) if e == e else None))
        print("  accept per d1' (d, n, accepted, expected, binom p):", rows_)
        tot_a, tot_e = sum(na.values()), sum(min(1.0, p[dd] / q[dd]) for dd, _ in acc)
        print("  accepted total", tot_a, "expected", round(tot_e, 1))
        print("  residual draws vs R:", short(test_counts(res, torch.from_numpy(r), rng=np.random.default_rng(0))))
        print("  x2 vs p:", short(test_counts(Counter(t["x"][1] for t in tr), torch.from_numpy(p), rng=np.random.default_rng(0))))
        pool[(fj, arm, x1)] = (dr, res)
