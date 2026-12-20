# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N29 cell analysis (CPU): n29_cell outputs -> pos1 / pos2|x1 tests per arm and x2 path, against the oracle law
(eager decode logits) and against the law of the logits the draws actually came from (eager replay captures);
logit differences, tail mass, and the exact output law of the device's integer accept / residual rule.

    python models/demos/blackhole/nc95/tools/n29_cell_cpu.py cell_1001.json cell_1001.pt [more pairs]
"""

import json
import sys
from collections import Counter

import numpy as np
import torch

from models.demos.blackhole.nc95.tools.n23_stat_gate import test_counts
from models.demos.blackhole.nc95.tt import sampling as S

P_ = S.SamplingParams(temperature=1.0, min_p=0.005, seed=0)


def law_dev(lg):
    return S.device_probs(lg.float(), P_)


def law_ex(lg):
    return S.exact_probs(lg.double(), P_)


def cmp_logits(a, b):
    a, b = a.double(), b.double()
    la, lb = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
    pa, pb = law_ex(a), law_ex(b)
    return {"max_abs": float((a - b).abs().max()), "kl_raw": float((la.exp() * (la - lb)).sum()),
            "tv_filtered": 0.5 * float((pa - pb).abs().sum()), "kept": [int((pa > 0).sum()), int((pb > 0).sum())],
            "argmax": [int(a.argmax()), int(b.argmax())]}


def tail_mass(p, n=8):
    """mass outside the top n tokens"""
    s = torch.sort(p, descending=True).values
    return float(s[n:].sum())


def short(r):
    return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()
            if k in ("n", "chi2", "dof", "p_chi2", "p_chi2_mc", "p_tv", "tv", "small_pool")}


def main(pairs):
    agg = {}
    for fj, fp in pairs:
        d, rows = json.load(open(fj)), torch.load(fp)
        t0 = d["t0"]
        orc = rows["oracle"]
        print("==", fj, "P", d["P"], "t0", t0, "load", d["load_start"], d.get("load_end"), "wall", d.get("wall_s"))
        p1 = law_ex(orc[str(t0)]["dec"])
        print("pos1 oracle dec vs pre", cmp_logits(orc[str(t0)]["dec"], orc[str(t0)]["pre"]))
        for x1 in d["args"]["x1"]:
            k = f"{t0},{x1}"
            print(f"pos2|{x1} oracle dec vs pre", cmp_logits(orc[k]["dec"], orc[k]["pre"]))
        for arm, v in d["arms"].items():
            tr = v["trials"]
            print("--", arm, "trials", len(tr), "det", v["restore_deterministic"], "s/trial", round(v["s_per_trial"], 4))
            if tr[0]["steps"]:
                print("   start drafts", tr[0]["steps"][0][0], "first-step accepted hist",
                      dict(Counter(len(t["steps"][0][1]) - 1 for t in tr)))
            r = test_counts(Counter(t["x"][0] for t in tr), p1, rng=np.random.default_rng(0))
            print("   pos1", short(r))
            agg.setdefault((arm, "pos1"), Counter()).update(t["x"][0] for t in tr)
            for x1 in d["args"]["x1"]:
                p2 = law_ex(orc[f"{t0},{x1}"]["dec"])
                sub = [t for t in tr if t["x"][0] == x1]
                if not sub:
                    continue
                r = test_counts(Counter(t["x"][1] for t in sub), p2, rng=np.random.default_rng(0))
                print(f"   pos2|{x1}", short(r))
                agg.setdefault((arm, f"pos2|{x1}"), Counter()).update(t["x"][1] for t in sub)
                if tr[0]["steps"]:
                    for path in ("s1", "s2"):
                        ss = [t for t in sub if (len(t["steps"][0][1]) >= 2) == (path == "s1")]
                        if len(ss) >= 30:
                            r = test_counts(Counter(t["x"][1] for t in ss), p2, rng=np.random.default_rng(0))
                            print(f"     path {path}", short(r))
                            agg.setdefault((arm, f"pos2|{x1}|{path}"), Counter()).update(t["x"][1] for t in ss)
        for rp in rows["replays"]:
            x1, path, arm = rp["x1"], rp["path"], rp["arm"]
            ver = [c for c in rp["rows"] if not c["draft"]]
            print("   replay", arm, x1, path, "same", rp["same"], "steps", rp["trial"]["steps"],
                  "captures", [(c["draft"], tuple(c["lg"].shape)) for c in rp["rows"]])
            # the row that decided x2: step-1 verify row 1 (s1) or step-2 verify row 0 (s2)
            lg = ver[0]["lg"][1] if path == "s1" else ver[1]["lg"][0]
            p2d = orc[f"{t0},{x1}"]["dec"]
            c = cmp_logits(lg, p2d)
            c["tail_outside_top8"] = [tail_mass(law_ex(lg)), tail_mass(law_ex(p2d))]
            c["law_tv_dev_vs_exact_verify_row"] = 0.5 * float((law_dev(lg) - law_ex(lg)).abs().sum())
            print("     x2 row vs oracle dec:", c)
            agg.setdefault(("row", arm, x1, path), []).append(lg)
    print("== pooled over files")
    for key, cnt in agg.items():
        if key[0] == "row":
            continue
        arm, what = key
        print(arm, what, "n", sum(cnt.values()), "top", cnt.most_common(8))
    return agg


if __name__ == "__main__":
    a = sys.argv[1:]
    main(list(zip(a[::2], a[1::2])))
