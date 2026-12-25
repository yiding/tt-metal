# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N16 follow-up, CPU side of tools/n16_tail_tf.py: KL(oracle || device) and top-1 agreement with the oracle on the
9..25-row tail rows of two arms (e.g. NC95_XBANKED=1 vs 0), paired cluster bootstrap over cuts, and the fraction of
rows whose device logits are bitwise equal between the arms.

    /data/venvs/nc95-cpu/bin/python -I models/demos/blackhole/nc95/tools/n16_tail_analyze.py --a <dir>/b1 --b <dir>/b0
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))

import torch  # noqa: E402

from models.demos.blackhole.nc95.reference.checkpoint import Checkpoint  # noqa: E402

N1 = "/data/q38fn-ws/validation/nc95-n0/n1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--out")
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    corpus = json.load(open(os.path.join(N1, "corpus.json")))
    head = Checkpoint().f32("output.weight")
    rows = []  # per cut: [kl_a, top1_a, kl_b, top1_b, n, bitwise rows]
    by_r = {}
    meta = []
    for c in corpus:
        ca, cb = (torch.load(os.path.join(d, f"{c['id']}.pt")) for d in (a.a, a.b))
        h_ref = torch.load(os.path.join(N1, "oracle_h", f"{c['id']}.pt"))
        for x, y in zip(ca, cb):
            assert (x["pre"], x["r"]) == (y["pre"], y["r"])
            p, r = x["pre"], x["r"]
            ref = (h_ref[p : p + r].float() @ head.t()).log_softmax(-1)
            ra = ref.argmax(-1)
            v = []
            for lg in (x["logits"], y["logits"]):
                lp = lg.float().log_softmax(-1)
                v += [float((ref.exp() * (ref - lp)).sum(-1).double().sum()), float((lp.argmax(-1) == ra).double().sum())]
            same = int((x["logits"] == y["logits"]).all(-1).sum())
            rows.append(v + [r, same])
            meta.append((c["id"], p, r, rows[-1]))
            by_r.setdefault(r, []).append(rows[-1])
    t = torch.tensor(rows, dtype=torch.float64)
    g = torch.Generator().manual_seed(0)
    idx = torch.randint(0, len(t), (a.iters, len(t)), generator=g)
    s = t[idx].sum(1)
    q = lambda v: [float(v.quantile(0.025)), float(v.quantile(0.975))]  # noqa: E731
    n = t[:, 4].sum()
    out = {
        "cuts": len(t), "rows": int(n), "bitwise_rows": int(t[:, 5].sum()),
        "kl_a": float(t[:, 0].sum() / n), "kl_b": float(t[:, 2].sum() / n),
        "top1_a": float(t[:, 1].sum() / n), "top1_b": float(t[:, 3].sum() / n),
        "kl_ratio": float(t[:, 0].sum() / t[:, 2].sum()), "kl_ratio_ci95": q(s[:, 0] / s[:, 2]),
        "top1_diff": float((t[:, 1].sum() - t[:, 3].sum()) / n), "top1_diff_ci95": q((s[:, 1] - s[:, 3]) / s[:, 4]),
        "by_tail": {r: {"cuts": len(v), "bitwise_rows": int(sum(x[5] for x in v)), "rows": int(sum(x[4] for x in v)),
                        "kl_a": sum(x[0] for x in v) / sum(x[4] for x in v), "kl_b": sum(x[2] for x in v) / sum(x[4] for x in v),
                        "top1_a": sum(x[1] for x in v) / sum(x[4] for x in v), "top1_b": sum(x[3] for x in v) / sum(x[4] for x in v)}
                    for r, v in sorted(by_r.items())},
        "worst_b": sorted(({"id": i, "pre": p, "r": r, "kl_a": x[0] / x[4], "kl_b": x[2] / x[4]} for i, p, r, x in meta),
                          key=lambda z: -z["kl_b"])[:8],
    }
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
