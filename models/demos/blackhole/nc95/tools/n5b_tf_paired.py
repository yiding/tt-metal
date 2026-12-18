# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N5b: paired block-bootstrap comparison of two n5b_tf_decode arms over position regions (all / prompt / generated).

    python n5b_tf_paired.py tfd_long_r1.json [--prompt-len 3416] [--block 64]
"""

import argparse
import json

import torch


def paired(x, y, tx, ty, nb, B=4000, seed=0):
    blocks = (x.numel() + nb - 1) // nb
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, blocks, (B, blocks), generator=g)
    s = lambda t: torch.stack([t[i * nb:(i + 1) * nb].sum() for i in range(blocks)])  # noqa: E731
    bx, by, btx, bty = s(x), s(y), s(tx), s(ty)
    cnt = s(torch.ones_like(x))
    ratio = by[idx].sum(1) / bx[idx].sum(1)
    diff = (bty[idx].sum(1) - btx[idx].sum(1)) / cnt[idx].sum(1)
    q = lambda t: [round(float(t.quantile(0.025)), 4), round(float(t.quantile(0.975)), 4)]  # noqa: E731
    return {"n": x.numel(), "kl": [round(float(x.mean()), 5), round(float(y.mean()), 5)], "kl_ratio": round(float(y.sum() / x.sum()), 4),
            "kl_ratio_ci95": q(ratio), "top1": [round(float(tx.mean()), 4), round(float(ty.mean()), 4)],
            "top1_diff": round(float((ty.sum() - tx.sum()) / x.numel()), 4), "top1_diff_ci95": q(diff)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--prompt-len", type=int, default=0)
    ap.add_argument("--block", type=int, default=64)
    a = ap.parse_args()
    for f in a.files:
        d = json.load(open(f))
        A = d["arms"]
        names = d["args"]["arms"]
        pos = torch.tensor(A[names[0]]["pos"])
        regions = {"all": torch.ones_like(pos, dtype=torch.bool)}
        if a.prompt_len:
            regions.update(prompt=pos < a.prompt_len - 1, gen=pos >= a.prompt_len - 1)
        for nm, m in regions.items():
            x, y = (torch.tensor(A[k]["kl"], dtype=torch.float64)[m] for k in names)
            tx, ty = ((torch.tensor(A[k]["argmax"]) == torch.tensor(A[k]["ref_argmax"]))[m].double() for k in names)
            agree = float((torch.tensor(A[names[0]]["argmax"]) == torch.tensor(A[names[1]]["argmax"]))[m].double().mean())
            print(f, nm, names, json.dumps(paired(x, y, tx, ty, a.block)), "argmax_agree", round(agree, 4))


if __name__ == "__main__":
    main()
