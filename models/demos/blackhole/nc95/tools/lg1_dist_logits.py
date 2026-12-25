# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""LG1 host step for lg1_depth_check --dist: the saved readout hiddens of each route -> logits through the CPU fp32
head (the checkpoint's output.weight, as tools/n3_tf_analyze.py scores the oracle), then per row KL between every
pair of routes (mean / median / p99 / max) and top-1 agreement. The same head for every route: only the hiddens
differ.

    /data/venvs/nc95-cpu/bin/python -I models/demos/blackhole/nc95/tools/lg1_dist_logits.py --hidden r_dist_hidden.pt --out d.json
"""

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))

from models.demos.blackhole.nc95.reference.checkpoint import Checkpoint  # noqa: E402
from models.demos.blackhole.nc95.tools.common import load_avg  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    hid = torch.load(a.hidden)
    W = Checkpoint().f32("output.weight")
    names = list(hid)
    n = min(v.shape[0] for v in hid.values())
    D = W.shape[1]
    lp = {}
    for k, v in hid.items():
        h = v[:n, :D].float()
        lp[k] = torch.cat([(h[i : i + 128] @ W.t()).log_softmax(-1) for i in range(0, n, 128)])
    res = {"rows": n, "pairs": {}, "load_start": load_avg()}
    for i, x in enumerate(names):
        for y in names[i + 1 :]:
            A, B = lp[x], lp[y]
            kl = (A.exp() * (A - B)).sum(-1).double()
            res["pairs"][f"{x}||{y}"] = {
                "kl_mean": float(kl.mean()), "kl_median": float(kl.median()), "kl_p99": float(kl.quantile(0.99)),
                "kl_max": float(kl.max()), "kl_argmax_row": int(kl.argmax()),
                "top1_agree": float((A.argmax(-1) == B.argmax(-1)).double().mean()),
                "hidden_bitwise_rows": int((hid[x][:n] == hid[y][:n]).all(-1).sum())}
            print(x, y, json.dumps(res["pairs"][f"{x}||{y}"]), flush=True)
    res["wall_s"], res["load_end"] = round(time.time() - t0, 1), load_avg()
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
