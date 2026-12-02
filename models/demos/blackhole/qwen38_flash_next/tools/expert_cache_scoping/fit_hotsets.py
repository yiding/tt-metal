"""M5 C1: fit the static hot sets from serve captures (parse.py outputs).

Per backbone layer, every expert ranked by the number of verify passes that route to it (distinct per pass), over the
given runs' complete passes (all rows forms: B=1 5-row and B=2 10-row passes count alike). Ties by expert id. The
runtime (``QWEN38_EXPERT_CACHE_SETS``) takes the first K of each card's home range from this ranking.

python fit_hotsets.py OUT.json RUN_DIR/parsed.pt [...]
"""

import json
import sys

import numpy as np
import torch


def main():
    out, runs = sys.argv[1], sys.argv[2:]
    freq = np.zeros((48, 512), np.int64)
    passes = 0
    for run in runs:
        d = torch.load(run, weights_only=False)
        for p in d["passes"]:
            if not p["complete"]:
                continue
            passes += 1
            ids = p["ids"]  # [48, rows, 10], -1 for layers outside the capture's CPU set
            for layer in range(48):
                e = np.unique(ids[layer].reshape(-1))
                e = e[e >= 0]
                freq[layer, e] += 1
    rank = {}
    for layer in range(48):
        order = sorted(range(512), key=lambda e: (-freq[layer, e], e))
        rank[str(layer)] = order
    doc = {"source": runs, "passes": passes, "rank": rank,
           "pass_counts": {str(layer): freq[layer].tolist() for layer in range(48)}}
    json.dump(doc, open(out, "w"))
    print(f"{passes} passes from {len(runs)} runs -> {out}")


if __name__ == "__main__":
    main()
