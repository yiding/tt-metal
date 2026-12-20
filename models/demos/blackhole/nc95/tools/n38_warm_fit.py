# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N38: fit the expert cache's warm ranking (``tt/expert_cache_warm.json``) from routing dumps (CPU only).

    python -m models.demos.blackhole.nc95.tools.n38_warm_fit [--dumps DIR] [--out FILE]

Rank per MoE ordinal: every expert by its count of passes that route to it (distinct per pass), hottest first, ties
by lower id (N36 ``sim.static_counts`` + ``argsort(-count, stable)``). A pass is one committed decode row (B=1 plain
decode), as N36's trunk warm set. The input is N14's device dumps (``ver_ids`` [S, 4, 28, 10] verify passes with the
accepted count per step; repetition loops cut at ``loop_start``, as N14 / N36). Refit on other traffic by pointing
``--dumps`` at dumps of the same format.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from models.demos.blackhole.nc95.tt.expert_cache import MOE_LAYERS, ROUTED_EXPERTS, WARM_FILE

DUMPS = "/data/q38fn-ws/validation/nc95-n14/dumps"


def committed_rows(record) -> np.ndarray:
    """One dump's committed decode rows [G, 28, 10] (verify rows 0..a of each step, before any repetition loop)."""

    v = record["ver_ids"].numpy().astype(np.int64)
    acc = np.array([a for _, a in record["steps"]])
    ls = record["meta"].get("loop_start")
    if ls is not None:  # keep steps whose committed rows start before the loop (gen[0] is the prefill token)
        cum = 1 + np.concatenate([[0], np.cumsum(acc + 1)[:-1]])
        keep = int((cum < ls).sum())
        v, acc = v[:keep], acc[:keep]
    if not len(acc):
        return np.zeros((0, MOE_LAYERS, 10), np.int64)
    return np.concatenate([v[s, : acc[s] + 1] for s in range(len(acc))])


def pass_counts(rows: np.ndarray, counts: np.ndarray | None = None) -> np.ndarray:
    """Add each pass's distinct experts per layer: rows [P, L, k] -> counts [L, 512]."""

    P, L, _ = rows.shape
    if counts is None:
        counts = np.zeros((L, ROUTED_EXPERTS), np.int64)
    for l in range(L):
        hot = np.zeros((P, ROUTED_EXPERTS), bool)
        np.put_along_axis(hot, rows[:, l], True, axis=1)
        counts[l] += hot.sum(0)
    return counts


def ranks(counts: np.ndarray) -> dict[str, list[int]]:
    return {str(l): np.argsort(-counts[l], kind="stable").tolist() for l in range(counts.shape[0])}


def main():
    import torch

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dumps", default=DUMPS)
    p.add_argument("--out", default=WARM_FILE)
    a = p.parse_args()
    counts = None
    items = passes = 0
    for fn in sorted(glob.glob(os.path.join(a.dumps, "*.pt"))):
        r = torch.load(fn, weights_only=False)
        if r.get("ver_ids") is None:
            continue
        rows = committed_rows(r)
        counts = pass_counts(rows, counts)
        items += 1
        passes += len(rows)
    out = {"rank": ranks(counts), "source": os.path.abspath(a.dumps), "items": items, "passes": passes,
           "method": "N38 n38_warm_fit: distinct-per-pass counts over committed B=1 decode rows, stable ties by id"}
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    os.replace(tmp, a.out)
    print(f"{a.out}: {items} items, {passes} passes")


if __name__ == "__main__":
    main()
