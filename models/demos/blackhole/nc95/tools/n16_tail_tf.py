# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N16 follow-up: teacher-forced prefill tails of 9..25 rows (the indexed MoE calls whose path changes with the banked
expert layout, NC95_XBANKED). Per N1 corpus sequence, `--cuts` cuts at p = 32 m + r (r in --tails, inside the
generated part where possible): a fresh state, one forward of the tile-aligned prefix p - r, then one forward of the r
tail rows; the tail rows' device logits are saved (bf16) for tools/n16_tail_analyze.py. Run once per arm:

    NC95_XBANKED=1 .../hwguard.sh 1800 python models/demos/blackhole/nc95/tools/n16_tail_tf.py --out <dir>/b1
"""

import argparse
import json
import os
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R

CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"


def cuts_for(n: int, P: int, k: int, tails, seed: int):
    """k (prefix, tail) pairs with prefix % 32 == 0, tail in tails, prefix + tail <= n - 1 (the last row predicts a
    known token), the prefix at or after the prompt's last full tile when the sequence allows."""
    out = []
    lo = (P // 32) * 32
    for j in range(k):
        r = tails[(seed + j) % len(tails)]
        hi = ((n - 1 - r) // 32) * 32
        if hi < 0:
            continue
        a = lo if hi >= lo else 0
        pre = a + ((hi - a) // 32 * j // max(1, k - 1)) * 32  # k prefixes evenly over [a, hi]
        if (pre, r) not in out:
            out.append((pre, r))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cuts", type=int, default=4)
    ap.add_argument("--tails", type=int, nargs="*", default=[9, 12, 16, 17, 20, 25])
    ap.add_argument("--max-ctx", type=int, default=4096)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    corpus = json.load(open(CORPUS))
    log = {"load_start": load_avg(), "xbanked": os.environ.get("NC95_XBANKED", "default"), "cuts": {}}
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt.model import NC95Device

    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx, load_mtp=False)
        print("loaded", m.load_s, flush=True)
        for i, c in enumerate(corpus):
            toks = c["tokens"]
            res = []
            for pre, r in cuts_for(len(toks), c["prompt_len"], a.cuts, a.tails, i):
                st = m.new_state(mtp=False)
                tb = time.time()
                if pre:
                    ttnn.deallocate(m.forward(toks[:pre], st))
                h = m.forward(toks[pre : pre + r], st)
                lg = m.logits(h).to(torch.bfloat16)
                ttnn.deallocate(h)
                res.append({"pre": pre, "r": r, "logits": lg})
                print(c["id"], pre, r, f"{time.time() - tb:.2f}s", flush=True)
                del st
            torch.save(res, os.path.join(a.out, f"{c['id']}.pt"))
            log["cuts"][c["id"]] = [(x["pre"], x["r"]) for x in res]
    finally:
        R.close_mesh(mesh)
        log["load_end"] = load_avg()
        json.dump(log, open(os.path.join(a.out, "log.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
