# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N5b: capture the oracle's indexer inputs (qi, wts of the last rows, the whole IK cache) at every DSA layer of a
teacher-forced sequence (CPU only), for the selection-precision study of the fused indexer top-k.

    /data/venvs/nc95-cpu/bin/python -I models/demos/blackhole/nc95/tools/n5b_cpu_capture.py --seq long --out x.pt
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))

import torch  # noqa: E402

from models.demos.blackhole.nc95.reference import model as M  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/data/q38fn-ws/validation/nc95-n0/n1/corpus.json")
    ap.add_argument("--prompts", default=None, help="bench prompts json instead of the corpus")
    ap.add_argument("--seq", default="long")
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    src = a.prompts or a.corpus
    toks = next(c for c in json.load(open(src)) if c["id"] == a.seq)["tokens"]
    m = M.NC95(load_mtp=False)
    cap = []
    orig = M.NC95.attend

    def attend(self, q, qi, wts, K, V, IK, allowed):
        n = a.rows
        cap.append({"qi": qi[-n:].clone(), "wts": wts[-n:].clone(), "ik": IK.clone(), "pos": torch.arange(IK.shape[0] - n, IK.shape[0])})
        return orig(self, q, qi, wts, K, V, IK, allowed)

    M.NC95.attend = attend
    t0 = time.time()
    m.forward(toks, m.new_state())
    torch.save({"seq": a.seq, "T": len(toks), "layers": cap}, a.out)
    print("done", len(toks), "tokens", len(cap), "layers", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
