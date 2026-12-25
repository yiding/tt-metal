# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N5b: CPU oracle final normed hidden [n, 3072] fp32 of one sequence (bench prompts or the N1 corpus), for the
long-context teacher-forced decode check (tools/n5b_tf_decode.py --oracle-h). Same arm as N1's oracle_h.

    /data/venvs/nc95-cpu/bin/python -I models/demos/blackhole/nc95/tools/n5b_oracle_h.py \
        --prompts /data/q38fn-ws/validation/nc95-n4/bench_prompts.json --seq ctx8k --out ctx8k_h.pt
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))

import torch  # noqa: E402

from models.demos.blackhole.nc95.reference.model import NC95  # noqa: E402
from models.demos.blackhole.nc95.tools.common import load_avg  # noqa: E402
from models.demos.blackhole.nc95.tools.n1_arms import ARMS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="/data/q38fn-ws/validation/nc95-n0/n1/corpus.json")
    ap.add_argument("--seq", required=True)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    toks = next(c for c in json.load(open(a.prompts)) if c["id"] == a.seq)["tokens"]
    t0, l0 = time.time(), load_avg()
    m = NC95(prec=ARMS["oracle"], load_mtp=False)
    h = m.forward_multi([(toks, m.new_state())])[0]
    torch.save(h.float().clone(), a.out)
    print("done", a.seq, len(toks), tuple(h.shape), f"{time.time() - t0:.0f}s", "load", l0, "->", load_avg(), flush=True)


if __name__ == "__main__":
    main()
