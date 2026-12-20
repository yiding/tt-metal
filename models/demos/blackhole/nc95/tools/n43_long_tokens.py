# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N43 (CPU only, run once): a natural-text token sequence of N tokens for teacher-forced decode at depth (262k TF:
no oracle hidden exists there, tools/n43_tf_decode compares the attention arms). BOS + tt-metal tech_reports /
docs markdown and model sources (sorted, deterministic), cut at N.

    /data/venvs/nc95-cpu/bin/python -I models/demos/blackhole/nc95/tools/n43_long_tokens.py --n 262144 --out t.json
"""

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))

from models.demos.blackhole.nc95.tools.common import tokenizer  # noqa: E402

TM = "/data/tt-metal"
PATS = ["tech_reports/**/*.md", "docs/source/**/*.rst", "models/demos/deepseek_v3/**/*.py", "ttnn/cpp/ttnn/operations/transformer/**/*.cpp"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=262144)
    ap.add_argument("--id", default="ctx262k")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tok = tokenizer().instruct_tokenizer.tokenizer
    ids = [tok.bos_id]
    for pat in PATS:
        for f in sorted(glob.glob(os.path.join(TM, pat), recursive=True)):
            ids += tok.encode(f"### {os.path.relpath(f, TM)}\n{open(f, errors='replace').read()}\n", bos=False, eos=False)
            if len(ids) >= a.n:
                break
        if len(ids) >= a.n:
            break
    assert len(ids) >= a.n, len(ids)
    json.dump([{"id": a.id, "tokens": ids[: a.n]}], open(a.out, "w"))
    print(a.id, a.n)


if __name__ == "__main__":
    main()
