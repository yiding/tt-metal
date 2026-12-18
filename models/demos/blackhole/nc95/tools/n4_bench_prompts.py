# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Build the fixed N4 benchmark prompt set (CPU only; run once, the JSON is the benchmark input).

- capital / math / code / long: the N0 smoke prompts as tokenised in the N1 corpus (long = 3416 tokens), with the
  oracle's generation length as max_new;
- ctx32k / ctx8k / ctx1k: chat prompts whose user turn is the sorted tech_reports/LLMs + TT-Fabric markdown of the
  pinned tt-metal tree, cut to the token budget, then a fixed question; max_new 256.

    /data/venvs/nc95-cpu/bin/python -I models/demos/blackhole/nc95/tools/n4_bench_prompts.py --out prompts.json
"""

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))

from models.demos.blackhole.nc95.tools.common import chat_tokens, tokenizer  # noqa: E402

CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"
DOCS = ["/data/tt-metal/tech_reports/LLMs", "/data/tt-metal/tech_reports/TT-Fabric", "/data/tt-metal/tech_reports/memory"]
QUESTION = "\n\nQuestion: summarise the three most important points of the documents above in five sentences."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = []
    for c in json.load(open(CORPUS)):
        if c["id"] in ("capital", "math", "code", "long"):
            out.append({"id": c["id"], "tokens": c["tokens"][: c["prompt_len"]], "max_new": len(c["tokens"]) - c["prompt_len"],
                        "oracle_gen": c["tokens"][c["prompt_len"] :]})
    files = sorted(f for d in DOCS for f in glob.glob(os.path.join(d, "**/*.md"), recursive=True))
    text = "\n\n".join(open(f, errors="replace").read() for f in files)
    tok = tokenizer().instruct_tokenizer.tokenizer
    doc = tok.encode(text, bos=False, eos=False)
    for name, n in (("ctx1k", 1024), ("ctx8k", 8192), ("ctx32k", 32768)):
        lo, hi = 0, len(doc)
        base = len(chat_tokens("x" + QUESTION)) - 1
        body = tok.decode(doc[: n - base - 16])
        t = chat_tokens(body + QUESTION)
        out.append({"id": name, "tokens": t, "max_new": 256, "source": files})
        print(name, len(t), flush=True)
    assert len(doc) > 33000, len(doc)
    json.dump(out, open(a.out, "w"))
    print([(o["id"], len(o["tokens"]), o["max_new"]) for o in out])


if __name__ == "__main__":
    main()
