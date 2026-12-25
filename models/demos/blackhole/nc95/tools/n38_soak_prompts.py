# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N38 served soak (CPU only, run once): the documents for tools/n38_soak_client.

Real LongBench v2 documents (one per entry, none repeated), cut at a paragraph break to their target (as
n38_target_prompts), followed by a question that asks for a written answer. ``tokens`` is the prompt in the model's chat
template (for /v1/completions); ``doc`` + ``question`` are the same text for /v1/chat/completions (the chats).
``over`` is two documents' ids joined to more than the server's per-stream limit (only ever refused: its text is not
read).

    /data/venvs/nc95-cpu/bin/python -I models/demos/blackhole/nc95/tools/n38_soak_prompts.py --out soak_prompts.json
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))

from models.demos.blackhole.nc95.tools.common import chat_tokens  # noqa: E402
from models.demos.blackhole.nc95.tools.n38_target_prompts import DATA, build, pick  # noqa: E402

ASK = ("Explain in detail what the text above is about: its main points, the people or parties involved, and "
       "anything a careful reader should notice. Write a thorough answer, organised under headings.")
# (id, target tokens, LongBench v2 sub_domain)
DOCS = (
    ("p2k_a", 2048, "Multi-news"), ("p2k_b", 2048, "Legal"), ("p2k_c", 2048, "Governmental"),
    ("p2k_d", 2048, "Academic"),
    ("d8k_a", 8192, "Literary"), ("d8k_b", 8192, "User guide QA"), ("d8k_c", 8192, "Financial"),
    ("d32k_a", 32768, "Academic"), ("d32k_b", 32768, "Governmental"),
    ("d64k_a", 65536, "Literary"), ("d64k_b", 65536, "Governmental"), ("d64k_c", 65536, "Multi-news"),
    ("d100k", 100000, "Legal"),
    ("d120k_a", 122880, "Detective"), ("d120k_b", 122880, "Literary"), ("d120k_c", 122880, "Academic"),
    ("d200k", 200000, "Financial"),
    ("d250k", 250000, "Governmental"),
    ("chatA", 8192, "Legal"), ("chatB", 32768, "Academic"),
)
SHORT = (  # ~100-token prompts (chat template included)
    "In three short paragraphs, explain why the sky is blue and why sunsets are red. Keep it simple enough for a "
    "curious twelve-year-old, and end with one experiment they could do at home with a glass of water and a torch.",
    "Write a short poem of eight lines about a lighthouse keeper on the last night before the light is automated. "
    "Use a regular rhyme scheme and keep the tone quiet rather than sad.",
    "A train leaves at 9:40 and arrives at 13:05, with a 25-minute stop on the way. How long was it moving? Show the "
    "steps of the calculation, then give the answer in hours and minutes.",
    "List five practical tips for keeping a sourdough starter healthy while travelling for two weeks, with one "
    "sentence of reasoning for each tip.",
    "Translate into French and then into German: 'The meeting has been moved to Thursday afternoon because the "
    "projector in the main room is broken.' Then explain one grammatical difference between the two translations.",
    "Write a Python function that returns the longest palindromic substring of a string, explain its time "
    "complexity, and give two test cases with their expected output.",
)
OVER_ROWS = 262_400  # > the 4-stream launch's max_model_len (262,080)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    items = json.load(open(a.data))
    out, used = [], set()
    for pid, target, sub in DOCS:
        it = pick(items, sub, target, used)
        used.add(it["_id"])
        toks, cut, kept = build(it["context"], ASK, target)
        doc = it["context"][:kept] + ("\n\n(The document is cut here.)" if cut else "")
        out.append({"id": pid, "target": target, "subject": sub, "source": f"longbench-v2:{it['_id']}",
                    "cut": cut, "doc": doc, "question": ASK, "tokens": toks})
        print(pid, sub, it["_id"], "tokens", len(toks), "cut" if cut else "whole", flush=True)
    for i, q in enumerate(SHORT):
        toks = chat_tokens(q)
        out.append({"id": f"q{i}", "target": len(toks), "subject": "short", "source": "inline", "cut": False,
                    "doc": "", "question": q, "tokens": toks})
        print(f"q{i} tokens {len(toks)}", flush=True)
    by = {x["id"]: x for x in out}
    over = (by["d250k"]["tokens"] + by["d120k_a"]["tokens"])[:OVER_ROWS]
    out.append({"id": "over", "target": OVER_ROWS, "subject": "over the limit", "source": "d250k + d120k_a ids",
                "cut": True, "doc": "", "question": "", "tokens": over})
    json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    main()
