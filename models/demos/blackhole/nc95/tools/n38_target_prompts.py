# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N38 target run (CPU only, run once): four chat prompts at ~8k / 32k / 120k / 250k tokens for tools/n38_target_run.

Each prompt is one real LongBench v2 document (a different subject per lane: no repeated or scrambled text) followed
by an open question that asks for a long written answer (600+ tokens), in the model's chat template
(common.chat_tokens). A document longer than its target is cut at the last paragraph break that fits (a prefix of the
real text, said in the prompt); a shorter one is taken whole.

    /data/venvs/nc95-cpu/bin/python -I models/demos/blackhole/nc95/tools/n38_target_prompts.py --out prompts.json
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))

from models.demos.blackhole.nc95.tools.common import chat_tokens  # noqa: E402

DATA = "/data/q38fn-ws/validation/q4a3b-p2/data/longbench-v2/data.json"

# (id, target tokens, LongBench v2 sub_domain, the question after the document)
PLAN = (
    ("t8k", 8192, "Legal",
     "The text above is the beginning of a legal document. Explain in detail what it establishes: the parties, their "
     "rights and obligations, the conditions and exceptions, and anything a careful reader should watch for. Write a "
     "thorough answer of at least 800 words, organised under headings."),
    ("t32k", 32768, "Academic",
     "Above is an academic paper. Write a detailed review of it: the problem, the method, the evidence offered, how "
     "convincing that evidence is, its limitations, and what follow-up work you would propose. Write at least 800 "
     "words."),
    ("t120k", 122880, "Detective",
     "Above is a detective story. Retell the plot in detail in your own words, describe the main characters and their "
     "motives, and explain how the mystery is solved and which clues pointed to the solution. Write at least 800 "
     "words."),
    ("t250k", 250000, "Financial",
     "Above is a set of financial documents. Write a detailed analyst's report on them: the business, its results and "
     "how they changed, the main risks the documents disclose, and what an investor should watch next. Write at least "
     "800 words."),
)


def build(doc: str, question: str, target: int, encode=chat_tokens):
    """the prompt for `doc` + `question` at most `target` tokens: the whole document if it fits, else its longest
    prefix that ends at a paragraph break (else a line or sentence end; binary search over the breaks). Returns (tokens, cut, kept_chars)."""
    whole = encode(f"{doc}\n\n{question}")
    if len(whole) <= target:
        return whole, False, len(doc)
    breaks = []
    for sep in ("\n\n", "\n", ". "):  # paragraphs; else lines; else sentences
        breaks = [i + (1 if sep == ". " else 0) for i in range(len(doc)) if doc.startswith(sep, i)]
        if len(breaks) >= 64:
            break
    lo, hi, best = 0, len(breaks) - 1, None
    while lo <= hi:
        mid = (lo + hi) // 2
        part = doc[: breaks[mid]]
        toks = encode(f"{part}\n\n(The document is cut here.)\n\n{question}")
        if len(toks) <= target:
            best, lo = (toks, breaks[mid]), mid + 1
        else:
            hi = mid - 1
    if best is None:
        raise ValueError(f"no paragraph prefix fits {target} tokens")
    return best[0], True, best[1]


def pick(items, sub_domain: str, target: int, avoid=(), count=lambda text: len(chat_tokens(text))):
    """the item of `sub_domain` with the shortest document of at least `target` tokens (so a cut keeps most of it),
    else the longest there is"""
    cands = sorted((x for x in items if x["sub_domain"] == sub_domain and x["_id"] not in avoid),
                   key=lambda x: len(x["context"]))
    if not cands:
        raise ValueError(f"no LongBench v2 item of sub_domain {sub_domain!r}")
    for x in cands:
        if len(x["context"]) >= 2 * target and count(x["context"]) >= target:
            return x
    return cands[-1]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    items = json.load(open(a.data))
    out, used = [], set()
    for pid, target, sub, question in PLAN:
        it = pick(items, sub, target, used)
        used.add(it["_id"])
        toks, cut, kept = build(it["context"], question, target)
        out.append({"id": pid, "target": target, "subject": sub, "source": f"longbench-v2:{it['_id']}",
                    "doc_chars": len(it["context"]), "kept_chars": kept, "cut": cut, "question": question,
                    "tokens": toks})
        print(pid, sub, it["_id"], "tokens", len(toks), "cut" if cut else "whole", flush=True)
    json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    main()
