# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N38 served soak (CPU only, run once): the documents for tools/n38_soak_client.

Real LongBench v2 documents (one per entry, none repeated), cut at a paragraph break to their target (as
n38_target_prompts), followed by a question that asks for a written answer. ``tokens`` is the prompt in the model's chat
template (for /v1/completions); ``doc`` + ``question`` are the same text for /v1/chat/completions (the chats).
``over`` is two documents' ids joined to more than the server's per-stream limit (only ever refused: its text is not
read). Every other prompt carries a code word (``code``, from its id) that its reply must use: the soak client checks
it, so two requests' replies swapped between streams fail even without an error. ``d32k_a_q2`` is d32k_a's document
with another question: it must reuse the document's grid points (prefix cache) when d32k_a ran first. ``share`` (~3k
tokens) and ``share_ext`` (share's exact tokens, then a second user message without BOS): sent after share alone,
share_ext must restore share's "prompt" point (a non-cold prefill starting at len(share)); its reply may also carry
share's code word (``code_ok``).

    /data/venvs/nc95-cpu/bin/python -I models/demos/blackhole/nc95/tools/n38_soak_prompts.py --out soak_prompts.json
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))

from models.demos.blackhole.nc95.tools.common import chat_tokens  # noqa: E402
from models.demos.blackhole.nc95.tools.n38_soak_client import code_word  # noqa: E402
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
SHARE = ("share", 3072, "Multi-news")
BRANCH = ("brs", 3072, "Legal")  # run 3: a shared text sent alone, then three branches at once
BRANCH_ASKS = ("Now a second question about the same text: who is the most important party in it, and why? Answer in "
               "three sentences.",
               "Now a second question about the same text: list three dates or numbers it mentions and what each refers "
               "to.",
               "Now a second question about the same text: what is the most likely next step after the events it "
               "describes? Answer in three sentences.")
BUSY = ("bsy", 6144, "Multi-news")  # run 4: a long reply on it while two branches copy it out of its lane
BUSY_ASKS = ("Now a second question about the same text: name the two people or organisations it mentions most, and "
             "say in one sentence each what they did.",
             "Now a second question about the same text: in exactly three short bullet points, what should a reader "
             "remember from it?")
SHARE_ASK = "Now a second question about the same text: in four sentences, what is its single most important point?"
OVER_ROWS = 262_400  # > the 4-stream launch's max_model_len (262,080)
ASK2 = ("List the five most important facts or claims in the text above, one line each, and say for each how well the "
        "text supports it.")
def with_code(question: str, code: str) -> str:
    return f"{question}\n\nBegin your answer with the code word {code} on its own line."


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
        code = code_word(pid)
        q = with_code(ASK, code)
        toks, cut, kept = build(it["context"], q, target)
        doc = it["context"][:kept] + ("\n\n(The document is cut here.)" if cut else "")
        out.append({"id": pid, "target": target, "subject": sub, "source": f"longbench-v2:{it['_id']}",
                    "cut": cut, "doc": doc, "question": q, "code": code, "tokens": toks})
        print(pid, sub, it["_id"], "tokens", len(toks), "cut" if cut else "whole", code, flush=True)
        if pid == "d32k_a":  # the same document (the same cut), another question: the grid points are shared
            code2 = code_word("d32k_a_q2")
            q2 = with_code(ASK2, code2)
            toks2 = chat_tokens(f"{doc}\n\n{q2}")
            out.append({"id": "d32k_a_q2", "target": target, "subject": sub, "source": f"longbench-v2:{it['_id']}",
                        "cut": cut, "doc": doc, "question": q2, "code": code2, "tokens": toks2})
            common = next((i for i, (x, y) in enumerate(zip(toks, toks2)) if x != y), min(len(toks), len(toks2)))
            print("d32k_a_q2 tokens", len(toks2), "common prefix with d32k_a", common, code2, flush=True)
    pid, target, sub = SHARE
    it = pick(items, sub, target, used)
    used.add(it["_id"])
    code = code_word(pid)
    q = with_code(ASK, code)
    toks, cut, kept = build(it["context"], q, target)
    doc = it["context"][:kept] + ("\n\n(The document is cut here.)" if cut else "")
    out.append({"id": pid, "target": target, "subject": sub, "source": f"longbench-v2:{it['_id']}",
                "cut": cut, "doc": doc, "question": q, "code": code, "tokens": toks})
    code2 = code_word("share_ext")
    q2 = SHARE_ASK.rstrip() + f" Ignore the earlier code word; begin your answer with the code word {code2} on its " \
        "own line."
    more = chat_tokens(q2)
    assert more[0] == toks[0], "chat_tokens starts with BOS"
    ext = toks + more[1:]
    out.append({"id": "share_ext", "target": len(ext), "subject": sub, "source": "share + a second user message",
                "cut": cut, "doc": "", "question": q2, "code": code2, "code_ok": [code], "tokens": ext,
                "restore_at": len(toks)})
    print("share tokens", len(toks), "share_ext tokens", len(ext), "restore at", len(toks), code, code2, flush=True)
    pid, target, sub = BRANCH
    it = pick(items, sub, target, used)
    used.add(it["_id"])
    code = code_word(pid)
    toks, cut, kept = build(it["context"], with_code(ASK, code), target)
    out.append({"id": pid, "target": target, "subject": sub, "source": f"longbench-v2:{it['_id']}", "cut": cut,
                "doc": it["context"][:kept] + ("\n\n(The document is cut here.)" if cut else ""),
                "question": with_code(ASK, code), "code": code, "tokens": toks})
    for j, ask in enumerate(BRANCH_ASKS):
        bid = f"brs_b{j + 1}"
        c2 = code_word(bid)
        q2 = ask + f" Ignore the earlier code word; begin your answer with the code word {c2} on its own line."
        more = chat_tokens(q2)
        assert more[0] == toks[0], "chat_tokens starts with BOS"
        out.append({"id": bid, "target": len(toks) + len(more) - 1, "subject": sub, "source": "brs + a second user message",
                    "cut": cut, "doc": "", "question": q2, "code": c2, "code_ok": [code], "tokens": toks + more[1:],
                    "restore_at": len(toks)})
    print("brs tokens", len(toks), "branches", [len(x["tokens"]) for x in out[-3:]], flush=True)
    pid, target, sub = BUSY
    it = pick(items, sub, target, used)
    used.add(it["_id"])
    code = code_word(pid)
    toks, cut, kept = build(it["context"], with_code(ASK, code), target)
    out.append({"id": pid, "target": target, "subject": sub, "source": f"longbench-v2:{it['_id']}", "cut": cut,
                "doc": it["context"][:kept] + ("\n\n(The document is cut here.)" if cut else ""),
                "question": with_code(ASK, code), "code": code, "tokens": toks})
    for j, ask in enumerate(BUSY_ASKS):
        bid = f"bsy_b{j + 1}"
        c2 = code_word(bid)
        q2 = ask + f" Ignore the earlier code word; begin your answer with the code word {c2} on its own line."
        more = chat_tokens(q2)
        assert more[0] == toks[0], "chat_tokens starts with BOS"
        out.append({"id": bid, "target": len(toks) + len(more) - 1, "subject": sub, "source": "bsy + a second user message",
                    "cut": cut, "doc": "", "question": q2, "code": c2, "code_ok": [code], "tokens": toks + more[1:],
                    "restore_at": len(toks)})
    lens = [len(x["tokens"]) for x in out[-2:]]
    assert len(set(lens)) == 2, ("the busy branches must differ in length (prefill lines are matched by it)", lens)
    print("bsy tokens", len(toks), "branches", lens, flush=True)
    for i, q in enumerate(SHORT):
        code = code_word(f"q{i}")
        qq = with_code(q, code)
        toks = chat_tokens(qq)
        out.append({"id": f"q{i}", "target": len(toks), "subject": "short", "source": "inline", "cut": False,
                    "doc": "", "question": qq, "code": code, "tokens": toks})
        print(f"q{i} tokens {len(toks)} {code}", flush=True)
    by = {x["id"]: x for x in out}
    over = (by["d250k"]["tokens"] + by["d120k_a"]["tokens"])[:OVER_ROWS]
    out.append({"id": "over", "target": OVER_ROWS, "subject": "over the limit", "source": "d250k + d120k_a ids",
                "cut": True, "doc": "", "question": "", "tokens": over})
    codes = [x["code"] for x in out if x.get("code")]
    assert len(codes) == len(set(codes)), "code words repeat"
    json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    main()
