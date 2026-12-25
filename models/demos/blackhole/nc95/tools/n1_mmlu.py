# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N1 MMLU subset (CPU): raw 5-shot (Hendrycks format, no chat template) letter choice at the "Answer:" position.

The model is a reasoning chat model; a CPU greedy chat run with reasoning traces would cost hours per question
batch, so this is the classic base-model protocol: the predicted answer is the argmax over the four letter tokens
(we also record whether that letter is the full-vocab greedy token). Prompts share a per-subject 5-shot prefix:
the prefix runs once per subject and its state (GDP state + KV) is copied for each question.

    python -I n1_mmlu.py --arm oracle --subset <subset200.json> --dir <out dir>
Arms other than the oracle also report full-vocab KL(oracle || arm) at the answer position and paired agreement.
"""

import argparse
import copy
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from models.demos.blackhole.nc95.reference.model import NC95  # noqa: E402
from models.demos.blackhole.nc95.tools.common import cpu_seconds, load_avg, rss_gb, tokenizer  # noqa: E402
from models.demos.blackhole.nc95.tools.n1_arms import ARMS  # noqa: E402

LETTERS = "ABCD"


def fmt_q(q, with_answer):
    s = q["question"].strip() + "\n" + "".join(f"{L}. {c}\n" for L, c in zip(LETTERS, q["choices"])) + "Answer:"
    return s + (f" {LETTERS[q['answer']]}\n\n" if with_answer else "")


def header(subject):
    return f"The following are multiple choice questions (with answers) about {subject.replace('_', ' ')}.\n\n"


def encode(text, bos):
    return tokenizer().instruct_tokenizer.tokenizer.encode(text, bos=bos, eos=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--subset", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    data = json.load(open(args.subset))
    qs, shots = data["questions"], data["shots"]
    base = encode("Answer:", False)
    letter_ids = []
    for L in LETTERS:
        t = encode(f"Answer: {L}", False)
        assert t[: len(base)] == base and len(t) == len(base) + 1, (L, t, base)
        letter_ids.append(t[-1])

    # per-subject prefix and per-question suffix tokens; check the split tokenises like the whole prompt
    subjects = sorted({q["subject"] for q in qs})
    prefix = {s: encode(header(s) + "".join(fmt_q(x, True) for x in shots[s]), True) for s in subjects}
    items, split_ok = [], 0
    for q in qs:
        full = encode(
            header(q["subject"]) + "".join(fmt_q(x, True) for x in shots[q["subject"]]) + fmt_q(q, False), True
        )
        p = prefix[q["subject"]]
        ok = full[: len(p)] == p
        split_ok += ok
        items.append({"q": q, "suffix": full[len(p) :] if ok else full, "reuse": ok})

    log = {"arm": args.arm, "load_start": load_avg(), "threads": args.threads, "split_ok": split_ok, "n": len(qs)}
    c0, w0 = cpu_seconds(), time.time()
    m = NC95(prec=ARMS[args.arm], load_mtp=False)
    log["load_s"] = time.time() - w0
    # all subject prefixes in one batched pass, then all questions in one batched pass on copied states
    pst = {s: m.new_state() for s in subjects}
    m.forward_multi([(prefix[s], pst[s]) for s in subjects])
    log["prefix_tokens"] = sum(len(prefix[s]) for s in subjects)
    log["prefix_wall_s"] = time.time() - w0
    segs = []
    for it in items:
        st = copy.deepcopy(pst[it["q"]["subject"]]) if it["reuse"] else m.new_state()
        segs.append((it["suffix"], st))
    hs = m.forward_multi(segs)
    log["suffix_tokens"] = sum(len(s) for s, _ in segs)
    h = torch.stack([x[-1] for x in hs]).float()
    lp = F.linear(h, m.head).log_softmax(-1)  # [n, vocab]
    log["wall_s"], log["cpu_s"] = time.time() - w0, cpu_seconds() - c0
    let = lp[:, letter_ids]
    pred = let.argmax(-1)
    ans = torch.tensor([q["answer"] for q in qs])
    res = {
        "pred": pred.tolist(),
        "answer": ans.tolist(),
        "letter_lp": let.tolist(),
        "greedy_is_letter": (lp.argmax(-1) == torch.tensor(letter_ids)[pred]).tolist(),
        "acc": float((pred == ans).float().mean()),
    }
    os.makedirs(args.dir, exist_ok=True)
    ofn = os.path.join(args.dir, "oracle_answer_lp.pt")
    if args.arm == "oracle":
        torch.save(lp, ofn)
    else:
        ref = torch.load(ofn)
        res["kl"] = (ref.exp() * (ref - lp)).sum(-1).tolist()
        oracle = json.load(open(os.path.join(args.dir, "oracle.json")))
        res["agree_with_oracle"] = float((pred == torch.tensor(oracle["pred"])).float().mean())
        res["n_flips"] = int((pred != torch.tensor(oracle["pred"])).sum())
        oc = torch.tensor(oracle["pred"]) == ans
        ac = pred == ans
        res["oracle_right_arm_wrong"] = int((oc & ~ac).sum())
        res["oracle_wrong_arm_right"] = int((~oc & ac).sum())
    log["rss_gb"], log["load_end"] = rss_gb(), load_avg()
    res["log"] = log
    json.dump(res, open(os.path.join(args.dir, f"{args.arm}.json"), "w"), indent=1)
    summ = {
        k: v
        for k, v in res.items()
        if k in ("acc", "agree_with_oracle", "n_flips", "oracle_right_arm_wrong", "oracle_wrong_arm_right")
    }
    summ["greedy_is_letter"] = sum(res["greedy_is_letter"]) / len(qs)
    if "kl" in res:
        summ["kl_mean"] = sum(res["kl"]) / len(qs)
    print(json.dumps(summ), json.dumps(log), flush=True)


if __name__ == "__main__":
    main()
