# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N35 stage 5 client: multi-turn conversations against a running `nc95_vllm_serve.sh serve` (stdlib only).

Each conversation starts from a bench prompt (--convs ids); every turn sends the whole history as token ids (vLLM's
prefix caching is off; reuse is the model's, NC95_VLLM_PREFIX_CACHE), streams up to --max-new tokens, then appends
the returned ids (EOS included) and --user-tokens tokens of "user" text (slices of the --user-from prompt) for the
next turn. With --concurrency 2 the conversations' turns run two at a time (each conversation on its own lane when
the server's lane choice works). Per turn: prompt length, TTFT, tokens, the server's prefill line (lane, prefill
seconds, prefix {mode, start, drafter}) matched by seed (--server-log).

--compare OTHER.json (the same conversations against another server, e.g. NC95_VLLM_PREFIX_CACHE=0): per turn
TTFT ratio, and for greedy runs whether the ids are identical (strict / cold must be; a continuation off the seg grid
is statistical) or where they first differ.

    python tools/n35_turns.py --url http://127.0.0.1:8251 --prompts .../bench_prompts.json --out turns.json \
        --convs ctx8k ctx32k --turns 4 --server-log serve.log [--greedy] [--concurrency 2] [--compare cold.json]
"""

import argparse
import json
import re
import statistics
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from n35_serve_gate import completion, log_lines, seed_for  # noqa: E402

PREFILL = re.compile(r"nc95 prefill: lane (\d+) slot \d+, (\d+) tokens, .*?, seed (\S+), ([0-9.]+) s, prefix (.*)$")


def server_prefills(path, since):
    """{seed: (lane, tokens, prefill_s, prefix text)} from the server log after line `since`"""
    out = {}
    for ln in log_lines(path)[since:]:
        m = PREFILL.search(ln.rstrip())
        if m and m.group(3) != "None":
            out[int(m.group(3))] = (int(m.group(1)), int(m.group(2)), float(m.group(4)), m.group(5))
    return out


def first_diff(a, b):
    for j, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return j
    return None if len(a) == len(b) else min(len(a), len(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8251")
    ap.add_argument("--model", default="nc95")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--convs", nargs="*", default=["ctx8k", "ctx32k"])
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--user-tokens", type=int, default=300)
    ap.add_argument("--user-from", default="ctx32k")
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--server-log")
    ap.add_argument("--compare", help="another run's JSON (same args): TTFT ratio per turn, greedy ids identity")
    a = ap.parse_args()

    P = {p["id"]: p for p in json.load(open(a.prompts))}
    src = P[a.user_from]["tokens"][1:]  # without BOS
    hist = {c: list(P[c]["tokens"]) for c in a.convs}
    turns = {c: [] for c in a.convs}
    lock = threading.Lock()
    ok = True

    def one(c, k):
        seed = seed_for(a.seed, f"{c}.t{k}", 0)
        r = completion(a.url, a.model, {"tokens": hist[c]}, a.max_new, 0.0 if a.greedy else 1.0,
                       seed=None if a.greedy else seed, stream=True)
        return c, k, seed, r

    groups = [a.convs[j : j + a.concurrency] for j in range(0, len(a.convs), a.concurrency)]
    for k in range(a.turns):
        for grp in groups:
            since = len(log_lines(a.server_log))
            res = [None] * len(grp)
            th = [threading.Thread(target=lambda i=i, c=c: res.__setitem__(i, one(c, k))) for i, c in enumerate(grp)]
            for t in th:
                t.start()
            for t in th:
                t.join()
            pre = server_prefills(a.server_log, since)
            for c, k_, seed, r in res:
                P_len = len(hist[c])
                rec = {"turn": k_, "prompt_len": P_len}
                if "error" in r:
                    rec["error"] = r["error"]
                    ok = False
                else:
                    ids = list(r.get("ids") or [])
                    rec.update({"ttft_s": r.get("ttft_s"), "tokens": len(ids), "decode_tok_s": r.get("decode_tok_s"),
                                "ids": ids})
                    s = pre.get(seed) if not a.greedy else None
                    if s is None and a.greedy:  # greedy requests carry no seed: match the prefill line by length
                        s = next((v for v in pre.values() if v[1] == P_len), None)
                        if s is None:
                            for ln in log_lines(a.server_log)[since:]:
                                m = PREFILL.search(ln.rstrip())
                                if m and int(m.group(2)) == P_len:
                                    s = (int(m.group(1)), P_len, float(m.group(4)), m.group(5))
                    if s is not None:
                        rec.update({"lane": s[0], "prefill_s": s[2], "prefix": s[3]})
                    user = [src[(P_len * 7 + j) % len(src)] for j in range(a.user_tokens)]
                    with lock:
                        hist[c] = hist[c] + ids + user
                turns[c].append(rec)
                print("turn", c, {k2: v for k2, v in rec.items() if k2 != "ids"}, flush=True)

    out = {"args": vars(a), "turns": turns}
    summ = {}
    for c in a.convs:
        follow = [t["ttft_s"] for t in turns[c][1:] if t.get("ttft_s") is not None]
        summ[c] = {"first_ttft_s": turns[c][0].get("ttft_s"),
                   "follow_ttft_median_s": statistics.median(follow) if follow else None,
                   "prefix": [t.get("prefix") for t in turns[c]], "lanes": [t.get("lane") for t in turns[c]]}
    if a.compare:
        other = json.load(open(a.compare))["turns"]
        for c in a.convs:
            cmp_ = []
            for t, u in zip(turns[c], other.get(c, [])):
                e = {"turn": t["turn"]}
                if t.get("ttft_s") and u.get("ttft_s"):
                    e["ttft_ratio"] = round(t["ttft_s"] / u["ttft_s"], 3)
                if a.greedy and "ids" in t and "ids" in u:
                    e["ids_identical"] = t["ids"] == u["ids"] and t["prompt_len"] == u["prompt_len"]
                    e["first_diff"] = first_diff(t["ids"], u["ids"])
                cmp_.append(e)
            summ[c]["compare"] = cmp_
    out["summary"] = summ
    json.dump(out, open(a.out, "w"), indent=1)
    for c in a.convs:
        print("summary", c, summ[c], flush=True)
    print("N35 turns", "OK" if ok else "ERROR", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
