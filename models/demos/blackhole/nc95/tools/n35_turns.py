# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N35 stage 5 client: multi-turn conversations against a running `nc95_vllm_serve.sh serve` (stdlib only).

Each conversation starts from a bench prompt (--convs ids); every turn sends the whole history as token ids (vLLM's
prefix caching is off; reuse is the model's, NC95_VLLM_PREFIX_CACHE), streams up to --max-new tokens, then appends
the returned ids (EOS included) and --user-tokens tokens of "user" text (slices of the --user-from prompt) for the
next turn. With --concurrency 2 the conversations' turns run two at a time (each conversation on its own lane when
the server's lane choice works). Per turn: prompt length, TTFT, tokens, the server's prefill line (lane, prefill
seconds, prefix {mode, start, drafter}) matched by seed (--server-log).

--api chat (a server launched with NC95_VLLM_PARSERS=0: no grammar on chat requests): the conversations are chat
messages instead of token ids. Turn 1 is a document of --chat-chars characters from the --convs prompt's "source"
files (ctx8k / ctx32k), later turns ask a fixed follow-up; the assistant's content (thinking text included: no
reasoning parser) goes back into the history as text, so the template re-renders it and the next prompt's ids diverge
from the lane's state at the start of the reply. The prompt ids come back with return_token_ids.

Cache check (--cache, default the server's NC95_VLLM_PREFIX_CACHE; --seg 8192): per turn the least start the cache
must find (expected_start: grid points inside earlier prefilled ranges, and with cache 1 earlier prompt ends, from the
actual ids of every earlier request of this run) against the prefill line's start. FAIL if a turn with an expected
start > 0 prefilled from 0, or (completions, cache 1) a turn that follows its conversation's previous turn on the same
lane with no request in between did not continue the lane's own state (mode "own"). Also FAIL on any hand-back
failure in the server log during the run (tools/nc95_vllm.py release catches them; the lane's points are dropped).

--follow-after N (with --concurrency): in each group the later conversations' requests are sent once the first one's
reply has streamed N tokens (a prompt that loads while another stream decodes; tokens, not seconds, so the overlap
does not depend on the machine's load); with it, or --times, each turn records t_send (seconds since the run's start)
and arrivals [[seconds since the request, tokens], ...] per streamed chunk.

--compare OTHER.json (the same conversations against another server, e.g. NC95_VLLM_PREFIX_CACHE=0): per turn
TTFT ratio, and for greedy runs whether the ids are identical (strict / cold must be; a continuation off the seg grid
is statistical) or where they first differ.

    python tools/n35_turns.py --url http://127.0.0.1:8251 --prompts .../bench_prompts.json --out turns.json \
        --convs ctx8k ctx32k --turns 4 --server-log serve.log [--greedy] [--concurrency 2] [--compare cold.json]
"""

import argparse
import ast
import json
import os
import re
import statistics
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from n35_serve_gate import chunk_tokens, completion, hand_back_errors, log_lines, post, seed_for  # noqa: E402

# the core's line (tools/nc95_vllm_core.py prefill_forward): "... prefix {dict}" or "prefix None", and after a chunked
# prompt ", N chunks" (N54 run 5, 12-25: `prefix (.*)$` took "{...}, 13 chunks" whole, parse_prefix gave {} and every
# chunked turn read as "no prefill line matched")
PREFILL = re.compile(r"nc95 prefill: lane (\d+) slot \d+, (\d+) tokens, .*?, seed (\S+), ([0-9.]+) s, "
                     r"prefix (None|\{.*\})(?:, (\d+) chunks)?$")


def server_prefills(path, since):
    """{seed: (lane, tokens, prefill_s, prefix text, chunks or None)} from the server log after line `since`"""
    out = {}
    for ln in log_lines(path)[since:]:
        m = PREFILL.search(ln.rstrip())
        if m and m.group(3) != "None":
            out[int(m.group(3))] = prefill_tuple(m)
    return out


def prefill_tuple(m):
    """(lane, tokens, prefill_s, prefix text, chunks or None: None = a whole prompt) of a PREFILL match"""
    return int(m.group(1)), int(m.group(2)), float(m.group(4)), m.group(5), (int(m.group(6)) if m.group(6) else None)


def lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def expected_start(cache, seg, earlier, cur, lane=None):
    """the least start PrefixCache must find for prompt ids `cur` on `lane`, given the run's earlier requests in order,
    each {"ids": prompt ids, "start": prefill start, "lane": lane, "mode": prefix mode}: grid points h = k*seg the
    earlier prefills passed (start <= h < P, saved in both modes; strict also needs the drafter token cur[h] = p[h],
    true for h < lcp), and with cache 1 the prompt points h = P (prompt-end saves). Points crossed while decoding are
    not saved, so they do not count. A point is reachable from `lane` when it was saved on that lane, or its lane later
    spilled its points (a later cold / host prefill there), as tt/prefix_store.HostStore._reachable. cache "0": 0."""
    if str(cache) == "0":
        return 0
    best = 0
    for j, e in enumerate(earlier):
        if lane is not None and e.get("lane") is not None and e["lane"] != lane:
            if not any(f.get("lane") == e["lane"] and f.get("mode") in ("cold", "host") for f in earlier[j + 1:]):
                continue
        p, start = e["ids"], e.get("start") or 0
        c = lcp(p, cur)
        top = min(c, len(p), len(cur) - 1) - 1  # h <= top: inside the shared prefix, a token of cur pending
        if top >= seg:
            h = (top // seg) * seg
            if h >= start:
                best = max(best, h)
            elif start % seg == 0 and 0 < start <= top:  # the restored grid point itself
                best = max(best, start)
        if str(cache) == "1" and c >= len(p) and len(cur) > len(p):
            best = max(best, len(p))
    return best


def parse_prefix(text):
    """the prefix dict of a prefill line's prefix text ({} for None or unparseable); a trailing ", N chunks" (a line
    text kept whole by an older version of this tool) is dropped first"""
    if not text:
        return {}
    text = re.sub(r", \d+ chunks$", "", text.strip())
    try:
        d = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return {}
    return d if isinstance(d, dict) else {}


def check_turn(cache, api, rec, prev, between):
    """the turn's cache verdict: None (ok) or the reason it fails. prev: this conversation's previous turn record (or
    None); between: requests on rec's lane after prev and before rec"""
    pf = rec.get("prefix_d") or {}
    start = pf.get("start")
    if start is None:
        return "no prefill line matched (start unknown)"
    if rec.get("expected_start", 0) > 0 and start == 0:
        return f"prefilled from 0, expected a start >= {rec['expected_start']}"
    if start < (rec.get("expected_start") or 0):
        # N35 (post3 O1 chat: lane-mode prefills dropped the other conversation's deeper points; passed as start > 0).
        # The only legitimate cause is a point evicted from a full host store (the server's prefix cache stats line).
        return (f"prefilled from {start} (mode {pf.get('mode')}), expected a start >= {rec['expected_start']} "
                f"(a missed point; legitimate only if the host store evicted it)")
    if (api == "completions" and str(cache) == "1" and prev is not None and prev.get("lane") == rec.get("lane")
            and not between and pf.get("mode") != "own"):
        return f"did not continue its lane's own state (mode {pf.get('mode')}, start {start})"
    return None


CHAT_FOLLOW = ["Summarize the part above you found most important in three sentences.",
               "Which numbers or limits are mentioned? List them briefly.",
               "Now explain one of them to a new engineer in one paragraph.",
               "Give a one-line title for this conversation."]


def chat_turn(url, model, msgs, max_new, temperature, seed, fields=None):
    body = {"model": model, "messages": msgs, "max_tokens": max_new, "temperature": temperature, "top_p": 1.0,
            "stream": True, "return_token_ids": True}
    body.update(fields or {})
    if seed is not None:
        body["seed"] = seed
    r = post(url + "/v1/chat/completions", body, stream=True)
    if "error" in r:
        return r
    ids, pids, text, t_first, t_last = [], None, [], None, None
    for t, c in r["events"]:
        if pids is None and c.get("prompt_token_ids"):
            pids = list(c["prompt_token_ids"])
        if not c.get("choices"):
            continue
        ch = c["choices"][0]
        got = ch.get("token_ids") or []
        d = ch.get("delta", {})
        if got or d.get("content"):
            t_first = t if t_first is None else t_first
            t_last = t
        ids += got
        text.append(d.get("content") or "")
    out = {"ids": ids, "prompt_ids": pids, "content": "".join(text), "ttft_s": t_first, "wall_s": r["_wall"]}
    if t_first is not None and t_last > t_first and len(ids) > 1:
        out["decode_tok_s"] = (len(ids) - 1) / (t_last - t_first)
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
    ap.add_argument("--user-from", help="the prompt id whose tokens make the user text (default: ctx32k when the "
                    "--prompts file has it, else the first --convs prompt)")
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--server-log")
    ap.add_argument("--compare", help="another run's JSON (same args): TTFT ratio per turn, greedy ids identity")
    ap.add_argument("--api", choices=["completions", "chat"], default="completions")
    ap.add_argument("--chat-chars", type=int, nargs="*", default=[36000, 130000],
                    help="--api chat: turn-1 document characters per conversation (in --convs order)")
    ap.add_argument("--cache", choices=["strict", "1", "0"], default=os.environ.get("NC95_VLLM_PREFIX_CACHE"),
                    help="the server's prefix cache mode (default: NC95_VLLM_PREFIX_CACHE)")
    ap.add_argument("--seg", type=int, default=8192)
    ap.add_argument("--follow-after", type=int, default=0, metavar="N",
                    help="with --concurrency: in each group, the later conversations' requests start once the first "
                         "one's reply has streamed N tokens (N54 s5c: a prompt that loads while another stream "
                         "decodes; tokens, not seconds, so the overlap does not depend on the load). Implies --times")
    ap.add_argument("--times", action="store_true",
                    help="per turn: t_send (seconds since the run's start) and arrivals [[s since the request, tokens]]")
    ap.add_argument("--fields", nargs="*", default=[], metavar="CONV=JSON",
                    help="extra request fields for one conversation's requests, e.g. ctx8k='{\"logprobs\": 1}' "
                         "(logprobs / penalties decode on plain steps on an MTP server)")
    a = ap.parse_args()
    fields = {}
    for f in a.fields:
        c, _, js = f.partition("=")
        fields[c] = json.loads(js)
        if c not in a.convs:
            ap.error(f"--fields {c}: not in --convs")
    if a.follow_after and a.concurrency < 2:
        ap.error("--follow-after needs --concurrency >= 2 (a group to follow in)")
    if a.follow_after and a.api != "completions":
        ap.error("--follow-after: completions only")
    times = bool(a.times or a.follow_after)
    if a.cache is None:
        ap.error("--cache (or NC95_VLLM_PREFIX_CACHE) is required: the cache check needs the server's mode")
    if a.cache != "0" and not a.server_log:
        ap.error("--server-log is required for the cache check (prefill starts) unless --cache 0")

    P = {p["id"]: p for p in json.load(open(a.prompts))}
    # N54 run 5 (12-25): the default ctx32k is not in prompts_s5.json, a KeyError before any request was sent
    for c in a.convs:
        if c not in P:
            ap.error(f"--convs {c}: not in --prompts {a.prompts}")
    if a.user_from is None:
        a.user_from = "ctx32k" if "ctx32k" in P else a.convs[0]
    elif a.user_from not in P:
        ap.error(f"--user-from {a.user_from}: not in --prompts {a.prompts}")
    src = P[a.user_from]["tokens"][1:]  # without BOS
    hist = {c: list(P[c]["tokens"]) for c in a.convs}
    msgs = {}
    if a.api == "chat":
        for j, c in enumerate(a.convs):
            doc = "\n\n".join(open(f, errors="replace").read() for f in P[c]["source"])
            n = a.chat_chars[min(j, len(a.chat_chars) - 1)]
            if P[c].get("chat_question"):  # the document first, then this conversation's own question (two chats
                # on one document share the document's rows)
                msgs[c] = [{"role": "user", "content": doc[:n] + "\n\n" + P[c]["chat_question"]}]
            else:
                msgs[c] = [{"role": "user", "content": "Read this document, then answer briefly: what is it about?\n\n"
                            + doc[:n]}]
    turns = {c: [] for c in a.convs}
    lock = threading.Lock()
    ok = True
    ledger = []  # every finished request in order: {"ids", "start", "lane", "mode", "conv", "turn"}
    since_run = len(log_lines(a.server_log))
    t_run = time.perf_counter()

    def one(c, k, lead=None, follow=None):
        """lead: (event, [tokens]) this request sets once it has streamed --follow-after tokens; follow: the event
        this request waits for before it is sent"""
        seed = seed_for(a.seed, f"{c}.t{k}", 0)
        if follow is not None and not follow.wait(timeout=3600):
            return c, k, seed, {"error": "follow-after: the leading request never streamed its tokens"}
        if a.api == "chat":
            r = chat_turn(a.url, a.model, msgs[c], a.max_new, 0.0 if a.greedy else 1.0, None if a.greedy else seed,
                          fields.get(c))
        else:
            kw = {}
            if times:
                kw["times"] = True
            if lead is not None:
                ev, got = lead

                def on_event(t, chunk):
                    got[0] += chunk_tokens(chunk)
                    if got[0] >= a.follow_after:
                        ev.set()

                kw["on_event"] = on_event
            try:
                r = completion(a.url, a.model, {"tokens": hist[c]}, a.max_new, 0.0 if a.greedy else 1.0,
                               seed=None if a.greedy else seed, stream=True, fields=fields.get(c), **kw)
            finally:
                if lead is not None:
                    lead[0].set()  # never leave the others waiting (an error, or a reply shorter than N)
        return c, k, seed, r

    def one_safe(c, k, lead=None, follow=None):
        """a request that raised (the server went away mid-stream) is that turn's error, not a dead thread"""
        try:
            return one(c, k, lead, follow)
        except Exception as e:  # noqa: BLE001
            if lead is not None:
                lead[0].set()
            return c, k, None, {"error": f"{type(e).__name__}: {e}"}

    groups = [a.convs[j : j + a.concurrency] for j in range(0, len(a.convs), a.concurrency)]
    for k in range(a.turns):
        for grp in groups:
            since = len(log_lines(a.server_log))
            res = [None] * len(grp)
            lead = (threading.Event(), [0]) if a.follow_after and len(grp) > 1 else None
            th = [threading.Thread(target=lambda i=i, c=c: res.__setitem__(
                i, one_safe(c, k, lead if i == 0 else None, lead[0] if (lead is not None and i > 0) else None)))
                for i, c in enumerate(grp)]
            for t in th:
                t.start()
            for t in th:
                t.join()
            pre = server_prefills(a.server_log, since)
            before = list(ledger)  # the requests that finished before this group started
            for c, k_, seed, r in res:
                pids = (r.get("prompt_ids") if a.api == "chat" else list(hist[c])) if "error" not in r else None
                P_len = len(pids) if pids else (len(hist[c]) if a.api == "completions" else None)
                rec = {"turn": k_, "prompt_len": P_len}
                if "error" in r:
                    rec["error"] = r["error"]
                    ok = False
                else:
                    ids = list(r.get("ids") or [])
                    rec.update({"ttft_s": r.get("ttft_s"), "tokens": len(ids), "decode_tok_s": r.get("decode_tok_s"),
                                "ids": ids})
                    if times and r.get("t_send") is not None:
                        rec["t_send"] = round(r["t_send"] - t_run, 4)
                        rec["arrivals"] = r.get("arrivals")
                    s = pre.get(seed) if not a.greedy else None
                    if s is None and a.greedy:  # greedy requests carry no seed: match the prefill line by length
                        s = next((v for v in pre.values() if v[1] == P_len), None)
                        if s is None:
                            for ln in log_lines(a.server_log)[since:]:
                                m = PREFILL.search(ln.rstrip())
                                if m and int(m.group(2)) == P_len:
                                    s = prefill_tuple(m)
                    if s is not None:
                        rec.update({"lane": s[0], "prefill_s": s[2], "prefix": s[3], "prefill_chunks": s[4]})
                        rec["prefix_d"] = parse_prefix(s[3])
                    if pids:
                        rec["expected_start"] = expected_start(a.cache, a.seg, before, pids, rec.get("lane"))
                    prev = turns[c][-1] if turns[c] else None
                    between = [e for e in before if prev is not None and e["lane"] == rec.get("lane")
                               and (e["conv"], e["turn"]) != (c, prev["turn"])
                               and e["seq"] > prev.get("seq", -1)]
                    why = check_turn(a.cache, a.api, rec, prev, between) if a.cache != "0" else None
                    if why:
                        rec["cache_fail"] = why
                        ok = False
                    with lock:
                        if a.api == "chat":
                            msgs[c] = msgs[c] + [{"role": "assistant", "content": r.get("content") or ""},
                                                 {"role": "user", "content": CHAT_FOLLOW[k_ % len(CHAT_FOLLOW)]}]
                        else:
                            user = [src[(P_len * 7 + j) % len(src)] for j in range(a.user_tokens)]
                            hist[c] = hist[c] + ids + user
                    rec["seq"] = len(ledger)
                    ledger.append({"ids": pids or [], "start": (rec.get("prefix_d") or {}).get("start", 0),
                                   "lane": rec.get("lane"), "mode": (rec.get("prefix_d") or {}).get("mode"),
                                   "conv": c, "turn": k_, "seq": rec["seq"]})
                turns[c].append(rec)
                print("turn", c, {k2: v for k2, v in rec.items() if k2 not in ("ids", "prefix_d", "arrivals")}, flush=True)

    hbe = hand_back_errors(a.server_log, since_run)
    out = {"args": vars(a), "turns": turns, "hand_back_errors": hbe if a.server_log else None}
    if hbe:
        ok = False
        print(f"hand-back failures in the server log during this run: {hbe} (FAIL)", flush=True)
    summ = {}
    for c in a.convs:
        follow = [t["ttft_s"] for t in turns[c][1:] if t.get("ttft_s") is not None]
        summ[c] = {"first_ttft_s": turns[c][0].get("ttft_s"),
                   "follow_ttft_median_s": statistics.median(follow) if follow else None,
                   "prefix": [t.get("prefix") for t in turns[c]], "lanes": [t.get("lane") for t in turns[c]],
                   "prefill_chunks": [t.get("prefill_chunks") for t in turns[c]],
                   "expected_start": [t.get("expected_start") for t in turns[c]],
                   "cache_fail": [t.get("cache_fail") for t in turns[c] if t.get("cache_fail")]}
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
    print("N35 turns", "OK" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
