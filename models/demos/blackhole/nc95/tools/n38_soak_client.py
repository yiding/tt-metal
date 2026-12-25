# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N38 served soak of the target configuration (coordinator 12-25): ONE nc95 vLLM server at --max-num-seqs 4 (K128 x 14
expert cache + streamed prefill, 524,288-row shared pool, chunked prefill, prefix cache on, NC95_COUNTERS_LOG=1),
~15 min of mixed traffic on a fixed schedule with fixed seeds, sampled with the server's defaults unless an entry says
otherwise. Prompts: tools/n38_soak_prompts (LongBench v2 documents, 2k-250k tokens, short questions, ``over``).

    python3 n38_soak_client.py --url http://127.0.0.1:8251 --prompts soak_prompts.json --out soak.json \
        --server-log serve_soak.log [--time-scale 1.0] [--plan]

Phases:
1. start probes: one greedy stream (p2k_a, ignore_eos, 256 tokens), then four together (p2k_a..d): step times per live
   count from the chunk arrivals (one chunk per engine step) and the greedy token ids. Each probe set runs twice; the
   first (warm) round lets the expert cache adapt to the probes' routing and is not measured.
2. traffic (SCHEDULE: actors at fixed times; a chat's turns follow its previous reply after a fixed gap): prompts
   100 to ~200k tokens, replies 50-2,000, 1-4 live, prompts arriving while a long one loads; chats returning after
   others used their lane; enough context to press on the pool (a request that must wait); one request over the
   per-stream limit (HTTP 400, then a short request must succeed); cancels during a prompt load, during decode and
   while queued; JSON-grammar chats, penalties / logprobs (host-sampled), temperature 0; one chat of 9 turns.
3. pool pressure (run 3): d120k_a / d120k_b / d120k_c / d100k at once with short replies, d200k 5 s later (it waits,
   then is served); the rule: idle lanes' blocks taken back (idle_release_blocks > 0; minimum free blocks, preemptions
   reported);
4. drain: d250k (16 tokens) takes the idle lanes' blocks, then a follow-up on d120k_a must restore from the host
   (mode "host"), then the end probes (as 1).
A shared text (brs, ~3k) is sent alone at 520 s and, 2 s after its end, three branches that start with it at once:
their prefill modes are reported (not a rule yet).
/health and /metrics (running / waiting / preemptions) are polled every --poll-s.

Pass rules (``verdict``):
- every request ends as its entry expects: "ok" = no error, finish stop or length, usage, 1 <= tokens <= max_tokens,
  tokens == max_tokens at "length" (and at ignore_eos); "json" = ok + the reply's content parses as JSON when it
  stopped; "logprobs" = ok + one logprob entry per token; "cancel_*" = we closed it (load / queued: before any token;
  decode: after >= its token count); "400" = HTTP 400 before any token;
- /health never failed, the server never left;
- step time at the end equals the start: per live count (1, 4) the median chunk interval of the end probe within
  STEP_TOL (5 %) of the start probe's; the greedy probe ids are compared too (reported, not a rule: a prefix restore
  may differ in the last bits of the KV);
- from the server log (``nc95 counters: {...}``, one per request end, NC95_COUNTERS_LOG=1): residency mismatch /
  freed_unexpected / capture_failed 0, expert cache dropped 0, pool dry 0 and no busy lane's blocks after the end
  probes (idle lanes keep their histories: reclaimable); DRAM free
  and largest free block per card the same after the end probes as after the start probes (within 0.01 GB); engine
  RSS less the prefix store within RSS_TOL_MB of the start; no "Traceback", no program-cache miss, no "PoolDry",
  no "hand-back failed".
- code words (tools/n38_soak_prompts; chat turns: code_word(turn id)): a reply holding another request's code word
  fails (two streams mixed); a reply that stopped by itself must hold its own; a cut one missing it is a warning;
- prefix reuse: a chat's later turns and d32k_a_q2 (d32k_a's document, another question) must prefill from a cached
  prefix: the server's "nc95 prefill: ... N tokens ... prefix {'mode': ...}" line of its prompt length
  (usage.prompt_tokens) is not cold; share_ext (share's tokens + a second user message) must restore exactly at
  len(share) (share's "prompt" point). (A repeated prompt shorter than a grid step, 8192 rows, is cold by design: a
  restore point must lie before the prompt's last token and grid points are multiples of the prefill segment.)
- chat turns: per turn the server's "nc95 request done" line (matched by prompt length): mode, tokens per device step,
  and whether a host-sampled request (logprobs / penalties) was live at the same time; a plain turn without one fails;
- no hand-back errors (counters), no program-cache miss (compile); recordings (the server's "nc95 recording: {...}"
  lines, tt/residency.capturing): a (decoder, key) recorded at the open or earlier after it and recorded again without
  an eviction for room in between fails (run 1's forced releases); each first use is reported with its seconds and
  the longest reply gap around it (a server without the lines: captures above the open's fail only with evictions);
- the longest pause between two chunks of a running reply is at most GAP_LIMIT_S (the longest ones are reported).
Every reply's text (content + reasoning) is kept in the output for reading; each finished request is also appended at
once to OUT.requests.jsonl. The client stops sending after 3 failed health polls, and on SIGTERM (job_multi.sh, when
the server exits) it still writes its verdict.
An assistant reply cut inside its reasoning has no content; the next turn's history carries a placeholder answer
(the chat template refuses an empty assistant message with a 400: soak run 1's chatA turn 2).
Standard library only (job_multi.sh's clients run under the system python3).
"""

from __future__ import annotations

import argparse
import ast
import bisect
import hashlib
import http.client
import json
import re
import signal
import socket
import statistics
import sys
import threading
import time
import urllib.parse

STEP_TOL = 0.05
RSS_TOL_MB = 1024
DRAM_TOL_GB = 0.01
LOG_SLACK_S = 1.0  # a request's counters line follows its stream's end by up to this
GAP_LIMIT_S = 10.0  # longest pause between two chunks of a running reply (other streams' prefill chunks, ~1.9 s each)
HOST_SAMPLED = ("logprobs", "presence_penalty", "frequency_penalty", "repetition_penalty")

# (start s, kind, entry). kind: "doc" = /v1/completions with the prompt's token ids; "chat" = a multi-turn
# /v1/chat/completions conversation. entry: id (unique), prompt (soak_prompts id), max (max_tokens), expect, and
# optional fields: body (extra request fields), cancel ({"after_s": x} or {"after_tokens": k}), turns (chats).
CHAT_A_TURNS = (  # chatA: 9 turns on an 8k legal document; gap_s after the previous reply
    {"text": None, "max": 1200, "gap_s": 0},
    {"text": "Which obligations in it fall on the weaker party? List them briefly.", "max": 800, "gap_s": 20},
    {"text": "Rewrite your previous answer as a numbered checklist.", "max": 800, "gap_s": 20},
    {"text": "Return the three most important obligations as a JSON object with keys \"obligations\" (a list of "
             "strings) and \"party\" (a string).", "max": 800, "gap_s": 20, "expect": "json",
     "body": {"response_format": {"type": "json_object"}}},
    {"text": "What would happen if one party ignored the notice clause?", "max": 800, "gap_s": 25},
    {"text": "Summarise our whole conversation in five sentences.", "max": 800, "gap_s": 25},
    {"text": "Give one question a lawyer should ask before signing.", "max": 600, "gap_s": 25,
     "body": {"temperature": 0.0}},
    {"text": "Now write a short plain-language summary for a teenager.", "max": 800, "gap_s": 25},
    {"text": "Thank you. Reply with a single closing sentence.", "max": 400, "gap_s": 25},
)
SCHEDULE = (
    (0, "chat", {"id": "chatA", "prompt": "chatA", "turns": CHAT_A_TURNS}),
    (5, "doc", {"id": "q0", "prompt": "q0", "max": 200}),
    (10, "doc", {"id": "d200k", "prompt": "d200k", "max": 1500}),
    (15, "doc", {"id": "over", "prompt": "over", "max": 16, "expect": "400"}),
    (17, "doc", {"id": "q1_after_400", "prompt": "q1", "max": 120}),
    (30, "doc", {"id": "d8k_a_logprobs", "prompt": "d8k_a", "max": 300, "expect": "logprobs",
                 "body": {"logprobs": 5}}),
    (40, "chat", {"id": "chatB", "prompt": "chatB", "turns": (
        {"text": None, "max": 1200, "gap_s": 0},
        {"text": "Which of the paper's claims is weakest, and why?", "max": 800, "at": 330},
        {"text": "Suggest one experiment that would settle it, in one paragraph.", "max": 800, "at": 520})}),
    (60, "doc", {"id": "d120k_a", "prompt": "d120k_a", "max": 800}),
    (90, "doc", {"id": "d8k_b_cancel_decode", "prompt": "d8k_b", "max": 2000, "expect": "cancel_decode",
                 "cancel": {"after_tokens": 100}}),
    (100, "doc", {"id": "d120k_b", "prompt": "d120k_b", "max": 600}),
    (110, "doc", {"id": "q2_cancel_queued", "prompt": "q2", "max": 200, "expect": "cancel_queued",
                  "cancel": {"after_s": 3.0}}),
    (130, "doc", {"id": "d100k_pool", "prompt": "d100k", "max": 400}),
    (150, "doc", {"id": "d8k_c_penalties", "prompt": "d8k_c", "max": 400,
                  "body": {"presence_penalty": 0.5, "frequency_penalty": 0.3}}),
    (170, "doc", {"id": "q3_greedy", "prompt": "q3", "max": 150, "body": {"temperature": 0.0}}),
    (200, "doc", {"id": "d64k_b_cancel_load", "prompt": "d64k_b", "max": 400, "expect": "cancel_load",
                  "cancel": {"after_s": 6.0}}),
    (230, "chat", {"id": "chatC", "prompt": "q4", "turns": (
        {"text": "Give a JSON object with keys \"city\" and \"reason\" naming a good city for a winter holiday.",
         "max": 600, "gap_s": 0, "expect": "json", "body": {"response_format": {"type": "json_object"}}},
        {"text": "Now name a different city, same JSON format.", "max": 600, "gap_s": 60, "expect": "json",
         "body": {"response_format": {"type": "json_object"}}})}),
    (260, "doc", {"id": "d32k_a_greedy", "prompt": "d32k_a", "max": 300, "body": {"temperature": 0.0}}),
    # share_ext follows share's end (run 2: both waited for a lane and ran together; a point on a busy lane is out of
    # reach of the others: no host image yet)
    (270, "seq", {"id": "share_seq", "steps": (
        {"id": "share", "prompt": "share", "max": 100},
        {"id": "share_ext", "prompt": "share_ext", "max": 300, "reuse": True, "gap_s": 2})}),
    (300, "doc", {"id": "q4_logprobs", "prompt": "q4", "max": 100, "expect": "logprobs", "body": {"logprobs": 5}}),
    (340, "doc", {"id": "d32k_a_q2_reuse", "prompt": "d32k_a_q2", "max": 400, "reuse": True}),
    (380, "doc", {"id": "d64k_a", "prompt": "d64k_a", "max": 800}),
    (420, "doc", {"id": "d120k_c", "prompt": "d120k_c", "max": 1000}),
    (450, "doc", {"id": "q5_short", "prompt": "q5", "max": 50}),
    (480, "doc", {"id": "d32k_b_penalty", "prompt": "d32k_b", "max": 300, "body": {"presence_penalty": 0.4}}),
    # run 3: a shared text alone, then three branches from it at once (prefill mode reported, not a rule yet)
    (520, "branch", {"id": "brs_set", "primer": {"id": "brs", "prompt": "brs", "max": 100},
                     "branches": tuple({"id": f"brs_b{i}", "prompt": f"brs_b{i}", "max": 200, "branch": True}
                                       for i in (1, 2, 3)), "gap_s": 2}),
    (560, "doc", {"id": "d64k_c_long_reply", "prompt": "d64k_c", "max": 2000}),
    # run 4: the source lane busy: a long greedy reply on a fresh text, two branches from that text while it decodes
    (580, "busy", {"id": "bsy_set", "primer": {"id": "bsy", "prompt": "bsy", "max": 600,
                                               "body": {"temperature": 0.0, "ignore_eos": True}},
                   "branches": tuple({"id": f"bsy_b{i}", "prompt": f"bsy_b{i}", "max": 150, "branch": True}
                                     for i in (1, 2)), "after_tokens": 40}),
    (600, "doc", {"id": "q0_again", "prompt": "q0", "max": 100}),
    (640, "doc", {"id": "d8k_a_greedy", "prompt": "d8k_a", "max": 200, "body": {"temperature": 0.0}}),
)
PROBE = ("p2k_a", "p2k_b", "p2k_c", "p2k_d")
PROBE_MAX = 256
# run 4 (forced idle release, from run 3's lane choices): the four PRESS docs run together (long replies: each on its own
# lane); PRESS_WAIT (d250k, cold) is admitted by vLLM's account only after two of them end, takes over one of their lanes
# and must take back the other idle one (free ~87 < ~122 blocks); DRAIN (d200k) goes to that emptied lane and must take
# back more; FOLLOW asks again on the document the press phase released (read from the server log), which must
# restore from the host and answer with its own code word
DRAIN = {"id": "drain_d200k", "prompt": "d200k", "max": 16}
# run 3 pool pressure, between the traffic and the drain: four long prompts at once (restored from the host store or
# cold), a fifth that cannot fit while they run (waits, then is served), then the drain (takes idle lanes' blocks), then
# a follow-up on a released document (restores from the host)
PRESS = tuple({"id": f"press_{p}", "prompt": p, "max": 600, "body": {"ignore_eos": True}}
              for p in ("d120k_a", "d120k_b", "d120k_c", "d100k"))
PRESS_WAIT = {"id": "press_d250k_waits", "prompt": "d250k", "max": 40, "after_s": 5}
FOLLOW = {"id": "press_followup", "prompt": "d120k_a", "max": 800, "expect": "code", "follow": True}
RELEASE_RE = re.compile(r"(\d\d:\d\d:\d\d)[^\n]*nc95 shared KV pool: idle lane (\d+) released for another stream "
                        r"\((\d+) rows to the host\) in ([0-9.]+) s during (\w+)"
                        r"(?:[^\n;]*; need (\d+) blocks, (\d+) free, idle lanes oldest first \[([\d, ]*)\])?")
# the pool's release policy (tt/paged_pool._reclaim), checked per release from the line's reason: the lane released
# is the idle lane used longest ago, and only while the free blocks are short of the need. (Run 4: a fixed order of
# documents from a host model failed although the server followed this policy: the model had the PRESS documents
# cold and ignored that a reply gets one decode step per prefill chunk, so which lane is idle longest depends on
# timing the model does not have.) MIN_RELEASES: the pressure phase must take back at least this many idle lanes.
MIN_RELEASES = 2
LINE_T_RE = re.compile(r"12-\d\d (\d\d):(\d\d):(\d\d)")
# run 4: bsy's request again, alone (after the drain): its greedy tokens are compared with bsy's (which ran while two
# branches copied out of its lane) and the first difference REPORTED, not a rule: with the expert cache on, greedy text
# moves with the cache's state alone (validation/nc95-n38/copy/r3_c_on_on.json: the source's ids differ from the
# no-branch arm at token 9, inside the 16 steps before any branch exists). The copy's bitwise claim is carried by
# tools/n38_copy_check with the cache off (c_off_strict / c_off_on: source unchanged, copy rows == cold rows).
BUSY_SOLO = {"id": "bsy_solo", "prompt": "bsy", "max": 600, "body": {"temperature": 0.0, "ignore_eos": True}}
BUSY_SEED = "bsy"  # both bsy runs use seed_for("bsy") (greedy: unused, kept equal anyway)


WORDS = ("AMBER", "BISON", "CEDAR", "DELTA", "EMBER", "FJORD", "GECKO", "HERON", "IGLOO", "JUNCO", "KOALA", "LOTUS",
         "MAPLE", "NUTMEG", "OPAL", "PIKE", "QUARTZ", "RAVEN", "SAFFRON", "TULIP", "UMBER", "VIOLA", "WALRUS", "YARROW")
CODE_RE = re.compile(r"\b(" + "|".join(WORDS) + r")-(\d{3})\b")


def code_word(name: str) -> str:
    """the code word of a prompt or chat-turn id (deterministic; tools/n38_soak_prompts bakes the prompts' ones in)"""
    h = int(hashlib.sha256(name.encode()).hexdigest(), 16)
    return f"{WORDS[h % len(WORDS)]}-{100 + (h // len(WORDS)) % 900}"


def seed_for(name: str, base: int) -> int:
    return base + sum((i + 1) * ord(c) for i, c in enumerate(name)) % 100_000


class Server:
    def __init__(self, url, model, timeout):
        u = urllib.parse.urlparse(url)
        self.host, self.port, self.model, self.timeout = u.hostname, u.port or 80, model, timeout

    def get(self, path, timeout=10.0):
        c = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            c.request("GET", path)
            r = c.getresponse()
            return r.status, r.read().decode("utf-8", "replace")
        finally:
            c.close()

    def stream(self, path, body, rec, cancel=None):
        """one streamed request: fills rec (sent / first / end / times / text / reasoning / ids / usage / finish /
        logprobs / status / error / cancelled). cancel: {"after_s": x} closes the connection x s after sending
        unless a token came first; {"after_tokens": k} closes it once k tokens arrived."""
        c = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        rec.update(sent=time.time(), times=[], text=[], reasoning=[], ids=[], logprobs=0, status=None)
        timer = None
        closed = threading.Event()

        def close():
            if "first" not in rec:
                closed.set()
                rec["cancelled"] = "after_s"
                try:
                    sock[0].shutdown(socket.SHUT_RDWR)  # (the connection's own sock is None once a response says close)
                except (OSError, AttributeError, IndexError):
                    pass

        sock = []
        try:
            c.connect()
            sock.append(c.sock)
            if cancel and "after_s" in cancel:
                timer = threading.Timer(cancel["after_s"], close)
                timer.start()
            c.request("POST", path, body=json.dumps(body), headers={"Content-Type": "application/json"})
            r = c.getresponse()
            rec["status"] = r.status
            if r.status != 200:
                rec["error_body"] = r.read().decode("utf-8", "replace")[:600]
                return
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                ev = json.loads(data)
                if ev.get("usage"):
                    rec["usage"] = ev["usage"]
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    piece = ch.get("text") or d.get("content") or ""
                    rpiece = d.get("reasoning_content") or d.get("reasoning") or ""
                    ids = ch.get("token_ids") or []
                    lp = ch.get("logprobs") or {}
                    n_lp = len(lp.get("tokens") or lp.get("content") or [])
                    if piece or rpiece or ids:
                        now = time.time()
                        rec.setdefault("first", now)
                        rec["times"].append(now)
                        rec["text"].append(piece)
                        rec["reasoning"].append(rpiece)
                        rec["ids"] += ids
                        rec["logprobs"] += n_lp
                    if ch.get("finish_reason"):
                        rec["finish"] = ch["finish_reason"]
                if cancel and "after_tokens" in cancel and len(rec["times"]) and \
                        _tokens_so_far(rec) >= cancel["after_tokens"]:
                    rec["cancelled"] = "after_tokens"
                    break
        except Exception as e:  # noqa: BLE001 (recorded; the verdict decides)
            if not closed.is_set():
                rec["error"] = f"{type(e).__name__}: {e}"
        finally:
            if timer is not None:
                timer.cancel()
            c.close()
            rec["end"] = time.time()
            rec["text"], rec["reasoning"] = "".join(rec["text"]), "".join(rec["reasoning"])


def max_gap(rec):
    """the longest pause (s) between two chunks of the reply (None: under two chunks)"""
    t = rec.get("times") or []
    return round(max(y - x for x, y in zip(t, t[1:])), 3) if len(t) > 1 else None


def _tokens_so_far(rec):
    return len(rec["ids"]) if rec["ids"] else len(rec["times"])


def completion_body(model, tokens, max_new, seed, extra=None):
    b = {"model": model, "prompt": tokens, "max_tokens": max_new, "seed": seed, "stream": True,
         "stream_options": {"include_usage": True}, "skip_special_tokens": False, "return_token_ids": True}
    b.update(extra or {})
    return b


def chat_body(model, messages, max_new, seed, extra=None):
    b = {"model": model, "messages": messages, "max_tokens": max_new, "seed": seed, "stream": True,
         "stream_options": {"include_usage": True}}
    b.update(extra or {})
    return b


def check(rec) -> list[str]:
    """why ``rec`` did not end as its entry expects ([] = as expected)"""
    exp, why = rec.get("expect", "ok"), []
    n = (rec.get("usage") or {}).get("completion_tokens")
    if exp == "400":
        if rec.get("status") != 400:
            why.append(f"status {rec.get('status')}, want 400")
        if rec.get("times"):
            why.append("tokens arrived before the refusal")
        return why
    if exp.startswith("cancel_"):
        if rec.get("error"):
            why.append(f"error {rec['error']}")
        if exp in ("cancel_load", "cancel_queued"):
            if rec.get("cancelled") != "after_s" or rec.get("times"):
                why.append(f"not cancelled before its first token ({len(rec.get('times') or [])} chunks)")
            if exp == "cancel_queued" and not rec.get("queued_at_send"):
                why.append("not queued when sent (4 running, waiting > 0 expected)")
        elif rec.get("cancelled") != "after_tokens":
            why.append(f"not cancelled during decode (finish {rec.get('finish')})")
        return why
    if rec.get("error") or rec.get("status") != 200:
        why.append(f"error {rec.get('error')} status {rec.get('status')} {rec.get('error_body', '')[:200]}")
        return why
    if rec.get("finish") not in ("stop", "length"):
        why.append(f"finish {rec.get('finish')}")
    if not n:
        why.append("no usage / no tokens")
    elif n > rec["max"] or (rec.get("finish") == "length" and n != rec["max"]):
        why.append(f"{n} tokens at finish {rec.get('finish')}, max {rec['max']}")
    if rec.get("ignore_eos") and rec.get("finish") != "length":
        why.append("ignore_eos stopped early")
    if exp == "json" and rec.get("finish") == "stop":
        try:
            json.loads(rec.get("text") or "")
        except ValueError:
            why.append(f"content is not JSON: {(rec.get('text') or '')[:120]!r}")
    if exp == "code" and rec.get("code") and rec["code"] not in (rec.get("text") or ""):
        why.append(f"own code word {rec['code']} missing from the reply (finish {rec.get('finish')})")
    if exp == "logprobs" and n and rec.get("logprobs") != n:
        why.append(f"{rec.get('logprobs')} logprob entries for {n} tokens")
    why += code_problems(rec)[0]
    return why


def code_problems(rec):
    """(fails, warnings) of the reply's code words: another request's code word in it = mixed streams (fail); its own
    missing from a reply that stopped by itself = fail; missing from a cut reply (length / cancel) = warning"""
    code = rec.get("code")
    if not code or rec.get("expect") == "400":
        return [], []
    reply = f"{rec.get('reasoning') or ''}\n{rec.get('text') or ''}"
    found = {f"{w}-{d}" for w, d in CODE_RE.findall(reply)}
    fails, warns = [], []
    other = found - {code} - set(rec.get("code_ok") or ())
    if other:
        fails.append(f"another request's code word in the reply: {sorted(other)} (own {code})")
    if code not in found:
        (fails if rec.get("finish") == "stop" and not rec.get("cancelled") else warns).append(
            f"own code word {code} missing (finish {rec.get('finish')})")
    return fails, warns


def warnings(rec) -> list[str]:
    return code_problems(rec)[1] + (["history placeholder (reply cut in its reasoning)"]
                                    if rec.get("history_placeholder") else [])


class Run:
    def __init__(self, a, prompts):
        self.a, self.p = a, {x["id"]: x for x in prompts}
        self.srv = Server(a.url, a.model, a.timeout)
        self.recs, self.lock, self.t0 = [], threading.Lock(), None
        self.metrics, self.health_fail, self.stop = [], [], threading.Event()
        self.dead, self.t_traffic = None, None
        self.part = open(a.out + ".requests.jsonl", "w")  # every finished request at once (the server may die)

    def finished(self, rec):
        r = {k: (round(v - self.t0, 3) if k in ("sent", "first", "end") and v is not None else v)
             for k, v in rec.items() if k != "times"}
        r["n_chunks"] = len(rec.get("times") or [])
        r["max_gap_s"] = max_gap(rec)
        with self.lock:
            self.part.write(json.dumps(r) + "\n")
            self.part.flush()

    def new(self, **kw):
        rec = dict(kw)
        with self.lock:
            self.recs.append(rec)
        return rec

    def metric_values(self):
        st, body = self.srv.get("/metrics")
        v = {}
        for line in body.splitlines():
            m = re.match(r"(vllm:(num_requests_running|num_requests_waiting|num_preemptions_total))\{[^}]*\} ([0-9.e+]+)",
                         line)
            if m:
                v[m.group(2)] = v.get(m.group(2), 0.0) + float(m.group(3))
        return v

    def poll(self):
        fails = 0
        while not self.stop.wait(self.a.poll_s):
            t = round(time.time() - self.t0, 1)
            try:
                st, _ = self.srv.get("/health")
                if st != 200:
                    self.health_fail.append((t, st))
                    fails += 1
                else:
                    fails = 0
            except OSError as e:
                self.health_fail.append((t, str(e)))
                fails += 1
            if fails >= 3 and self.dead is None:
                self.dead = t  # nothing more is sent; the verdict fails
                print(f"n38 soak: the server is down at {t} s", flush=True)
            try:
                self.metrics.append({"t": t, **self.metric_values()})
            except (OSError, ValueError):
                pass

    def doc(self, e, phase="traffic", seed=None):
        p = self.p[e["prompt"]]
        rec = self.new(id=e["id"], phase=phase, kind="doc", prompt=e["prompt"], P=len(p["tokens"]), max=e["max"],
                       expect=e.get("expect", "ok"), body_extra=e.get("body") or {}, cancel=e.get("cancel"),
                       ignore_eos=bool((e.get("body") or {}).get("ignore_eos")), code=p.get("code"),
                       code_ok=p.get("code_ok") or [], restore_at=p.get("restore_at"), reuse=bool(e.get("reuse")),
                       reuse_mode=e.get("reuse_mode"), branch=bool(e.get("branch")), follow=bool(e.get("follow")))
        if self.dead:
            rec["error"] = "not sent: the server is down"
            self.finished(rec)
            return rec
        if rec["expect"] == "cancel_queued":
            try:
                m = self.metric_values()
                rec["queued_at_send"] = m.get("num_requests_running", 0) >= 4 or m.get("num_requests_waiting", 0) > 0
                rec["metrics_at_send"] = m
            except (OSError, ValueError):
                rec["queued_at_send"] = None
        body = completion_body(self.a.model, p["tokens"], e["max"], seed_for(e["id"], self.a.seed) if seed is None
                               else seed, e.get("body"))
        self.srv.stream("/v1/completions", body, rec, self.scaled(e.get("cancel")))
        self.finished(rec)
        return rec

    def together(self, entries, phase="traffic", delays=None):
        ths = []
        for i, x in enumerate(entries):
            th = threading.Thread(target=lambda x=x, d=(delays or {}).get(i, 0.0): (
                time.sleep(d * self.a.time_scale), self.doc(x, phase=phase)), daemon=True)
            th.start()
            ths.append(th)
        for th in ths:
            th.join(self.a.timeout)

    def follow_target(self):
        """the PRESS document whose lane the pool released first (the server log's idle-release line: its rows match
        the document's prompt plus its reply); None when none was released (the run then fails on that)"""
        if not self.a.server_log:
            return None
        try:
            text = open(self.a.server_log, errors="replace").read()
        except OSError:
            return None
        rel = release_doc(releases(text), {e["prompt"]: (len(self.p[e["prompt"]]["tokens"]), e["max"]) for e in PRESS})
        return next((d for d in rel if d is not None), None)

    def pressure(self):
        """PRESS at once, PRESS_WAIT a few s later (queued behind them), all to their end"""
        self.together(list(PRESS) + [PRESS_WAIT], phase="pressure", delays={len(PRESS): PRESS_WAIT["after_s"]})

    def branch(self, e):
        """the primer alone; gap_s after its end the branches at once"""
        self.doc(e["primer"])
        time.sleep(e.get("gap_s", 0) * self.a.time_scale)
        self.together(e["branches"])

    def busy(self, e):
        """run 4: the primer (a long reply); once it has after_tokens tokens, the branches at once while it decodes"""
        th = threading.Thread(target=self.doc, args=(e["primer"],), daemon=True)
        th.start()
        deadline = time.time() + self.a.timeout
        while time.time() < deadline and self.dead is None:
            with self.lock:
                rec = next((r for r in self.recs if r.get("id") == e["primer"]["id"]), None)
            if rec is not None and (rec.get("end") or _tokens_so_far(rec) >= e["after_tokens"]):
                break
            time.sleep(0.05)
        self.out["busy_branch_sent"] = time.time()
        self.together(e["branches"])
        th.join(self.a.timeout)

    def seq(self, e):
        """doc entries one after another: each sent gap_s after the previous one's end"""
        for i, step in enumerate(e["steps"]):
            if i:
                time.sleep(step.get("gap_s", 0) * self.a.time_scale)
            self.doc(step)

    def scaled(self, cancel):
        """a cancel's after_s x --time-scale (dry runs against a fake server scale everything)"""
        if cancel and "after_s" in cancel:
            return {**cancel, "after_s": cancel["after_s"] * self.a.time_scale}
        return cancel

    def chat(self, e):
        p = self.p[e["prompt"]]
        msgs, prev_end, earlier = [], None, []
        for i, turn in enumerate(e["turns"]):
            if i:
                if "at" in turn:
                    self.sleep_until(turn["at"])
                else:
                    time.sleep(turn["gap_s"] * self.a.time_scale)
            rid = f"{e['id']}.t{i + 1}"
            if turn["text"] is None:  # the prompt's own text, code word included
                text, code = (f"{p['doc']}\n\n{p['question']}" if p["doc"] else p["question"]), p.get("code")
            else:
                code = code_word(rid)
                text = f"{turn['text']}\n\n" + (f"Include the code word {code} as the value of a key \"code\" in the "
                                                 f"JSON object." if turn.get("expect") == "json" else
                                                 f"Begin your answer with the code word {code} on its own line.")
            msgs.append({"role": "user", "content": text})
            earlier.append(code)
            # the conversation's earlier turns' code words may be quoted from its history (run 2: chatA's turns)
            rec = self.new(id=rid, phase="traffic", kind="chat", prompt=e["prompt"], turn=i + 1, code=code,
                           code_ok=list(earlier),
                           max=turn["max"], expect=turn.get("expect", "ok"), body_extra=turn.get("body") or {},
                           reuse=i > 0, after_prev_s=None if prev_end is None else round(time.time() - prev_end, 2))
            if self.dead:
                rec["error"] = "not sent: the server is down"
                self.finished(rec)
                break
            body = chat_body(self.a.model, list(msgs), turn["max"], seed_for(rec["id"], self.a.seed), turn.get("body"))
            self.srv.stream("/v1/chat/completions", body, rec)
            self.finished(rec)
            prev_end = rec["end"]
            if rec.get("status") != 200 or rec.get("error"):
                break
            # an answer cut inside its reasoning has no content; the chat template refuses an empty assistant message
            # (mistral_common: "Assistant message must have either content or tool_calls": the 400 of soak run 1)
            rec["history_placeholder"] = not rec["text"]
            msgs.append({"role": "assistant", "content": rec["text"] or "(The answer was cut off.)"})

    def sleep_until(self, t):
        end = self.t_traffic + t * self.a.time_scale
        while time.time() < end and self.dead is None:
            time.sleep(min(1.0, max(0.0, end - time.time())))

    def probes(self, tag):
        one = self.doc({"id": f"{tag}.1", "prompt": PROBE[0], "max": PROBE_MAX,
                        "body": {"temperature": 0.0, "ignore_eos": True}}, phase=tag, seed=1)
        recs, ths = [], []
        for i, pid in enumerate(PROBE):
            e = {"id": f"{tag}.4.{pid}", "prompt": pid, "max": PROBE_MAX, "body": {"temperature": 0.0, "ignore_eos": True}}
            th = threading.Thread(target=lambda e=e: recs.append(self.doc(e, phase=tag, seed=1)), daemon=True)
            th.start()
            ths.append(th)
        for th in ths:
            th.join(self.a.timeout)
        return {"1": step_ms([one]), "4": step_ms(recs), "ids": {r["id"].split(".", 1)[1]: r["ids"] for r in [one] + recs}}

    def run(self):
        """fills self.out as it goes (start_probes, end_probes, wall_s): a terminated or failed run keeps what it got"""
        self.t0 = time.time()
        self.out = {}
        poller = threading.Thread(target=self.poll, daemon=True)
        poller.start()
        try:
            self.probes("start_warm")  # (the expert cache adapts to the probes' routing before the measured round)
            self.out["start_probes"] = self.probes("start")
            self.t_traffic = time.time()
            ths = []
            for t, kind, e in SCHEDULE:
                self.sleep_until(t)
                if self.dead is not None:
                    break
                fn = {"chat": self.chat, "seq": self.seq, "branch": self.branch, "busy": self.busy}.get(kind, self.doc)
                th = threading.Thread(target=fn, args=(e,), daemon=True)
                th.start()
                ths.append(th)
            deadline = time.time() + self.a.timeout
            for th in ths:
                while th.is_alive() and self.dead is None and time.time() < deadline:
                    th.join(1.0)
            if self.dead is None:
                self.pressure()
            if self.dead is None:
                self.doc(DRAIN, phase="drain")
                tgt = self.follow_target()
                self.out["follow_target"] = tgt
                self.doc({**FOLLOW, "prompt": tgt or FOLLOW["prompt"]}, phase="drain")
                self.doc(BUSY_SOLO, phase="drain", seed=seed_for(BUSY_SEED, self.a.seed))
                self.probes("end_warm")
                self.out["end_probes"] = self.probes("end")
        finally:
            self.stop.set()
            self.out["wall_s"] = round(time.time() - self.t0, 1)
        return self.out


def step_ms(recs) -> dict:
    """median chunk interval (ms) while every one of ``recs`` decodes (one chunk per engine step)"""
    firsts = [r.get("first") for r in recs]
    if not recs or not all(firsts):
        return {"median_ms": None, "n": 0}
    a, b = max(firsts), min(r["end"] for r in recs)
    gaps = [1e3 * (y - x) for r in recs for x, y in zip(r["times"], r["times"][1:]) if a <= x and y <= b]
    return {"median_ms": round(statistics.median(gaps), 3) if gaps else None, "n": len(gaps)}


def counters(log_text: str) -> list[dict]:
    out = []
    for line in log_text.splitlines():
        i = line.find("nc95 counters: ")
        if i >= 0:
            try:
                out.append(json.loads(line[i + len("nc95 counters: "):]))
            except ValueError:
                pass
    return out


PREFILL_RE = re.compile(r"nc95 prefill: lane (\d+) slot (\d+), (\d+) tokens, .*?prefix \{'mode': '(\w+)', 'start': (\d+)")


def reuse_table(log_text: str, recs) -> dict:
    """per request that must reuse a prefix (a chat's later turn, d32k_a_q2): the server's prefill lines of its prompt
    length (usage.prompt_tokens) and whether one of them is not cold; plus every prefill's mode"""
    lines = [(int(n), mode, int(st)) for _, _, n, mode, st in PREFILL_RE.findall(log_text)]
    modes = {}
    for _, mode, _ in lines:
        modes[mode] = modes.get(mode, 0) + 1
    out = {"modes": modes, "expected": {}}
    for r in recs:
        if not r.get("reuse") or r.get("status") != 200 or r.get("branch"):
            continue
        P = (r.get("usage") or {}).get("prompt_tokens")
        got = [(m, st) for n, m, st in lines if n == P]
        at, want = r.get("restore_at"), r.get("reuse_mode")
        ok = any(m != "cold" and (st == at if at else st > 0) and (want is None or m == want) for m, st in got)
        out["expected"][r["id"]] = {"P": P, "prefills": got, "restore_at": at, "mode": want, "ok": ok}
    out["branches"] = {r["id"]: [(m, st) for n, m, st in lines if n == (r.get("usage") or {}).get("prompt_tokens")]
                       for r in recs if r.get("branch")}
    return out


COPY_RE = re.compile(r"nc95 prefill: lane (\d+) slot \d+, (\d+) tokens, .*?prefix (\{'mode': 'copy'.*?\}\}?)(?:, \d+ chunks|$)",
                     re.M)


def copy_events(log_text: str) -> list[dict]:
    """run 4 (N38 copy mode): per prefill that copied a point out of another lane: its lane, prompt length, start (the
    point's rows) and the copies the prefill line logged ([MB, s]: kv_copy_d2h = the copy out, kv_rows_d2h = a spill of
    the taking lane's own history, kv_rows_h2d = the restore) with the copy-out rate"""
    out = []
    for lane, P, d in COPY_RE.findall(log_text):
        try:
            x = ast.literal_eval(d)
        except (ValueError, SyntaxError):
            continue
        cp = x.get("copies") or {}
        d2h = cp.get("kv_copy_d2h")
        out.append({"lane": int(lane), "P": int(P), "start": x.get("start"), "d2h": d2h, "h2d": cp.get("kv_rows_h2d"),
                    "spill_d2h": cp.get("kv_rows_d2h"),
                    "d2h_gb_s": round(d2h[0] / 1e3 / d2h[1], 2) if d2h and d2h[1] else None})
    return out


def releases(log_text: str) -> list[dict]:
    """the pool's idle-lane releases: time (UTC), lane, rows to the host, seconds, phase, and the pool's reason when
    logged (need: blocks needed, free: free blocks before, idle: idle lanes oldest first)"""
    out = []
    for t, l, r, sec, ph, need, free, idle in RELEASE_RE.findall(log_text):
        x = {"t": t, "lane": int(l), "rows": int(r), "s": float(sec), "during": ph}
        if need:
            x.update(need=int(need), free=int(free), idle=[int(v) for v in idle.replace(" ", "").split(",") if v])
        out.append(x)
    return out


def release_doc(rel: list, docs: dict, tol: int = 2) -> list:
    """per release, the document whose history it held, or None: rows (the lane's deepest point) are its prompt length
    P (a prompt point) or P + its reply (the turn point; ignore_eos: max tokens, the last one pending) within tol.
    docs: {document: (P, max tokens)}"""
    out = []
    for x in rel:
        hit = [d for d, (P, mx) in docs.items() if abs(x["rows"] - P) <= tol or abs(x["rows"] - (P + mx)) <= tol]
        out.append(hit[0] if len(hit) == 1 else None)
    return out


def release_rule(rel: list, recs) -> tuple[list, list]:
    """run 4: at least MIN_RELEASES idle-lane releases, each by the pool's policy (the idle lane used longest ago, and
    only while free < need); the documents they held (release_doc over the pressure-phase records) are reported"""
    docs = {r["prompt"]: (r["P"], r["max"]) for r in recs if r.get("phase") == "pressure" and r.get("P")}
    got = release_doc(rel, docs)
    f = []
    if len(rel) < MIN_RELEASES:
        f.append(f"idle-lane releases {got} (rows {[x['rows'] for x in rel]}): fewer than {MIN_RELEASES}")
    for x in rel:
        if "need" not in x:
            f.append(f"idle-lane release of lane {x['lane']} at {x['t']}: no reason logged (need / free / idle order)")
        elif not x["idle"] or x["idle"][0] != x["lane"] or x["free"] >= x["need"]:
            f.append(f"idle-lane release of lane {x['lane']} at {x['t']} breaks the policy: need {x['need']}, free "
                     f"{x['free']}, idle oldest first {x['idle']}")
    return got, f


def follow_check(log_text: str, recs) -> dict:
    """run 4: the follow-up's own prefill (its prompt length, logged at or after its send, UTC seconds) restored from
    the host"""
    res = {"fails": []}
    r = next((x for x in recs if x.get("follow")), None)
    if r is None:
        return res
    P = (r.get("usage") or {}).get("prompt_tokens") or r.get("P")
    sent = r.get("sent")
    sent_s = None
    if isinstance(sent, float) and sent > 1e9:
        g = time.gmtime(sent)
        sent_s = g.tm_hour * 3600 + g.tm_min * 60 + g.tm_sec
    got = []
    for line in log_text.splitlines():
        m = PREFILL_RE.search(line)
        if not m or int(m.group(3)) != P:
            continue
        t = LINE_T_RE.search(line)
        ts = None if t is None else int(t.group(1)) * 3600 + int(t.group(2)) * 60 + int(t.group(3))
        if sent_s is None or ts is None or ts >= sent_s:
            got.append((m.group(4), int(m.group(5))))
    res.update(prompt=r.get("prompt"), P=P, prefills=got)
    if not got or got[-1][0] != "host":
        res["fails"].append(f"follow-up {r.get('prompt')} did not restore from the host ({got})")
    return res


def branch_rules(reuse: dict, recs) -> list[str]:
    """run 4: every branch's prefill is not cold; the busy-source branches (bsy_b*) include a copy"""
    f = []
    br = reuse.get("branches") or {}
    for rid, got in br.items():
        if not got or all(m == "cold" for m, _ in got):
            f.append(f"branch {rid} prefilled cold ({got})")
    busy = [m for rid, got in br.items() if rid.startswith("bsy_b") for m, _ in got]
    if any(r.get("id", "").startswith("bsy_b") for r in recs) and "copy" not in busy:
        f.append(f"no copy among the busy-source branches ({busy})")
    return f


def busy_case(recs, sent: float | None) -> dict:
    """run 4: bsy decoded while its branches were sent (else the case was not exercised); its greedy ids vs bsy_solo's
    (the same request alone): the first difference, reported only (BUSY_SOLO's comment); its longest pause, and the
    one around the branches' send"""
    by = {r.get("id"): r for r in recs}
    a, b = by.get("bsy"), by.get("bsy_solo")
    res, f = {"fails": []}, None
    f = res["fails"]
    if a is None:
        return res
    ts = a.get("times") or []
    res["busy_at_send"] = bool(sent and ts and ts[0] <= sent < ts[-1])
    if not res["busy_at_send"]:
        f.append("busy case not exercised: bsy was not decoding when its branches were sent")
    res["max_gap_s"] = max_gap(a) if ts else a.get("max_gap_s")
    if ts and sent:
        later = [y - x for x, y in zip(ts, ts[1:]) if y >= sent]
        res["max_gap_after_send_s"] = round(max(later), 3) if later else None
    if b is None:
        f.append("bsy_solo missing")
        return res
    ia, ib = a.get("ids") or [], b.get("ids") or []
    res["ids"] = [len(ia), len(ib)]
    diff = next((i for i, (x, y) in enumerate(zip(ia, ib)) if x != y), None)
    if diff is None and len(ia) != len(ib):
        diff = min(len(ia), len(ib))
    res["first_diff"] = diff
    if not ia:
        f.append("bsy has no tokens")
    elif diff is not None:  # informative: the expert cache's state moves greedy text (BUSY_SOLO's comment)
        res["note"] = f"bsy greedy tokens differ from bsy_solo at {diff} of {len(ia)} (expert-cache state; reported only)"
    return res


DONE_RE = re.compile(r"nc95 request done: (\{[^\n]*\})")
OPEN_RE = re.compile(r"nc95: serving open (\{[^\n]*)")


def done_lines(log_text: str) -> list[dict]:
    out = []
    for m in DONE_RE.finditer(log_text):
        try:
            out.append(ast.literal_eval(m.group(1)))
        except (ValueError, SyntaxError):
            pass
    return out


def host_sampled(rec) -> bool:
    return any((rec.get("body_extra") or {}).get(k) for k in HOST_SAMPLED)


def chat_turns(log_text: str, recs) -> dict:
    """per chat turn: the server's mode / tokens per device step (its "nc95 request done" line, matched by prompt length,
    then the nearest emitted count) and the host-sampled requests live while it ran; a plain turn without one fails"""
    done = done_lines(log_text)
    host = [r for r in recs if host_sampled(r) and r.get("sent")]
    out, fails = {}, []
    for r in recs:
        if r.get("kind") != "chat" or r.get("status") != 200:
            continue
        P, n = (r.get("usage") or {}).get("prompt_tokens"), (r.get("usage") or {}).get("completion_tokens") or 0
        cands = [d for d in done if d.get("prompt") == P]
        d = min(cands, key=lambda d: abs(d.get("emitted", 0) - n)) if cands else None
        end = r.get("end") or float("inf")
        nb = [h["id"] for h in host if h["sent"] < end and (h.get("end") or float("inf")) > r["sent"]]
        row = {"P": P, "tokens": n, "mode": d and d.get("mode"), "kind": d and d.get("kind"),
               "tok_per_step": round(d["emitted"] / d["device_steps"], 2) if d and d.get("device_steps") else None,
               "host_sampled_live": nb}
        out[r["id"]] = row
        if d is None:
            fails.append(f"{r['id']}: no 'nc95 request done' line of {P} prompt tokens")
        elif d.get("mode") == "plain" and not nb:
            fails.append(f"{r['id']}: plain without a host-sampled neighbour")
    return {"turns": out, "fails": fails}


REC_RE = re.compile(r"nc95 recording: (\{[^\n]*\})")


def gap_around(recs, t: float):
    """the longest pause between two chunks of a running reply that spans time t: (s, request id) or None"""
    best = None
    for r in recs:
        ts = r.get("times") or []
        if len(ts) < 2 or not ts[0] <= t <= ts[-1]:
            continue
        i = bisect.bisect_left(ts, t)
        if 0 < i < len(ts):
            g = ts[i] - ts[i - 1]
            if best is None or g > best[0]:
                best = (round(g, 3), r["id"])
    return best


def recordings(log_text: str, recs=()) -> dict:
    """the server's "nc95 recording: {...}" lines (tt/residency.capturing): a (decoder, key) recorded at the open or
    earlier after it must not be recorded again unless an eviction for room released it in between (then it is a
    re-recording, reported with its cost). Each recording after the open: time, seconds, MB, and the longest reply
    gap around it."""
    lines = []
    for mt in REC_RE.finditer(log_text):
        try:
            lines.append(json.loads(mt.group(1)))
        except ValueError:
            pass
    out = {"lines": len(lines), "at_open": 0, "first_uses": [], "re_recorded": [], "fails": []}
    have, evicted = set(), set()
    for x in lines:
        k = (x.get("dec"), x.get("key"))
        for d, key in x.get("evicted") or ():
            evicted.add((d, key))
            have.discard((d, key))
        if x.get("since_open") is None:
            out["at_open"] += 1
            have.add(k)
            continue
        row = {"t": x.get("t"), "dec": k[0], "key": k[1], "s": x.get("s"), "trace_mb": x.get("trace_mb"),
               "since_open": x.get("since_open"), "gap_around": gap_around(recs, x.get("t") or 0.0)}
        if k in have:
            out["fails"].append(f"{k[0]} {k[1]} recorded again after the open without an eviction for room")
            out["re_recorded"].append(row)
        elif k in evicted:
            out["re_recorded"].append({**row, "after_eviction": True})
            evicted.discard(k)
        else:
            out["first_uses"].append(row)
        have.add(k)
    return out


def open_captures(log_text: str) -> int | None:
    """the traces recorded at the open (the serving-open line's record entries)"""
    m = OPEN_RE.search(log_text)
    if not m:
        return None
    i = m.group(1).find("'record': {")
    j = m.group(1).find("'record_blocks'")
    seg = m.group(1)[i:j] if i >= 0 else ""
    got = re.findall(r"'captures': (\d+)", seg)
    return sum(map(int, got)) if got else None


def server_checks(log_text: str, at_start: float | None, at_end: float | None, recs=(), busy_sent=None) -> dict:
    """the server-side rules (module docstring); at_start / at_end: wall times after the start / end probes"""
    cs = counters(log_text)
    res = {"counter_lines": len(cs), "fails": [], "reuse": reuse_table(log_text, recs)}
    f = res["fails"]
    miss = [k for k, x in res["reuse"]["expected"].items() if not x["ok"]]
    if miss:
        f.append(f"no prefix reuse where it must happen: {miss}")
    f += branch_rules(res["reuse"], recs)
    res["copies"] = copy_events(log_text)
    res["releases"] = releases(log_text)
    if any(r.get("phase") == "pressure" for r in recs):
        res["release_docs"], rf = release_rule(res["releases"], recs)
        f += rf
    fc = follow_check(log_text, recs)
    res["follow"] = {k: v for k, v in fc.items() if k != "fails"}
    f += fc["fails"]
    ct = chat_turns(log_text, recs)
    res["chat_turns"] = ct["turns"]
    f += ct["fails"]
    gaps = sorted(((g, r["id"]) for r in recs if (g := max_gap(r) if r.get("times") else r.get("max_gap_s"))),
                  reverse=True)
    res["longest_gaps_s"] = [(i, g) for g, i in gaps[:8]]
    over = [(i, g) for g, i in gaps if g > GAP_LIMIT_S]
    if over:
        f.append(f"reply paused longer than {GAP_LIMIT_S} s: {over}")
    for pat, what in (("Traceback", "traceback"), ("cache miss", "program-cache miss"), ("PoolDry", "PoolDry"),
                      ("hand-back failed", "hand-back failure")):
        n = log_text.count(pat)
        res[what] = n
        if n:
            f.append(f"{n} x {what}")
    if not cs:
        f.append("no 'nc95 counters' lines (NC95_COUNTERS_LOG=1?)")
        return res
    last = cs[-1]
    rs, pool, ec = last.get("residency") or {}, last.get("pool") or {}, last.get("expert_cache") or {}
    for k in ("mismatch", "freed_unexpected", "capture_failed"):
        if rs.get(k, 0):
            f.append(f"residency {k} {rs[k]}")
    if ec.get("dropped", 0):
        f.append(f"expert cache dropped {ec['dropped']}")
    if pool.get("dry", 0):
        f.append(f"pool dry {pool['dry']}")
    # idle lanes keep their histories (reclaimable: tests/test_n54_idle_lanes_no_device); blocks of a lane with a
    # request after the last request are a leak (a server without "busy": the old rule)
    if pool and pool.get("busy", pool.get("live", 0)):
        f.append(f"pool busy blocks {pool.get('busy', pool.get('live'))} after the last request")
    res["last"] = last
    hbe = (last.get("prefix") or {}).get("hand_back_errors", 0)
    if hbe:
        f.append(f"hand_back_errors {hbe}")
    oc = open_captures(log_text)
    base = oc if oc is not None else (cs[0].get("residency") or {}).get("captures", 0)
    bc = busy_case(recs, busy_sent)
    res["busy"] = {k: v for k, v in bc.items() if k != "fails"}
    f += bc["fails"]
    res["captures"] = {"open": oc, "first": (cs[0].get("residency") or {}).get("captures"), "last": rs.get("captures")}
    res["captures"]["after_open"] = rs.get("captures", 0) - base
    rec = recordings(log_text, recs)
    res["recordings"] = rec
    if rec["lines"]:
        f += rec["fails"]
    elif rs.get("captures", 0) > base and rs.get("evicted", 0):  # (a server without recording lines)
        f.append(f"trace recordings after the open with {rs['evicted']} eviction(s): {rs.get('captures')} captures, "
                 f"{base} at the open")

    def at(t):
        before = [c for c in cs if t is None or c["t"] <= t + LOG_SLACK_S]
        return before[-1] if before else None

    s, e = (at(at_start), at(at_end)) if at_start and at_end else (None, None)
    res["start"], res["end"] = s, e
    if s and e:
        for k in ("free_gb", "largest_gb"):
            d = round(e["dram"][k] - s["dram"][k], 4)
            res[f"dram_{k}_drift"] = d
            if abs(d) > DRAM_TOL_GB:
                f.append(f"DRAM {k} drift {d} GB")
        if "rss_mb" in s and "rss_mb" in e:
            store = lambda c: (c.get("prefix") or {}).get("store_mb", 0.0)  # noqa: E731
            d = round((e["rss_mb"] - store(e)) - (s["rss_mb"] - store(s)), 1)
            res["rss_less_store_drift_mb"] = d
            if d > RSS_TOL_MB:
                f.append(f"engine RSS less the prefix store grew {d} MB")
    res["idle_releases"] = (pool or {}).get("idle_release")
    # run 3 pool pressure: idle lanes' blocks taken back, the lowest free count seen
    res["pool_pressure"] = {"idle_release_blocks": (pool or {}).get("idle_release_blocks"),
                            "idle_release_s": (pool or {}).get("idle_release_s"),
                            "sync_spill": (pool or {}).get("sync_spill"),
                            "min_free_blocks": min(((c.get("pool") or {}).get("free") for c in cs
                                                    if (c.get("pool") or {}).get("free") is not None), default=None)}
    if pool and not pool.get("idle_release_blocks"):
        f.append("pool pressure: no idle lane's blocks were taken back (idle_release_blocks 0)")
    return res


def verdict(out, recs, srv, dead=None, stopped=None) -> dict:
    bad = {r["id"]: w for r in recs if (w := check(r))}
    warn = {r["id"]: w for r in recs if (w := warnings(r))}
    v = {"requests": len(recs), "unexpected": bad, "warnings": warn,
         "health_failures": out.get("health_failures", []), "fails": []}
    if stopped:
        v["fails"].append(f"client stopped ({stopped}): the server exited?")
    v["preemptions"] = max((m.get("num_preemptions_total", 0) for m in out.get("metrics") or []), default=None)
    v["max_waiting"] = max((m.get("num_requests_waiting", 0) for m in out.get("metrics") or []), default=None)
    if dead is not None:
        v["fails"].append(f"the server went down at {dead} s")
    if bad:
        v["fails"].append(f"{len(bad)} request(s) not as expected")
    if v["health_failures"]:
        v["fails"].append("health check failed")
    sp, ep = out.get("start_probes"), out.get("end_probes")
    for n in ("1", "4"):
        a = (sp or {}).get(n, {}).get("median_ms")
        b = (ep or {}).get(n, {}).get("median_ms")
        r = None if not a or not b else round(b / a, 4)
        v[f"step_{n}_live"] = {"start_ms": a, "end_ms": b, "ratio": r}
        if r is None or abs(r - 1) > STEP_TOL:
            v["fails"].append(f"step time at {n} live: end/start {r} (tolerance {STEP_TOL})")
    if sp and ep:
        v["greedy_probe_ids_same"] = {k: sp["ids"].get(k) == ep["ids"].get(k) for k in sp["ids"]}
    if srv is not None:
        v["fails"] += srv["fails"]
        v["reuse"] = srv.get("reuse")
        v["chat_turns"] = srv.get("chat_turns")
        v["pool_pressure"] = srv.get("pool_pressure")
        v["branches"] = (srv.get("reuse") or {}).get("branches")
        v["busy"] = srv.get("busy")
        v["copies"] = srv.get("copies")
        v["releases"] = srv.get("releases")
        v["release_docs"] = srv.get("release_docs")
        v["follow"] = srv.get("follow")
        v["longest_gaps_s"] = srv.get("longest_gaps_s")
        v["captures"] = srv.get("captures")
        rr = srv.get("recordings") or {}
        v["recordings"] = {k: rr.get(k) for k in ("lines", "at_open", "first_uses", "re_recorded")}
    v["ok"] = not v["fails"]
    return v


def plan() -> list:
    return [(t, kind, e["id"]) for t, kind, e in SCHEDULE]


def entries():
    """every doc / chat entry of SCHEDULE (seq / branch steps flattened) and the pressure phase's"""
    for t, kind, e in SCHEDULE:
        xs = e["steps"] if kind == "seq" else ((e["primer"],) + tuple(e["branches"]) if kind in ("branch", "busy")
                                               else (e,))
        for x in xs:
            yield t, ("chat" if kind == "chat" else "doc"), x
    for x in PRESS + (PRESS_WAIT, FOLLOW, BUSY_SOLO):
        yield None, "doc", x


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="nc95")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--server-log", help="the server's log (nc95 counters lines); none: client rules only")
    ap.add_argument("--seed", type=int, default=1225)
    ap.add_argument("--timeout", type=float, default=1800.0, help="per request (s): a hang fails it")
    ap.add_argument("--poll-s", type=float, default=5.0)
    ap.add_argument("--time-scale", type=float, default=1.0,
                    help="schedule times, chat gaps and cancel times x this (dry runs against a fake server: < 1)")
    ap.add_argument("--plan", action="store_true", help="print the schedule and the prompts' sizes, send nothing")
    a = ap.parse_args(argv)
    prompts = json.load(open(a.prompts))
    have = {x["id"]: len(x["tokens"]) for x in prompts}
    need = {e["prompt"] for _, _, e in entries()} | set(PROBE) | {DRAIN["prompt"]}
    missing = sorted(need - set(have))
    if missing:
        print(f"prompts missing: {missing}", flush=True)
        return 2
    if a.plan:
        for t, kind, eid in plan():
            print(f"{t:5d} s {kind:4s} {eid}", flush=True)
        print("sizes", {k: have[k] for k in sorted(need)}, flush=True)
        return 0
    run = Run(a, prompts)

    def term(signum, frame):  # job_multi.sh TERMs the client when the server exits: keep the verdict
        raise Terminated(f"signal {signum}")

    signal.signal(signal.SIGTERM, term)
    stopped = None
    try:
        run.run()
    except (Terminated, KeyboardInterrupt) as e:
        stopped = str(e) or type(e).__name__
    finally:
        run.stop.set()
    return report(a, run, stopped)


class Terminated(BaseException):  # (not caught by the request readers' "except Exception")
    pass


def report(a, run, stopped) -> int:
    """the verdict and the output file, whatever state the run ended in"""
    out = run.out
    out["health_failures"] = run.health_fail
    out["metrics"] = run.metrics
    t0 = run.t0
    with run.lock:
        recs = list(run.recs)
    ends = {ph: max((r["end"] for r in recs if r.get("phase") == ph and r.get("end")), default=None)
            for ph in ("start", "end")}
    srv = None
    if a.server_log:
        if stopped is None:
            time.sleep(2.0)  # the last request's counters line
        try:
            srv = server_checks(open(a.server_log, errors="replace").read(), ends["start"], ends["end"], recs,
                                busy_sent=out.get("busy_branch_sent"))
        except OSError as e:
            srv = {"fails": [f"server log: {e}"]}
    v = verdict(out, recs, srv, dead=run.dead, stopped=stopped)
    for r in recs:
        r["why"] = check(r)
        r["warn"] = warnings(r)
        r["n_chunks"] = len(r.get("times") or [])
        r["max_gap_s"] = max_gap(r)
        ts = r.get("times") or []
        r["gaps_top"] = [(round(y - x, 3), time.strftime("%H:%M:%S", time.gmtime(x)) + f".{int(x % 1 * 1000):03d}")
                         for x, y in sorted(zip(ts, ts[1:]), key=lambda q: q[0] - q[1])[:3]]
        for k in ("sent", "first", "end"):
            if isinstance(r.get(k), float) and r[k] > 1e9:
                r[k] = round(r[k] - t0, 3)
        r.pop("times", None)
    json.dump({"args": vars(a), "verdict": v, "server": srv,
               "probes": {k: out.get(k) for k in ("start_probes", "end_probes")}, "metrics": run.metrics,
               "wall_s": out.get("wall_s"), "requests": recs}, open(a.out, "w"), indent=1)
    print("n38 soak", "PASS" if v["ok"] else "FAIL", json.dumps({k: v[k] for k in v if k != "unexpected"})[:3000],
          json.dumps(v["unexpected"])[:2000], flush=True)
    return 0 if v["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
