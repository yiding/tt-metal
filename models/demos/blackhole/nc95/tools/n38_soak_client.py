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
3. drain: d250k (16 tokens) takes the idle lanes' blocks (idle releases), then the end probes (as 1).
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
  freed_unexpected / capture_failed 0, expert cache dropped 0, pool dry 0 and live 0 after the end probes; DRAM free
  and largest free block per card the same after the end probes as after the start probes (within 0.01 GB); engine
  RSS less the prefix store within RSS_TOL_MB of the start; no "Traceback", no program-cache miss, no "PoolDry",
  no "hand-back failed".
Every reply's text (content + reasoning) is kept in the output for reading.
Standard library only (job_multi.sh's clients run under the system python3).
"""

from __future__ import annotations

import argparse
import http.client
import json
import re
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

# (start s, kind, entry). kind: "doc" = /v1/completions with the prompt's token ids; "chat" = a multi-turn
# /v1/chat/completions conversation. entry: id (unique), prompt (soak_prompts id), max (max_tokens), expect, and
# optional fields: body (extra request fields), cancel ({"after_s": x} or {"after_tokens": k}), turns (chats).
CHAT_A_TURNS = (  # chatA: 9 turns on an 8k legal document; gap_s after the previous reply
    {"text": None, "max": 400, "gap_s": 0},
    {"text": "Which obligations in it fall on the weaker party? List them briefly.", "max": 300, "gap_s": 20},
    {"text": "Rewrite your previous answer as a numbered checklist.", "max": 300, "gap_s": 20},
    {"text": "Return the three most important obligations as a JSON object with keys \"obligations\" (a list of "
             "strings) and \"party\" (a string).", "max": 300, "gap_s": 20, "expect": "json",
     "body": {"response_format": {"type": "json_object"}}},
    {"text": "What would happen if one party ignored the notice clause?", "max": 400, "gap_s": 25},
    {"text": "Summarise our whole conversation in five sentences.", "max": 250, "gap_s": 25},
    {"text": "Give one question a lawyer should ask before signing.", "max": 120, "gap_s": 25,
     "body": {"temperature": 0.0}},
    {"text": "Now write a short plain-language summary for a teenager.", "max": 400, "gap_s": 25},
    {"text": "Thank you. Reply with a single closing sentence.", "max": 60, "gap_s": 25},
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
        {"text": None, "max": 500, "gap_s": 0},
        {"text": "Which of the paper's claims is weakest, and why?", "max": 400, "at": 330},
        {"text": "Suggest one experiment that would settle it, in one paragraph.", "max": 300, "at": 520})}),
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
         "max": 300, "gap_s": 0, "expect": "json", "body": {"response_format": {"type": "json_object"}}},
        {"text": "Now name a different city, same JSON format.", "max": 300, "gap_s": 60, "expect": "json",
         "body": {"response_format": {"type": "json_object"}}})}),
    (260, "doc", {"id": "d32k_a_greedy", "prompt": "d32k_a", "max": 300, "body": {"temperature": 0.0}}),
    (300, "doc", {"id": "q4_logprobs", "prompt": "q4", "max": 100, "expect": "logprobs", "body": {"logprobs": 5}}),
    (380, "doc", {"id": "d64k_a", "prompt": "d64k_a", "max": 800}),
    (420, "doc", {"id": "d120k_c", "prompt": "d120k_c", "max": 1000}),
    (450, "doc", {"id": "q5_short", "prompt": "q5", "max": 50}),
    (480, "doc", {"id": "d32k_b_penalty", "prompt": "d32k_b", "max": 300, "body": {"presence_penalty": 0.4}}),
    (560, "doc", {"id": "d64k_c_long_reply", "prompt": "d64k_c", "max": 2000}),
    (600, "doc", {"id": "q0_again", "prompt": "q0", "max": 100}),
    (640, "doc", {"id": "d8k_a_greedy", "prompt": "d8k_a", "max": 200, "body": {"temperature": 0.0}}),
)
PROBE = ("p2k_a", "p2k_b", "p2k_c", "p2k_d")
PROBE_MAX = 256
DRAIN = {"id": "drain_d250k", "prompt": "d250k", "max": 16}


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
    if exp == "logprobs" and n and rec.get("logprobs") != n:
        why.append(f"{rec.get('logprobs')} logprob entries for {n} tokens")
    return why


class Run:
    def __init__(self, a, prompts):
        self.a, self.p = a, {x["id"]: x for x in prompts}
        self.srv = Server(a.url, a.model, a.timeout)
        self.recs, self.lock, self.t0 = [], threading.Lock(), None
        self.metrics, self.health_fail, self.stop = [], [], threading.Event()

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
        while not self.stop.wait(self.a.poll_s):
            t = round(time.time() - self.t0, 1)
            try:
                st, _ = self.srv.get("/health")
                if st != 200:
                    self.health_fail.append((t, st))
            except OSError as e:
                self.health_fail.append((t, str(e)))
            try:
                self.metrics.append({"t": t, **self.metric_values()})
            except (OSError, ValueError):
                pass

    def doc(self, e, phase="traffic", seed=None):
        p = self.p[e["prompt"]]
        rec = self.new(id=e["id"], phase=phase, kind="doc", prompt=e["prompt"], P=len(p["tokens"]), max=e["max"],
                       expect=e.get("expect", "ok"), body_extra=e.get("body") or {}, cancel=e.get("cancel"),
                       ignore_eos=bool((e.get("body") or {}).get("ignore_eos")))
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
        return rec

    def scaled(self, cancel):
        """a cancel's after_s x --time-scale (dry runs against a fake server scale everything)"""
        if cancel and "after_s" in cancel:
            return {**cancel, "after_s": cancel["after_s"] * self.a.time_scale}
        return cancel

    def chat(self, e):
        p = self.p[e["prompt"]]
        msgs, prev_end = [], None
        for i, turn in enumerate(e["turns"]):
            if i:
                if "at" in turn:
                    self.sleep_until(turn["at"])
                else:
                    time.sleep(turn["gap_s"] * self.a.time_scale)
            text = turn["text"] if turn["text"] is not None else \
                (f"{p['doc']}\n\n{p['question']}" if p["doc"] else p["question"])
            msgs.append({"role": "user", "content": text})
            rec = self.new(id=f"{e['id']}.t{i + 1}", phase="traffic", kind="chat", prompt=e["prompt"], turn=i + 1,
                           max=turn["max"], expect=turn.get("expect", "ok"), body_extra=turn.get("body") or {},
                           after_prev_s=None if prev_end is None else round(time.time() - prev_end, 2))
            body = chat_body(self.a.model, list(msgs), turn["max"], seed_for(rec["id"], self.a.seed), turn.get("body"))
            self.srv.stream("/v1/chat/completions", body, rec)
            prev_end = rec["end"]
            if rec.get("status") != 200 or rec.get("error"):
                break
            msgs.append({"role": "assistant", "content": rec["text"]})

    def sleep_until(self, t):
        d = self.t_traffic + t * self.a.time_scale - time.time()
        if d > 0:
            time.sleep(d)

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
        self.t0 = time.time()
        poller = threading.Thread(target=self.poll, daemon=True)
        poller.start()
        self.probes("start_warm")  # (the expert cache adapts to the probes' routing before the measured round)
        out = {"start_probes": self.probes("start")}
        self.t_traffic = time.time()
        ths = []
        for t, kind, e in SCHEDULE:
            self.sleep_until(t)
            fn = self.chat if kind == "chat" else self.doc
            th = threading.Thread(target=fn, args=(e,), daemon=True)
            th.start()
            ths.append(th)
        for th in ths:
            th.join(self.a.timeout)
        self.doc(DRAIN, phase="drain")
        self.probes("end_warm")
        out["end_probes"] = self.probes("end")
        self.stop.set()
        out["wall_s"] = round(time.time() - self.t0, 1)
        return out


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


def server_checks(log_text: str, at_start: float | None, at_end: float | None) -> dict:
    """the server-side rules (module docstring); at_start / at_end: wall times after the start / end probes"""
    cs = counters(log_text)
    res = {"counter_lines": len(cs), "fails": []}
    f = res["fails"]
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
    if pool and pool.get("live", 0):
        f.append(f"pool live blocks {pool['live']} after the last request")
    res["last"] = last

    def at(t):
        before = [c for c in cs if t is None or c["t"] <= t + LOG_SLACK_S]
        return before[-1] if before else None

    s, e = at(at_start), at(at_end)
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
    return res


def verdict(out, recs, srv) -> dict:
    bad = {r["id"]: w for r in recs if (w := check(r))}
    v = {"requests": len(recs), "unexpected": bad, "health_failures": out.get("health_failures", []), "fails": []}
    if bad:
        v["fails"].append(f"{len(bad)} request(s) not as expected")
    if v["health_failures"]:
        v["fails"].append("health check failed")
    for n in ("1", "4"):
        a, b = out["start_probes"][n]["median_ms"], out["end_probes"][n]["median_ms"]
        r = None if not a or not b else round(b / a, 4)
        v[f"step_{n}_live"] = {"start_ms": a, "end_ms": b, "ratio": r}
        if r is None or abs(r - 1) > STEP_TOL:
            v["fails"].append(f"step time at {n} live: end/start {r} (tolerance {STEP_TOL})")
    si, ei = out["start_probes"]["ids"], out["end_probes"]["ids"]
    v["greedy_probe_ids_same"] = {k: si.get(k) == ei.get(k) for k in si}
    if srv is not None:
        v["fails"] += srv["fails"]
    v["ok"] = not v["fails"]
    return v


def plan() -> list:
    return [(t, kind, e["id"]) for t, kind, e in SCHEDULE]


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
    need = {e["prompt"] for _, _, e in SCHEDULE} | set(PROBE) | {DRAIN["prompt"]}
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
    out = run.run()
    out["health_failures"] = run.health_fail
    t0 = run.t0
    ends = {ph: max(r["end"] for r in run.recs if r.get("phase") == ph) for ph in ("start", "end")}
    srv = None
    if a.server_log:
        time.sleep(2.0)  # the last request's counters line
        srv = server_checks(open(a.server_log, errors="replace").read(), ends["start"], ends["end"])
    v = verdict(out, run.recs, srv)
    for r in run.recs:
        r["why"] = check(r)
        r["n_chunks"] = len(r.get("times") or [])
        for k in ("sent", "first", "end"):
            if r.get(k) is not None:
                r[k] = round(r[k] - t0, 3)
        r.pop("times", None)
    json.dump({"args": vars(a), "verdict": v, "server": srv, "probes": {k: out[k] for k in ("start_probes",
                                                                                        "end_probes")},
               "metrics": run.metrics, "wall_s": out["wall_s"], "requests": run.recs}, open(a.out, "w"), indent=1)
    print("n38 soak", "PASS" if v["ok"] else "FAIL", json.dumps({k: v[k] for k in v if k != "unexpected"}),
          json.dumps(v["unexpected"])[:2000], flush=True)
    return 0 if v["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
