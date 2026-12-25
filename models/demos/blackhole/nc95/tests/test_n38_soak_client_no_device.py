# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""N38 served soak client (tools/n38_soak_client): its whole main path against a fake OpenAI-style server that streams
token chunks (the reply carries the request's code word: the prompt's, or the chat turn's), refuses prompts over the
per-stream limit with a 400, serves /health and /metrics and writes an "nc95 prefill" line per prefill (a chat's later
turn and the reuse prompt not cold) and an "nc95 counters" line per request end into a fake server log; the verdict's
rules on good and bad runs: drift, a live pool, swapped replies, no reuse, an empty assistant turn, a dead server, a
recording after the open, hand-back errors, a long pause in a reply, a restore at the wrong row; the chat-turn table
(an "nc95 request done" line per request)."""

import json
import os
import re
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from models.demos.blackhole.nc95.tools import n38_soak_client as SC

LIMIT = 262_080


class Fake:
    def __init__(self, log_path, codes, drift_gb=0.0, live_after=0, chunk_s=0.004, swap=False, cold=False,
                 empty_chat=False, die_after=None, recapture=False, hand_back_errors=0, pause=None, bad_restore=False,
                 no_press=False, solo_diff=False, cold_branch=False, no_release=False, bad_policy=False):
        self.log_path, self.codes, self.drift_gb, self.live_after = log_path, codes, drift_gb, live_after
        self.chunk_s, self.swap, self.cold, self.empty_chat, self.die_after = chunk_s, swap, cold, empty_chat, die_after
        self.recapture, self.hand_back_errors, self.pause, self.bad_restore = recapture, hand_back_errors, pause, \
            bad_restore
        self.no_press, self.solo_diff, self.cold_branch = no_press, solo_diff, cold_branch
        self.no_release, self.bad_policy = no_release, bad_policy
        self.seen = {}  # first prompt token -> times served (bsy, then bsy_solo)
        self.lock, self.n, self.requests, self.srv = threading.Lock(), 0, 0, None
        open(log_path, "w").close()
        for i, (dec, key) in enumerate((("SpecDecoder#0@[0]", "a"), ("SpecDecoder#0@[0]", "b"),
                                        ("SpecDecoder#1@[1]", "a"))):
            self.recording(dec, key, i + 1, None)
        self.log("nc95: serving open {'seg': 8192, 'record': {'0:SpecDecoder': {'keys': ['a', 'b'], 'captures': 2, "
                 "'s': 0.6}, '1:SpecDecoder': {'keys': ['a'], 'captures': 1, 's': 0.2}}, 'record_blocks': {'lanes': [0]}}")
        self.log("nc95 recording: open done, 3 recorded at the open")
        self.first_use = False

    def recording(self, dec, key, n, since, evicted=()):
        self.log("nc95 recording: " + json.dumps({"t": time.time(), "dec": dec, "key": key, "s": 0.3, "trace_mb": 11.5,
                                                   "region_mb": 40.0, "n": n, "since_open": since,
                                                   "evicted": [list(e) for e in evicted]}))

    def log(self, line):
        if line.startswith("INFO "):  # the server's format: date and UTC time first (follow_check reads the time)
            line = f"(EngineCore pid=1) INFO 12-25 {time.strftime('%H:%M:%S', time.gmtime())} [x.py:1] " + line[5:]
        with self.lock, open(self.log_path, "a") as f:
            f.write(line + "\n")

    def counters_line(self):
        with self.lock:
            self.n += 1
            n = self.n
        c = {"t": time.time(), "lane": 0, "prefix": {"store_mb": 10.0 * n, "hand_back_errors": self.hand_back_errors},
             "pool": {"blocks": 256, "live": self.live_after + 8, "busy": self.live_after, "idle": 3, "free": 250, "dry": 0, "idle_release": 2,
                      "idle_release_blocks": 0 if self.no_press else 40, "idle_release_s": 0.1, "sync_spill": 0},
             "residency": {"mismatch": 0, "capture_failed": 0, "captures": 3 + (self.recapture and n > 12),
                           "evicted": int(self.recapture and n > 12)},
             "expert_cache": {"hits": 9, "misses": 1, "dropped": 0, "passes": 1},
             "dram": {"free_gb": 1.83 - (self.drift_gb if n > 12 else 0.0), "largest_gb": 1.81},
             "rss_mb": 50_000 + 10 * n}
        self.log(f"INFO nc95 counters: {json.dumps(c)}")

    def handler(self):
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path == "/health":
                    body = b""
                else:
                    body = (b'vllm:num_requests_running{model_name="nc95"} 4.0\n'
                            b'vllm:num_requests_waiting{model_name="nc95"} 1.0\n')
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                with fake.lock:
                    fake.requests += 1
                    k = fake.requests
                if fake.die_after is not None and k > fake.die_after:
                    threading.Thread(target=fake.srv.shutdown, daemon=True).start()
                    self.connection.close()
                    return
                b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                chat = self.path.endswith("/chat/completions")
                if chat:
                    P = sum(len(m["content"]) for m in b["messages"]) // 4
                    m = SC.CODE_RE.findall(b["messages"][-1]["content"])
                    code = f"{m[-1][0]}-{m[-1][1]}" if m else ""
                    reuse = len(b["messages"]) > 1 and not fake.cold
                    if any(x["role"] == "assistant" and not x["content"] for x in b["messages"]):
                        self.send_response(400)  # mistral_common refuses an empty assistant message
                        self.end_headers()
                        return
                else:
                    P = len(b["prompt"])
                    code = fake.codes.get(b["prompt"][0], "")
                    reuse = fake.codes.get(("reuse", b["prompt"][0])) and not fake.cold
                restore = fake.codes.get(("restore", b["prompt"][0])) if not chat else None
                if not chat:
                    with fake.lock:
                        nth = fake.seen[b["prompt"][0]] = fake.seen.get(b["prompt"][0], 0) + 1
                    if fake.cold_branch and fake.codes.get(("branch", b["prompt"][0])) == "bsy_b2":
                        reuse = False
                tid = 8 if (not chat and fake.solo_diff and fake.codes.get(("busy", b["prompt"][0])) and nth == 2) else 7
                if P + 1 > LIMIT:
                    body = b'{"error": "too long"}'
                    self.send_response(400)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if not chat and b.get("logprobs") and not fake.first_use:  # a plain lane's first host step
                    fake.first_use = True
                    fake.recording("Decoder#9@[3]", "(4096, 'h')", 4, 1)
                if fake.recapture and not chat and b.get("presence_penalty"):  # run 1: an open key again, no eviction
                    fake.recording("SpecDecoder#0@[0]", "a", 5, 2)
                if fake.swap and code:
                    code = "AMBER-999"
                rel = fake.codes.get(("release_on", b["prompt"][0])) if not chat and not fake.no_release else None
                if rel is not None and nth < rel[2]:  # (d200k: not its traffic run)
                    rel = None
                if rel is not None:  # the pool takes back an idle lane for this prompt (run 4's forced releases)
                    need, free, idle = rel[3:]
                    if fake.bad_policy:  # a lane that was not idle longest, and with enough free blocks
                        idle, free = list(reversed(idle)), need
                    fake.log(f"INFO nc95 shared KV pool: idle lane {rel[0]} released for another stream ({rel[1]} rows "
                             "to the host) in 0.400 s during prefill (copies 0.300 s, verify 0.000 s); need "
                             f"{need} blocks, {free} free, idle lanes oldest first {idle}")
                mode = (fake.codes.get(('mode', b['prompt'][0])) or 'own') if reuse and not chat else 'own' if reuse else 'cold'
                cps = ", 'copies': {'kv_copy_d2h': [42.0, 0.012], 'kv_rows_h2d': [42.0, 0.007]}" if mode == "copy" else ""
                fake.log(f"INFO nc95 prefill: lane 0 slot 0, {P} tokens, spec (greedy), seed 1, 0.1 s, prefix "
                         f"{{'mode': '{mode}', "
                         f"'start': {(restore - fake.bad_restore) if restore else P // 2 if reuse else 0}{cps}}}")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                time.sleep(0.05 + P * 1e-6)
                mx = b["max_tokens"]
                n = mx if b.get("ignore_eos") or mx >= 2000 else min(mx, 40)
                js = chat and (b.get("response_format") or {}).get("type") == "json_object"
                words = [] if (chat and fake.empty_chat) else ([code + "\n"] if code else [])
                if js:
                    words = list(json.dumps({"code": code, "a": 1}))
                done = 0
                try:
                    while done < n:
                        k = min(2, n - done)
                        piece = "".join(words[:k]) if words else ("" if chat and fake.empty_chat else "ab"[:k])
                        del words[:k]
                        if chat:
                            ch = {"delta": {"content": piece} if piece else {"reasoning_content": "hm"}}
                        else:
                            ch = {"text": piece, "token_ids": [tid] * k}
                            if b.get("logprobs"):
                                ch["logprobs"] = {"tokens": ["x"] * k}
                        done += k
                        if done >= n or (js and not words):
                            ch["finish_reason"] = "length" if done >= mx else "stop"
                            n = done
                        self.wfile.write(f"data: {json.dumps({'choices': [ch]})}\n\n".encode())
                        self.wfile.flush()
                        time.sleep(fake.chunk_s)
                        if fake.pause and code == fake.pause[0] and done == 4:
                            time.sleep(fake.pause[1])
                    u = {"choices": [], "usage": {"completion_tokens": n, "prompt_tokens": P}}
                    self.wfile.write(f"data: {json.dumps(u)}\n\ndata: [DONE]\n\n".encode())
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                fake.counters_line()
                fake.log(f"INFO nc95 request done: {{'lane': 0, 'mode': 'spec', 'kind': 'device', 'prompt': {P}, "
                         f"'emitted': {n}, 'committed': {n}, 'device_steps': {max(1, n // 2)}, 'wall_s': 0.1}}")

        return H


@pytest.fixture
def prompts(tmp_path):
    ids = sorted({e["prompt"] for _, _, e in SC.entries()} | set(SC.PROBE) | {SC.DRAIN["prompt"]})
    size = {"over": 262_400, "d250k": 249_004, "d200k": 199_533, "d120k_a": 3100, "d120k_b": 3400, "d120k_c": 3700,
            "d100k": 4600}
    out, codes = [], {}
    for i, pid in enumerate(ids):
        code = None if pid == "over" else SC.code_word(pid)
        toks = [1000 + i] * size.get(pid, 3000 if not pid.startswith("q") else 60)
        codes[1000 + i] = code or ""
        if pid in ("d32k_a_q2", "share_ext", "d120k_a"):
            codes[("reuse", 1000 + i)] = True
        if pid in ("d120k_a", "d120k_b", "d120k_c", "d100k"):  # (from the host: their traffic run's image)
            codes[("reuse", 1000 + i)] = True
            codes[("mode", 1000 + i)] = "host"
        if pid == "d250k":  # PRESS_WAIT releases d120k_b's lane (prompt + its 600-token reply)
            codes[("release_on", 1000 + i)] = (1, 3400 + 600, 1, 122, 25, [1, 0])
        if pid == "d200k":  # the drain releases d250k's (prompt + 40)
            codes[("release_on", 1000 + i)] = (0, 249_004 + 40, 2, 98, 25, [0, 2])
        if pid == "bsy":
            codes[("busy", 1000 + i)] = True
        if pid.startswith(("brs_b", "bsy_b")):  # run 3/4 branches: one own (brs) / copy then host
            codes[("reuse", 1000 + i)] = True
            codes[("branch", 1000 + i)] = pid
            codes[("mode", 1000 + i)] = {"brs_b1": "own", "bsy_b1": "copy"}.get(pid, "host")
            toks = toks + [5] * (50 + int(pid[-1]) + (10 if pid.startswith("bsy") else 0))
        x = {"id": pid, "tokens": toks, "code": code, "doc": "" if pid.startswith("q") else "doc " * 50,
             "question": f"Q? Begin your answer with the code word {code} on its own line."}
        if pid == "share_ext":
            toks += [5] * 40
            x.update(code_ok=[SC.code_word("share")], restore_at=3000)
            codes[("restore", 1000 + i)] = 3000
        out.append(x)
    p = tmp_path / "prompts.json"
    p.write_text(json.dumps(out))
    return str(p), codes


def _run(tmp_path, prompts, monkeypatch, **fake_kw):
    path, codes = prompts
    monkeypatch.setattr(SC, "PROBE_MAX", 64)
    monkeypatch.setattr(SC, "LOG_SLACK_S", 0.02)
    monkeypatch.setattr(SC, "GAP_LIMIT_S", 1.0)
    log = tmp_path / "serve.log"
    fake = Fake(str(log), codes, **fake_kw)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), fake.handler())
    fake.srv = srv
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    out = tmp_path / "soak.json"
    try:
        rc = SC.main(["--url", f"http://127.0.0.1:{srv.server_address[1]}", "--prompts", path, "--out", str(out),
                      "--server-log", str(log), "--time-scale", "0.004", "--poll-s", "0.05", "--timeout", "60"])
    finally:
        srv.shutdown()
    return rc, json.load(open(out)), out


def test_the_whole_main_path_passes_on_a_good_server(tmp_path, prompts, monkeypatch):
    rc, d, out = _run(tmp_path, prompts, monkeypatch)
    v = d["verdict"]
    assert rc == 0, v
    by = {r["id"]: r for r in d["requests"]}
    assert by["over"]["status"] == 400 and by["q1_after_400"]["finish"] in ("stop", "length")
    assert by["d8k_b_cancel_decode"]["cancelled"] == "after_tokens"
    assert by["d64k_b_cancel_load"]["cancelled"] == "after_s" and by["q2_cancel_queued"]["queued_at_send"]
    assert [r["turn"] for r in d["requests"] if r["id"].startswith("chatA.")] == list(range(1, 10))
    assert by["chatA.t4"]["expect"] == "json"
    assert json.loads(by["chatA.t4"]["text"]) == {"code": SC.code_word("chatA.t4"), "a": 1}
    assert by["d8k_a_logprobs"]["logprobs"] == 40
    assert by["drain_d200k"]["phase"] == "drain" and v["step_1_live"]["ratio"] and v["step_4_live"]["ratio"]
    assert d["server"]["counter_lines"] == len(d["requests"]) - 1 and len(d["requests"]) == 74  # (the 400 never ran)
    assert set(v["reuse"]["expected"]) == {"d32k_a_q2_reuse", "share_ext"} | \
        {f"chatA.t{i}" for i in range(2, 10)} | {"chatB.t2", "chatB.t3", "chatC.t2"}
    assert v["release_docs"] == ["d120k_b", "d250k"] and by["press_followup"]["prompt"] == "d120k_b"
    assert v["follow"]["prefills"] and v["follow"]["prefills"][-1][0] == "host" and by["press_followup"]["expect"] == "code"
    assert all(len(r["gaps_top"]) <= 3 for r in d["requests"]) and by["bsy"]["gaps_top"]
    assert \
        set(v["branches"]) == {"brs_b1", "brs_b2", "brs_b3", "bsy_b1", "bsy_b2"}
    assert v["branches"]["bsy_b1"] == [["copy", 1530]] and v["busy"]["busy_at_send"] and v["busy"]["first_diff"] is None
    assert v["busy"]["ids"] == [600, 600] and v["busy"]["max_gap_after_send_s"] is not None
    assert v["copies"] == [{"lane": 0, "P": 3061, "start": 1530, "d2h": [42.0, 0.012], "h2d": [42.0, 0.007],
                            "spill_d2h": None, "d2h_gb_s": 3.5}]
    assert by["bsy_b1"]["sent"] < by["bsy"]["end"] and by["bsy_solo"]["phase"] == "drain"
    assert v["pool_pressure"]["idle_release_blocks"] == 40 and v["pool_pressure"]["min_free_blocks"] == 250
    assert v["preemptions"] == 0 and by["press_d250k_waits"]["phase"] == "pressure"
    assert by["brs_b2"]["sent"] > by["brs"]["end"]
    assert v["reuse"]["expected"]["share_ext"]["prefills"] == [["own", 3000]]
    assert len(v["chat_turns"]) == 14 and all(t["mode"] == "spec" and t["tok_per_step"] for t in v["chat_turns"].values())
    assert v["captures"] == {"open": 3, "first": 3, "last": 3, "after_open": 0}
    assert v["recordings"]["lines"] == 4 and v["recordings"]["at_open"] == 3 and not v["recordings"]["re_recorded"]
    assert [(x["dec"], x["since_open"]) for x in v["recordings"]["first_uses"]] == [("Decoder#9@[3]", 1)] and v["longest_gaps_s"][0][1] < 1.0
    assert by["chatA.t2"]["code"] == SC.code_word("chatA.t2")
    assert by["chatA.t2"]["text"].startswith(by["chatA.t2"]["code"])
    part = [json.loads(x) for x in open(str(out) + ".requests.jsonl")]
    assert len(part) == len(d["requests"]) and all("text" in r for r in part)


def test_drift_and_a_live_pool_fail_the_run(tmp_path, prompts, monkeypatch):
    rc, d, _ = _run(tmp_path, prompts, monkeypatch, drift_gb=0.05, live_after=3)
    assert rc == 1
    fails = " ".join(d["verdict"]["fails"])
    assert "DRAM free_gb drift" in fails and "pool busy blocks 3" in fails


def test_no_idle_release_under_pressure_fails(tmp_path, prompts, monkeypatch):
    rc, d, _ = _run(tmp_path, prompts, monkeypatch, no_press=True)
    assert rc == 1 and "pool pressure: no idle lane's blocks were taken back (idle_release_blocks 0)" in d["verdict"]["fails"]


def test_recording_hand_back_errors_a_long_pause_and_a_wrong_restore_fail(tmp_path, prompts, monkeypatch):
    rc, d, _ = _run(tmp_path, prompts, monkeypatch, recapture=True, hand_back_errors=1,
                    pause=(SC.code_word("q5"), 1.5), bad_restore=True)
    assert rc == 1
    fails = " ".join(d["verdict"]["fails"])
    assert "SpecDecoder#0@[0] a recorded again after the open without an eviction for room" in fails and "hand_back_errors 1" in fails
    assert "reply paused longer than 1.0 s: [('q5_short'" in fails
    assert "no prefix reuse where it must happen: ['share_ext']" in fails


def test_chat_turns_table():
    log = "\n".join("INFO nc95 request done: " + str(x) for x in (
        {"lane": 0, "mode": "plain", "kind": "device", "prompt": 100, "emitted": 40, "device_steps": 40},
        {"lane": 1, "mode": "plain", "kind": "device", "prompt": 200, "emitted": 30, "device_steps": 30},
        {"lane": 2, "mode": "spec", "kind": "device", "prompt": 300, "emitted": 60, "device_steps": 25}))
    recs = [{"id": "c.t1", "kind": "chat", "status": 200, "sent": 0.0, "end": 5.0,
             "usage": {"prompt_tokens": 100, "completion_tokens": 40}},
            {"id": "c.t2", "kind": "chat", "status": 200, "sent": 10.0, "end": 15.0,
             "usage": {"prompt_tokens": 200, "completion_tokens": 30}},
            {"id": "c.t3", "kind": "chat", "status": 200, "sent": 20.0, "end": 25.0,
             "usage": {"prompt_tokens": 300, "completion_tokens": 60}},
            {"id": "lp", "kind": "doc", "status": 200, "sent": 4.0, "end": 8.0, "body_extra": {"logprobs": 5}}]
    ct = SC.chat_turns(log, recs)
    assert ct["turns"]["c.t1"]["host_sampled_live"] == ["lp"] and ct["turns"]["c.t3"]["tok_per_step"] == 2.4
    assert ct["fails"] == ["c.t2: plain without a host-sampled neighbour"]


def test_swapped_replies_and_no_reuse_fail_the_run(tmp_path, prompts, monkeypatch):
    rc, d, _ = _run(tmp_path, prompts, monkeypatch, swap=True, cold=True)
    assert rc == 1
    fails = " ".join(d["verdict"]["fails"])
    assert "no prefix reuse where it must happen" in fails
    why = " ".join(w for ws in d["verdict"]["unexpected"].values() for w in ws)
    assert "another request's code word in the reply: ['AMBER-999']" in why


def test_an_answer_cut_in_its_reasoning_keeps_the_chat_going(tmp_path, prompts, monkeypatch):
    rc, d, _ = _run(tmp_path, prompts, monkeypatch, empty_chat=True)
    by = {r["id"]: r for r in d["requests"]}
    assert by["chatA.t1"]["history_placeholder"] is True and by["chatA.t2"]["status"] == 200  # (run 1's 400)
    assert "history placeholder (reply cut in its reasoning)" in d["verdict"]["warnings"]["chatA.t1"]


def test_a_dead_server_still_gets_a_verdict(tmp_path, prompts, monkeypatch):
    rc, d, out = _run(tmp_path, prompts, monkeypatch, die_after=14)
    assert rc == 1
    fails = " ".join(d["verdict"]["fails"])
    assert "the server went down" in fails
    assert len([json.loads(x) for x in open(str(out) + ".requests.jsonl")]) >= 14


def test_sigterm_writes_the_verdict(tmp_path, prompts, monkeypatch):
    def kill_soon():
        time.sleep(1.5)
        os.kill(os.getpid(), signal.SIGTERM)

    old = signal.getsignal(signal.SIGTERM)
    threading.Thread(target=kill_soon, daemon=True).start()
    try:
        rc, d, _ = _run(tmp_path, prompts, monkeypatch, chunk_s=0.02)
    finally:
        signal.signal(signal.SIGTERM, old)
    assert rc == 1 and any(f.startswith("client stopped (signal") for f in d["verdict"]["fails"]), d["verdict"]["fails"]


def test_check_rules():
    ok = {"expect": "ok", "status": 200, "finish": "length", "usage": {"completion_tokens": 10}, "max": 10}
    assert SC.check(ok) == []
    assert SC.check({**ok, "usage": {"completion_tokens": 9}})  # length below max
    assert SC.check({**ok, "finish": "abort"})
    assert SC.check({"expect": "400", "status": 200})
    assert SC.check({"expect": "400", "status": 400, "times": []}) == []
    assert SC.check({"expect": "cancel_load", "cancelled": "after_s", "times": [1.0]})  # a token came first
    assert SC.check({"expect": "json", "status": 200, "finish": "stop", "usage": {"completion_tokens": 3}, "max": 9,
                     "text": "not json"})
    assert SC.check({"expect": "logprobs", "status": 200, "finish": "stop", "usage": {"completion_tokens": 3},
                     "max": 9, "logprobs": 2})
    c = {**ok, "finish": "stop", "code": "OPAL-123"}
    assert SC.check({**c, "text": "OPAL-123\nfine"}) == []
    assert SC.check({**c, "text": "fine"})  # stopped by itself without its code word
    assert SC.check({**c, "finish": "length", "text": "fine"}) == [] and SC.warnings({**c, "finish": "length"})
    assert SC.check({**c, "text": "OPAL-123 and PIKE-456"})  # another request's word
    assert SC.check({**c, "text": "OPAL-123 and PIKE-456", "code_ok": ["PIKE-456"]}) == []  # (share_ext: share's)
    assert re.fullmatch(r"[A-Z]+-\d{3}", SC.code_word("x"))


def test_recordings_rule():
    def line(dec, key, since, evicted=()):
        return "nc95 recording: " + json.dumps({"t": 5.0, "dec": dec, "key": key, "s": 0.4, "trace_mb": 11.0,
                                                 "since_open": since, "evicted": [list(e) for e in evicted]})

    log = "\n".join([line("A", "k", None), line("B", "k", 1), line("C", "k", 2, evicted=[("A", "k")]),
                     line("A", "k", 3), line("B", "k", 4)])
    recs = [{"id": "r", "times": [1.0, 2.0, 6.5, 7.0]}]
    r = SC.recordings(log, recs)
    assert r["at_open"] == 1 and [x["dec"] for x in r["first_uses"]] == ["B", "C"]
    assert r["first_uses"][0]["gap_around"] == (4.5, "r")
    assert [x.get("after_eviction") for x in r["re_recorded"]] == [True, None]  # A after its eviction; B again: fails
    assert r["fails"] == ["B k recorded again after the open without an eviction for room"]


def test_a_chat_turn_may_quote_its_own_earlier_turns_code_words():
    """run 2: chatA's later turns quoted the code words of its earlier turns from the history (not mixed streams)"""
    t = {"expect": "ok", "status": 200, "finish": "stop", "usage": {"completion_tokens": 10}, "max": 10,
         "code": "OPAL-123", "code_ok": ["UMBER-251", "DELTA-433"]}
    assert SC.check({**t, "text": "OPAL-123 (as in UMBER-251 and DELTA-433)"}) == []
    assert SC.check({**t, "text": "OPAL-123 and PIKE-456"})  # another conversation's word still fails


def test_a_cold_busy_branch_fails_and_a_different_solo_reply_is_reported(tmp_path, prompts, monkeypatch):
    """run 4: every branch must restore (bsy_b2 cold here); bsy's greedy tokens vs bsy_solo's are reported, not a rule
    (the expert cache's state moves greedy text: r3_c_on_on, first diff at token 9 before any branch)"""
    rc, d, _ = _run(tmp_path, prompts, monkeypatch, solo_diff=True, cold_branch=True)
    assert rc == 1
    fails = d["verdict"]["fails"]
    assert any(f.startswith("branch bsy_b2 prefilled cold") for f in fails), fails
    assert not any("bsy_solo" in f for f in fails), fails
    assert d["verdict"]["busy"]["first_diff"] == 0 and "reported only" in d["verdict"]["busy"]["note"]


def test_no_forced_release_fails(tmp_path, prompts, monkeypatch):
    """run 4: the pressure phase must take back idle lanes (at least MIN_RELEASES)"""
    rc, d, _ = _run(tmp_path, prompts, monkeypatch, no_release=True)
    assert rc == 1
    assert any(f.startswith("idle-lane releases [] (rows []): fewer than 2") for f in d["verdict"]["fails"]), \
        d["verdict"]["fails"]


def test_a_release_against_the_pool_policy_fails(tmp_path, prompts, monkeypatch):
    """each release must be the idle lane used longest ago, while free < need (the line's logged reason)"""
    rc, d, _ = _run(tmp_path, prompts, monkeypatch, bad_policy=True)
    assert rc == 1
    bad = [f for f in d["verdict"]["fails"] if "breaks the policy" in f]
    assert len(bad) == 2, d["verdict"]["fails"]


def test_releases_parse_the_reason_and_old_lines():
    new = ("12-25 16:05:48 [x] nc95 shared KV pool: idle lane 2 released for another stream (123111 rows to the host) "
           "in 0.045 s during prefill (copies 0.045 s, verify 0.000 s); need 98 blocks, 25 free, idle lanes oldest "
           "first [2, 1, 3]\n")
    old = ("12-25 16:05:15 [x] nc95 shared KV pool: idle lane 3 released for another stream (123161 rows to the host) "
           "in 0.036 s during prefill (copies 0.036 s, verify 0.000 s)\n")
    got = SC.releases(old + new)
    assert got[0] == {"t": "16:05:15", "lane": 3, "rows": 123161, "s": 0.036, "during": "prefill"}
    assert got[1]["need"] == 98 and got[1]["free"] == 25 and got[1]["idle"] == [2, 1, 3] and got[1]["lane"] == 2
    _, f = SC.release_rule(got, [])
    assert len(f) == 1 and "no reason logged" in f[0]
