# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""N38 served soak client (tools/n38_soak_client): its whole main path against a fake OpenAI-style server that streams
token chunks, refuses prompts over the per-stream limit with a 400, serves /health and /metrics and writes an
"nc95 counters" line per request end into a fake server log; the verdict's rules on good and bad runs."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from models.demos.blackhole.nc95.tools import n38_soak_client as SC

LIMIT = 262_080


class Fake:
    def __init__(self, log_path, drift_gb=0.0, live_after=0, chunk_s=0.004):
        self.log_path, self.drift_gb, self.live_after, self.chunk_s = log_path, drift_gb, live_after, chunk_s
        self.lock, self.n, self.running = threading.Lock(), 0, 0
        open(log_path, "w").close()

    def counters_line(self):
        with self.lock:
            self.n += 1
            c = {"t": time.time(), "lane": 0, "prefix": {"store_mb": 10.0 * self.n},
                 "pool": {"blocks": 256, "live": self.live_after, "idle": 3, "free": 250, "dry": 0,
                          "idle_release": 2},
                 "residency": {"mismatch": 0, "capture_failed": 0}, "expert_cache": {"hits": 9, "misses": 1,
                                                                                     "dropped": 0, "passes": 1},
                 "dram": {"free_gb": 1.83 - (self.drift_gb if self.n > 12 else 0.0), "largest_gb": 1.81},
                 "rss_mb": 50_000 + 10 * self.n}
            with open(self.log_path, "a") as f:
                f.write(f"INFO nc95 counters: {json.dumps(c)}\n")

    def handler(self):
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path == "/health":
                    body = b""
                else:
                    body = (f'vllm:num_requests_running{{model_name="nc95"}} 4.0\n'
                            f'vllm:num_requests_waiting{{model_name="nc95"}} 1.0\n').encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                chat = self.path.endswith("/chat/completions")
                P = len(b["prompt"]) if not chat else sum(len(m["content"]) for m in b["messages"]) // 4
                if P + 1 > LIMIT:
                    body = b'{"error": "too long"}'
                    self.send_response(400)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                time.sleep(0.05 + P * 1e-6)
                mx = b["max_tokens"]
                n = mx if b.get("ignore_eos") or mx >= 1000 else min(mx, 40)
                js = chat and (b.get("response_format") or {}).get("type") == "json_object"
                pieces = list('{"a": 1}') if js else None
                done = 0
                try:
                    while done < n:
                        k = min(2, n - done)
                        if chat:
                            text = "".join(pieces[:k]) if pieces else "ab"[:k]
                            if pieces:
                                del pieces[:k]
                            ch = {"delta": {"content": text}}
                        else:
                            ch = {"text": "x" * k, "token_ids": [7] * k}
                            if b.get("logprobs"):
                                ch["logprobs"] = {"tokens": ["x"] * k}
                        done += k
                        if done >= n or (js and not pieces):
                            ch["finish_reason"] = "length" if done >= mx else "stop"
                            n = done
                        self.wfile.write(f"data: {json.dumps({'choices': [ch]})}\n\n".encode())
                        self.wfile.flush()
                        time.sleep(fake.chunk_s)
                    u = {"choices": [], "usage": {"completion_tokens": n}}
                    self.wfile.write(f"data: {json.dumps(u)}\n\ndata: [DONE]\n\n".encode())
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                fake.counters_line()

        return H


@pytest.fixture
def prompts(tmp_path):
    ids = {e["prompt"] for _, _, e in SC.SCHEDULE} | set(SC.PROBE) | {SC.DRAIN["prompt"]}
    size = {"over": 262_400, "d250k": 249_004, "d200k": 199_533}
    out = [{"id": i, "tokens": [1] * size.get(i, 3000 if not i.startswith("q") else 60),
            "doc": "" if i.startswith("q") else "doc " * 50, "question": "Q?"} for i in sorted(ids)]
    p = tmp_path / "prompts.json"
    p.write_text(json.dumps(out))
    return str(p)


def _run(tmp_path, prompts, monkeypatch, **fake_kw):
    monkeypatch.setattr(SC, "PROBE_MAX", 64)
    monkeypatch.setattr(SC, "LOG_SLACK_S", 0.02)
    log = tmp_path / "serve.log"
    fake = Fake(str(log), **fake_kw)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), fake.handler())
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    out = tmp_path / "soak.json"
    try:
        rc = SC.main(["--url", f"http://127.0.0.1:{srv.server_address[1]}", "--prompts", prompts, "--out", str(out),
                      "--server-log", str(log), "--time-scale", "0.004", "--poll-s", "0.05", "--timeout", "60"])
    finally:
        srv.shutdown()
    return rc, json.load(open(out))


def test_the_whole_main_path_passes_on_a_good_server(tmp_path, prompts, monkeypatch):
    rc, d = _run(tmp_path, prompts, monkeypatch)
    v = d["verdict"]
    assert rc == 0, v
    by = {r["id"]: r for r in d["requests"]}
    assert by["over"]["status"] == 400 and by["q1_after_400"]["finish"] in ("stop", "length")
    assert by["d8k_b_cancel_decode"]["cancelled"] == "after_tokens"
    assert by["d64k_b_cancel_load"]["cancelled"] == "after_s" and by["q2_cancel_queued"]["queued_at_send"]
    assert [r["turn"] for r in d["requests"] if r["id"].startswith("chatA.")] == list(range(1, 10))
    assert by["chatA.t4"]["expect"] == "json" and json.loads(by["chatA.t4"]["text"]) == {"a": 1}
    assert by["d8k_a_logprobs"]["logprobs"] == 40
    assert by["drain_d250k"]["phase"] == "drain" and v["step_1_live"]["ratio"] and v["step_4_live"]["ratio"]
    assert d["server"]["counter_lines"] == len(d["requests"]) - 1 and len(d["requests"]) == 57 and d["metrics"]  # (the 400 never ran)


def test_drift_and_a_live_pool_fail_the_run(tmp_path, prompts, monkeypatch):
    rc, d = _run(tmp_path, prompts, monkeypatch, drift_gb=0.05, live_after=3)
    assert rc == 1
    fails = " ".join(d["verdict"]["fails"])
    assert "DRAM free_gb drift" in fails and "pool live blocks 3" in fails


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
