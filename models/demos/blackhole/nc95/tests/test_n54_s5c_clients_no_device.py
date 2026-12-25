# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N54 s5c (the S2 merge gate's served job): the gate's own client calls off the cards, as tests/
test_n54_s5_clients_no_device.py for run 5b.

n35_turns.main() runs the exact client argv of validation/nc95-n54-gate/s2_merge_gate.sh (job_multi.sh's N35_PLAN hook:
the plan file in N54_S5C_PLAN, which the gate's preflight passes; without it the client test is skipped, the gate
requires it to pass with no skip) against a fake completion server whose lines use the core's own formats: a and c
alone (whole prompts), C's reply stalled once at token 717 by A's release during decode; dl: dshort streams, idleB
is sent once dshort has streamed 50 tokens (--follow-after: a real thread waiting on the stream) and loads in 13
chunks while dshort keeps streaming; d1 / l1 alone, the same greedy ids. Then tools/n54_s5c_check.main on the files
written must pass; and with dshort's reply ending before idleB's first token, or idleB sent before 50 tokens, it
must fail. Opens no device, no server.
"""

import json
import os
import random
import sys
import threading
import time
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import n35_serve_gate as G  # noqa: E402
import n35_turns as T  # noqa: E402
import n54_s5c_check as C5  # noqa: E402
import test_n54_s5_clients_no_device as S5  # noqa: E402

NAMES = ["a", "c", "dl", "d1", "l1"]
CHUNK = 8192


class FakeServer:
    def __init__(self, log, prompts, short_d=False):
        self.log, self.short_d = log, short_d
        self.P = {p["id"]: p["tokens"] for p in json.load(open(prompts))}
        self.lock = threading.Lock()
        self.lane = {}  # conv -> lane
        with open(log, "w") as f:
            f.write(S5.LAUNCH + "\n" + S5.POOL_OPEN + "\n" + S5.FIT + "\n")

    def _w(self, s):
        with self.lock:
            with open(self.log, "a") as f:
                f.write(s)

    def _conv(self, toks):
        return next(k for k, v in self.P.items() if v == toks)

    def completion(self, url, model, p, max_new, temperature, seed=None, stream=False, fields=None, on_event=None,
                   times=False):
        toks = list(p["tokens"])
        conv = self._conv(toks)
        n_out = (fields or {}).get("max_tokens", max_new)
        if self.short_d and conv == "dshort":
            n_out = 60  # ends before the load does: the check must see it
        rnd = random.Random(hash(tuple(toks)))
        ids = [rnd.randrange(3, 100000) for _ in range(n_out)]
        t0 = time.perf_counter()
        lane = {"idleA": 0, "growC": 1, "dshort": 0, "idleB": 1}[conv]
        concurrent = on_event is not None or (conv == "idleB" and self.lane.get("dshort_live"))
        pd = {"mode": "cold", "start": 0, "drafter": "ok", "copies": {"gdp_d2h": [777.0, 1.3]}}
        if conv in self.lane:  # the lone repeats: from the lane's own prompt point
            pd = {"mode": "lane", "start": len(toks) - 1, "drafter": "ok", "copies": {"kv_rows_verify": [0.0, 0.4]}}
        chunks = None
        if concurrent and conv == "idleB":
            ends = list(range(CHUNK, len(toks), CHUNK))
            for j, e in enumerate(ends):
                time.sleep(0.01)  # a chunk; dshort's thread keeps streaming meanwhile
                self._w(S5._line("nc95_vllm_core.py", "nc95 chunked prefill: lane", lane, 1, j + 1, e, len(toks), 1.6))
            chunks = len(ends) + 1
        self._w(S5._prefill(lane, 0 if lane == 0 else 1, len(toks), pd, chunks))
        self.lane[conv] = lane
        arr, sent = [], 0
        if conv == "dshort" and on_event is not None:  # streams in real time while idleB loads
            self.lane["dshort_live"] = True
            while sent < n_out:
                time.sleep(0.003)
                k = min(2, n_out - sent)
                t = time.perf_counter() - t0
                arr.append([t, k])
                on_event(t, {"choices": [{"token_ids": ids[sent: sent + k]}]})
                sent += k
            self.lane["dshort_live"] = False
        else:
            t = time.perf_counter() - t0
            while sent < n_out:
                k = min(3, n_out - sent)
                gap = 0.02
                if conv == "growC" and sent < 717 <= sent + k:
                    gap = 0.9  # A's release during this decode step
                    self._w(S5._line("nc95_vllm.py", "nc95 shared KV pool: idle lane", 0, len(self.P["idleA"]) + 63,
                                     0.9, "decode", 0.48, 0.42))
                t += gap
                arr.append([t, k])
                sent += k
        return {"ids": ids, "ttft_s": arr[0][0], "decode_tok_s": 60.0, "t_send": t0, "arrivals": arr}

    def close(self):
        st = {"ensure": 6, "grown": 120, "admits": 6, "finishes": 6, "cow": 0, "evict_clean": 0, "sync_spill": 0,
              "sync_spill_rows": 0, "sync_spill_s": 0.0, "dropped_unclean": 0, "dry": 0, "soft_taken": 0,
              "extent_breaks": 0, "trickle_rows": 0, "idle_release": 1, "idle_release_blocks": 49,
              "idle_release_rows": 100063, "idle_release_s": 0.9, "extents": {"runs": 6}}
        self._w(S5._line("nc95_vllm.py", "nc95 shared KV pool: %s", st))


def _plan():
    p = os.environ.get("N54_S5C_PLAN")
    if not p:
        pytest.skip("N54_S5C_PLAN not set (the S2 merge gate's preflight passes its client plan)")
    steps = [json.loads(ln) for ln in open(p) if ln.strip()]
    assert [s["step"].split(":", 2)[1:] for s in steps] == [["turns", n] for n in NAMES], steps
    for s in steps:
        assert s["argv"][:2] == ["python3", "models/demos/blackhole/nc95/tools/n35_turns.py"], s
    return steps[0]["step"].split(":")[0], steps


def _run(tmp_path, monkeypatch, **kw):
    tag, steps = _plan()
    out = tmp_path / "v"
    out.mkdir()
    log = out / f"serve_{tag}.log"
    srv, prompts, rcs = None, None, {}
    monkeypatch.setattr(T, "hand_back_errors", lambda path, since=0: G.hand_back_errors(path, since, settle_s=0))
    for s in steps:
        argv = list(s["argv"][1:])
        for flag in ("--out", "--server-log"):
            j = argv.index(flag)
            argv[j + 1] = str(out / Path(argv[j + 1]).name)
        prompts = argv[len(argv) - 1 - argv[::-1].index("--prompts") + 1]
        if srv is None:
            srv = FakeServer(log, prompts, **kw)
            monkeypatch.setattr(T, "completion", srv.completion)
        monkeypatch.setattr(sys, "argv", argv)
        rcs[s["step"].split(":")[2]] = T.main()
    srv.close()
    monkeypatch.setattr(C5, "V", str(out))
    monkeypatch.setattr(C5, "TAG", tag)
    monkeypatch.setattr(C5, "PROMPTS", prompts)
    return rcs, C5.main(), out, tag


def test_gate_clients_on_the_fake_server(tmp_path, monkeypatch):
    rcs, ok, out, tag = _run(tmp_path, monkeypatch)
    assert rcs == {n: 0 for n in NAMES}, rcs
    dl = json.loads((out / f"turns_{tag}_dl.json").read_text())["turns"]
    D, L = dl["dshort"][0], dl["idleB"][0]
    sent_before = sum(n for t, n in D["arrivals"] if D["t_send"] + t < L["t_send"])
    assert sent_before >= 50  # --follow-after 50: idleB went out once dshort had streamed 50 tokens
    assert L["prefill_chunks"] == 13 and D["prefill_chunks"] is None
    assert ok


def test_check_fails_when_the_decoding_stream_ends_before_the_load(tmp_path, monkeypatch):
    rcs, ok, _, _ = _run(tmp_path, monkeypatch, short_d=True)
    assert not ok
