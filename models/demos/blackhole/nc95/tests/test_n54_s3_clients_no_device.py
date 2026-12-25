# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N54 S3b (the S3 merge gate's 4-stream served job): the gate's own client calls off the cards, as
tests/test_n54_s5c_clients_no_device.py for s5c.

n35_turns.main() runs the exact client argv of validation/nc95-n54-gate/s3_merge_gate.sh (job_multi.sh's N35_PLAN hook:
the plan file in N54_S3_PLAN, which the gate's preflight passes; without it the test is skipped, the gate requires it
to pass with no skip) against a fake completion server whose lines use the core's and the open's own formats: g4: s3lead
streams in real time, the other three are sent once it has streamed 30 tokens (--follow-after: real threads waiting on
the stream) and stream beside it; s3chunk loads in 2 chunks; s3lead ends first and the stream on lane 3 moves to lane 0
(a swap line); then each conversation alone, the same greedy ids. tools/n54_s3_check.main on the files written must
pass; with no swap logged, s3lead ending last, or a recording skipped at the open, it must fail. Opens no device, no
server.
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
import n54_s3_check as C3  # noqa: E402
import test_n54_s5_clients_no_device as S5  # noqa: E402

NAMES = ["g4", "1lead", "1short", "1chunk", "1code"]
CHUNK = 8192
POOL = 65536
LAUNCH = S5.LAUNCH.replace("max_num_seqs 2", "max_num_seqs 4").replace("131072 rows", f"{POOL} rows").replace(
    "shared by 2 streams", "shared by 4 streams")
POOL_OPEN = f"nc95 paged: shared pool open lanes 4 rows 40000 blocks {POOL // 2048 + 1} bs 2048 states 9"
KEYS = {"0:SpecDecoder": ["step_s", "chain_h"], "1:SpecDecoder:chain": ["chain_h"], "2:SpecDecoder:chain": ["chain_h"],
        "3:SpecDecoder:chain": ["chain_h"], "4:LaneSpecDecoder": ["step_s2"], "5:LaneSpecDecoder": ["step_s3"],
        "6:LaneSpecDecoder": ["step_s4"]}


def serving_open(skip=False):
    rec = {k: {"keys": v, "s": 0.5} for k, v in KEYS.items()}
    if skip:
        rec["5:LaneSpecDecoder"] = {"keys": [], "skipped": "10 key classes (NC95_DSA_RT_WIDTH=2 records at open)"}
    info = {"seg": 8192, "lanes": 4, "trace_resident": True, "rt_width": 2, "record": rec, "record_s": 3.5,
            "record_trace_mb": 150.2, "swap_warm": {"copies": 246, "tensors": 82, "s": 0.2}, "forbidden": True,
            "programs": 2900, "open_s": 300.0}
    return "nc95: serving open " + repr(info) + "\n"


class FakeServer:
    def __init__(self, log, prompts, no_swap=False, lead_last=False, skip=False):
        self.log, self.no_swap, self.lead_last = log, no_swap, lead_last
        self.P = {p["id"]: p["tokens"] for p in json.load(open(prompts))}
        self.lock = threading.Lock()
        self.seen = set()
        with open(log, "w") as f:
            f.write(LAUNCH + "\n" + POOL_OPEN + "\n" + S5.FIT + "\n" + serving_open(skip))

    def _w(self, s):
        with self.lock:
            with open(self.log, "a") as f:
                f.write(s)

    def completion(self, url, model, p, max_new, temperature, seed=None, stream=False, fields=None, on_event=None,
                   times=False):
        toks = list(p["tokens"])
        conv = next(k for k, v in self.P.items() if v == toks)
        n_out = (fields or {}).get("max_tokens", max_new)
        if self.lead_last and conv == "s3lead":
            n_out = 900
        ids = [random.Random(hash(tuple(toks))).randrange(3, 100000) for _ in range(n_out)]
        t0 = time.perf_counter()
        with self.lock:
            group = conv not in self.seen  # the first run of each conversation is g4's (the lone runs come after)
            self.seen.add(conv)
        lane = {"s3lead": 0, "s3short": 1, "s3chunk": 2, "s3code": 3}[conv] if group else 0
        pd = {"mode": "cold", "start": 0, "drafter": "ok", "copies": {}}
        if not group:  # the lone repeats: from the host / a lane's prompt point
            pd = {"mode": "host", "start": 2048 * (len(toks) // 2048), "drafter": "ok",
                  "copies": {"kv_rows_h2d": [12.0, 0.01], "kv_rows_verify": [0.0, 0.2]}}
        chunks = None
        if group and conv == "s3chunk":
            for j, e in enumerate(range(CHUNK, len(toks), CHUNK)):
                time.sleep(0.01)
                self._w(S5._line("nc95_vllm_core.py", "nc95 chunked prefill: lane", lane, lane, j + 1, e, len(toks), 1.6))
            chunks = -(-len(toks) // CHUNK)
        self._w(S5._prefill(lane, lane, len(toks), pd, chunks))
        arr, sent = [], 0
        while sent < n_out:
            time.sleep(0.002 if group else 0)
            k = min(2, n_out - sent)
            t = time.perf_counter() - t0
            arr.append([t, k])
            if on_event is not None:
                on_event(t, {"choices": [{"token_ids": ids[sent: sent + k]}]})
            sent += k
        if group and conv == "s3lead" and not self.no_swap:  # lane 0 freed with three streams live: lane 3 moves down
            self._w(S5._line("nc95_vllm_core.py", "nc95 packed lanes: lanes", 0, 3, 0.004))
        return {"ids": ids, "ttft_s": arr[0][0], "decode_tok_s": 60.0, "t_send": t0, "arrivals": arr}

    def close(self):
        st = {"ensure": 6, "grown": 40, "admits": 8, "finishes": 4, "cow": 0, "evict_clean": 0, "sync_spill": 0,
              "sync_spill_rows": 0, "sync_spill_s": 0.0, "dropped_unclean": 0, "dry": 0, "soft_taken": 0,
              "extent_breaks": 0, "trickle_rows": 0, "idle_release": 0, "swaps": 1, "extents": {"runs": 8}}
        self._w(S5._line("nc95_vllm.py", "nc95 shared KV pool: %s", st))


def _plan():
    p = os.environ.get("N54_S3_PLAN")
    if not p:
        pytest.skip("N54_S3_PLAN not set (the S3 merge gate's preflight passes its client plan)")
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
    for k, v in (("V", str(out)), ("TAG", tag), ("PROMPTS", prompts), ("POOL", POOL)):
        monkeypatch.setattr(C3, k, v)
    return rcs, C3.main(), out, tag


def test_gate_clients_on_the_fake_server(tmp_path, monkeypatch):
    rcs, ok, out, tag = _run(tmp_path, monkeypatch)
    assert rcs == {n: 0 for n in NAMES}, rcs
    g = json.loads((out / f"turns_{tag}_g4.json").read_text())["turns"]
    lead = g["s3lead"][0]
    for c in ("s3short", "s3chunk", "s3code"):  # --follow-after 30: sent once s3lead had streamed 30 tokens
        assert sum(n for t, n in lead["arrivals"] if lead["t_send"] + t < g[c][0]["t_send"]) >= 30, c
    assert g["s3chunk"][0]["prefill_chunks"] == 2 and g["s3lead"][0]["prefill_chunks"] is None
    assert ok


@pytest.mark.parametrize("kw", [{"no_swap": True}, {"lead_last": True}, {"skip": True}])
def test_check_fails_without_a_swap_a_first_end_or_a_recording(tmp_path, monkeypatch, kw):
    rcs, ok, _, _ = _run(tmp_path, monkeypatch, **kw)
    assert not ok
