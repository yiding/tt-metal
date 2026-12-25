# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N54 served run 5b: the queue's own client calls, off the cards (coordinator 12-25: every queue tool's own call
sequence runs off the cards first).

Run 5 (33bced0b) opened its server (198 s) and sent no request: n35_turns' --user-from defaulted to ctx32k, which
prompts_s5.json does not hold (KeyError); and the next fault was waiting: the core's prefill line of a chunked prompt
ends "prefix {...}, N chunks", n35_turns' PREFILL took "{...}, N chunks" as the prefix text, parse_prefix gave {} and
every turn read "no prefill line matched", and s2_check.py's ast.literal_eval raised on the same text.

Here n35_turns.main() runs the exact client argv lines of the queue (validation/nc95-n54-s2/s5b_queue.sh, through
job_multi.sh's N35_PLAN hook: `s5b_queue.sh --plan-only PLAN`, or the plan file in N54_S5_PLAN, which the queue's own
preflight passes) against a fake completion server whose log lines use the core's real formats (the format strings
are read out of tools/nc95_vllm_core.py and tools/nc95_vllm.py; the open lines are run 5's logged ones), chunked as
vLLM schedules a paged launch (8192-token chunks) and unchunked; then tools/n54_s2_check.py's main on the files it
wrote. At 33bced0b's n35_turns / s2_check.py both fail (the KeyError, then the chunk suffix); here both pass.
Opens no device, no server.
"""

import ast
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import n35_serve_gate as G  # noqa: E402
import n35_turns as T  # noqa: E402
import n54_s2_check as S2  # noqa: E402

V = Path("/data/q38fn-ws/validation/nc95-n54-s2")
QUEUE = V / "s5b_queue.sh"
POOL = int(os.environ.get("N54_S5_POOL", "131072"))
CHUNK, BS = 8192, 2048
NAMES = ["a", "c", "b", "a2", "b2"]

# run 5's open, as logged (serve_n54s5.log lines 1, 75, 80): the launch summary, the shared pool, the chunked-prefill fit
LAUNCH = ("nc95 vLLM launch: max_num_seqs 2, max_model_len 119809, MTP K=2, sampling defaults: temperature 1.0 top_p 1.0 "
          "min_p 0.005 (the view's generation_config.json; per-request values win, min_p included), prefill segment the "
          "model rule (free DRAM at open; logged), worker_l1_size 1394752 (kernel-config ring +64 KiB), prefix cache 1 "
          "(model-side; vLLM's off); paged KV pool of 131072 rows (NC95_KV_POOL_TOKENS) shared by 2 streams, vLLM's "
          "account = pool - 2558 rows per stream; chunked prefill (8192-token chunks while other requests run, 1 decode "
          "step per chunk; resident decode traces); parsers OFF (NC95_VLLM_PARSERS=0, test launch: thinking in content, "
          "no tool calls)")
POOL_OPEN = "nc95 paged: shared pool open lanes 2 rows 119904 blocks 65 bs 2048 states 9"
FIT = ("(EngineCore pid=1153704) INFO 12-25 07:31:13 [nc95_vllm.py:521] nc95: chunked prefill: largest free block with "
       "the table resident 1538.7 MB >= one pass 1048.6 MB")


def _fmt(rel, head):
    """the one logger call's format string in tools/`rel` that starts with `head` (adjacent literals are one Constant)"""
    found = []
    for n in ast.walk(ast.parse((TOOLS / rel).read_text())):
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("info", "warning")
                and n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str)
                and n.args[0].value.startswith(head)):
            found.append((n.args[0].value, n.lineno))
    assert len(found) == 1, (rel, head, found)
    return found[0]


def _line(rel, head, *args):
    f, ln = _fmt(rel, head)
    return f"(EngineCore pid=1153704) INFO 12-25 07:40:00 [{rel}:{ln}] " + (f % args) + "\n"


def _prefill(lane, slot, n, prefix, chunks):
    """the core's prefill_forward line; chunks None: a whole prompt (pa None), else ", N chunks" as the core adds it"""
    return _line("nc95_vllm_core.py", "nc95 prefill: lane", lane, slot, n, "spec", "greedy", None, 0.5, prefix,
                 "" if chunks is None else f", {chunks} chunks")


class FakeServer:
    """vLLM + the nc95 plugin as the five clients see them, in order a, c, b, a2 (2 turns), b2: the scripted lanes,
    modes and releases of the idle-lane example (s5_queue.sh's header), every line through the real formats"""

    def __init__(self, log, prompts, chunked):
        self.log, self.chunked, self.k = log, chunked, 0
        self.P = {p["id"]: p["tokens"] for p in json.load(open(prompts))}
        self.pos = {}  # lane -> rows the lane holds after its last request
        with open(log, "w") as f:
            f.write(LAUNCH + "\n" + POOL_OPEN + "\n" + FIT + "\n")

    def _release(self, f, lane, during):
        # the line's last argument: the pool's reason (N38, nc95_vllm._release_idle), as the server writes it
        f.write(_line("nc95_vllm.py", "nc95 shared KV pool: idle lane", lane, self.pos.pop(lane), 0.61, during, 0.2,
                      0.41, f"; need 13 blocks, 0 free, idle lanes oldest first [{lane}]"))

    def completion(self, url, model, p, max_new, temperature, seed=None, stream=False, fields=None):
        toks, k = list(p["tokens"]), self.k
        self.k += 1
        n = len(toks)
        gA = len(self.P["idleA"]) // 8192 * 8192
        gB = len(self.P["idleB"]) // 8192 * 8192
        # (lane, mode, start, release before the prefill, release during the decode)
        lane, mode, start, rel_pre, rel_dec = [
            (0, "cold", 0, None, None),       # a: idleA
            (1, "cold", 0, None, 0),          # c: growC beside idle A; its decode takes A's blocks
            (0, "cold", 0, 1, None),          # b: idleB takes idle C's
            (1, "host", gA, 0, None),         # a2 t0: idleA from the host takes idle B's
            (1, "own", self.pos.get(1), None, None),  # a2 t1: continues its lane
            (0, "host", gB, 1, None),         # b2: idleB from the host takes idle A's
        ][k]
        assert toks[: min(n, 64)] == self.P[["idleA", "growC", "idleB", "idleA", "idleA", "idleB"][k]][: min(n, 64)]
        if k != 4:
            assert n == len(self.P[["idleA", "growC", "idleB", "idleA", "idleA", "idleB"][k]])
        new = 3000 if (fields or {}).get("ignore_eos") else max_new
        with open(self.log, "a") as f:
            if rel_pre is not None:
                self._release(f, rel_pre, "prefill")
            chunks = None
            if self.chunked and n > CHUNK:  # vLLM schedules [0, n) in 8192-token chunks (its own prefix cache is off)
                ends = list(range(CHUNK, n, CHUNK))
                for j, e in enumerate(ends):
                    f.write(_line("nc95_vllm_core.py", "nc95 chunked prefill: lane", lane, 0, j + 1, e, n, 1.6))
                chunks = len(ends) + 1
            pd = {"mode": mode, "start": start, "drafter": "ok",
                  "copies": {"kv_rows_verify": [1152.0, 3.7], "kv_rows_h2d": [1132.4, 0.21]}}
            if chunks is not None:
                pd["shared_chunks"] = [[0, chunks]]
            f.write(_prefill(lane, 0, n, pd, chunks))
            if rel_dec is not None:
                self._release(f, rel_dec, "decode")
        self.pos[lane] = n + new - 1
        rnd = random.Random(hash(tuple(toks)))  # greedy: the same prompt gives the same ids
        return {"ids": [rnd.randrange(1, 100000) for _ in range(new)], "ttft_s": 2.0, "decode_tok_s": 60.0}

    def close(self):
        st = {"ensure": 6, "grown": 0, "admits": 6, "finishes": 6, "cow": 0, "evict_clean": 0, "sync_spill": 0,
              "sync_spill_rows": 0, "sync_spill_s": 0.0, "dropped_unclean": 0, "dry": 0, "soft_taken": 0,
              "extent_breaks": 0, "trickle_rows": 0, "idle_release": 4, "idle_release_blocks": 180,
              "idle_release_rows": 359962, "idle_release_s": 2.44, "extents": {"runs": 6}}
        with open(self.log, "a") as f:
            f.write(_line("nc95_vllm.py", "nc95 shared KV pool: %s", st))


def _plan(tmp_path):
    """the queue's client steps: N54_S5_PLAN (the queue's preflight), else `s5b_queue.sh --plan-only` (job_multi.sh's
    N35_PLAN hook in the queue's frozen workspace)"""
    p = os.environ.get("N54_S5_PLAN")
    if not p:
        if not QUEUE.exists():
            pytest.skip(f"{QUEUE} not present (validation tree)")
        p = str(tmp_path / "plan.jsonl")
        r = subprocess.run(["bash", str(QUEUE), "--plan-only", p], capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stdout + r.stderr
    steps = [json.loads(ln) for ln in open(p) if ln.strip()]
    assert [s["step"].split(":", 2)[1:] for s in steps] == [["turns", n] for n in NAMES], steps
    tag = steps[0]["step"].split(":")[0]
    for s in steps:
        assert s["argv"][0] == "python3" and s["argv"][1] == "models/demos/blackhole/nc95/tools/n35_turns.py", s
    return tag, steps


def _run_clients(tmp_path, monkeypatch, chunked):
    tag, steps = _plan(tmp_path)
    out = tmp_path / "v"
    out.mkdir()
    log = out / f"serve_{tag}.log"
    prompts = None
    srv = None
    monkeypatch.setattr(T, "hand_back_errors", lambda path, since=0: G.hand_back_errors(path, since, settle_s=0))
    rcs = {}
    for s in steps:
        argv = list(s["argv"][1:])
        for flag in ("--out", "--server-log"):  # the queue's validation paths -> this test's directory
            j = argv.index(flag)
            argv[j + 1] = str(out / Path(argv[j + 1]).name)
        assert argv[argv.index("--server-log") + 1] == str(log)
        prompts = argv[len(argv) - 1 - argv[::-1].index("--prompts") + 1]  # the last --prompts wins (argparse)
        if srv is None:
            srv = FakeServer(log, prompts, chunked)
            monkeypatch.setattr(T, "completion", srv.completion)
        monkeypatch.setattr(sys, "argv", argv)
        rcs[s["step"].split(":")[2]] = T.main()
    srv.close()
    turns = {n: json.loads((out / f"turns_{tag}_{n}.json").read_text()) for n in NAMES}
    return tag, out, prompts, rcs, turns


def _s2_check(monkeypatch, tag, out, prompts):
    monkeypatch.setattr(S2, "V", str(out))
    monkeypatch.setattr(S2, "TAG", tag)
    monkeypatch.setattr(S2, "POOL", POOL)
    monkeypatch.setattr(S2, "PROMPTS", prompts)
    return S2.main()


def test_server_prefills_reads_the_core_lines(tmp_path):
    """the core's line with and without ", N chunks": the prefix dict alone, the chunk count apart"""
    d = {"mode": "host", "start": 98304, "drafter": "ok", "copies": {"kv_rows_h2d": [1132.4, 0.21]}}
    log = tmp_path / "serve.log"
    log.write_text(_prefill(1, 0, 100000, d, 13) + _prefill(0, 1, 5000, d, None)
                   + _prefill(0, 0, 77, None, None).replace("seed None", "seed 7"))
    got = []
    for ln in G.log_lines(str(log)):
        m = T.PREFILL.search(ln.rstrip())
        assert m, ln
        got.append(T.prefill_tuple(m))
    assert got[0] == (1, 100000, 0.5, repr(d), 13) and T.parse_prefix(got[0][3]) == d
    assert got[1] == (0, 5000, 0.5, repr(d), None) and T.parse_prefix(got[1][3]) == d
    assert got[2][3] == "None" and T.parse_prefix(got[2][3]) == {}
    assert T.server_prefills(str(log), 0) == {7: got[2]}
    # a prefix text kept whole by the older tool still parses
    assert T.parse_prefix(repr(d) + ", 13 chunks") == d


@pytest.mark.parametrize("chunked", [True, False], ids=["chunked", "whole"])
def test_queue_clients_on_the_fake_server(tmp_path, monkeypatch, chunked):
    tag, out, prompts, rcs, turns = _run_clients(tmp_path, monkeypatch, chunked)
    assert rcs == {n: 0 for n in NAMES}, rcs
    P = {p["id"]: len(p["tokens"]) for p in json.load(open(prompts))}
    for n, conv in zip(NAMES, ["idleA", "growC", "idleB", "idleA", "idleB"]):
        for t in turns[n]["turns"][conv]:
            assert t["prefix_d"].get("mode") in ("cold", "host", "own") and "cache_fail" not in t, (n, t)
            want = -(-t["prompt_len"] // CHUNK) if chunked and t["prompt_len"] > CHUNK else None
            assert t["prefill_chunks"] == want, (n, t["prefill_chunks"], want)
    assert turns["c"]["turns"]["growC"][0]["tokens"] == 3000
    assert turns["a2"]["turns"]["idleA"][0]["prompt_len"] == P["idleA"]
    ok = _s2_check(monkeypatch, tag, out, prompts)
    # whole prompts: the paged launch is chunked, so s2_check must refuse a run whose prompts did not load in chunks
    assert ok is chunked
