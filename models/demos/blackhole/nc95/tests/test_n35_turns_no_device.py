# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N35: tools/n35_turns cache check (expected_start / check_turn) and the hand-back failure count the serve gates read.

The 2026-12-22 O1 run passed its multi-turn check with every prefill cold (hand-back failed on every rollback): equal
tokens alone could not see it. These pin the rule that would have failed it. Opens no device, no server.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import n35_serve_gate as G  # noqa: E402
import n35_turns as T  # noqa: E402

SEG = 8192


def _ids(n, salt=0):
    return [1 + (i * 31 + salt) % 50000 for i in range(n)]


def test_expected_start_strict_grid_inside_prefill():
    p1 = _ids(20000)
    cur = p1 + _ids(500, 7)
    e = [{"ids": p1, "start": 0, "lane": 0, "mode": "cold"}]
    assert T.expected_start("strict", SEG, e, cur, 0) == 16384
    assert T.expected_start("1", SEG, e, cur, 0) == 20000  # the prompt point
    assert T.expected_start("0", SEG, e, cur, 0) == 0


def test_expected_start_points_crossed_in_decode_do_not_count():
    p1 = _ids(8100)  # its decode crosses 8192, which no prefill passed
    cur = p1 + _ids(400, 3)
    e = [{"ids": p1, "start": 0, "lane": 0, "mode": "cold"}]
    assert T.expected_start("strict", SEG, e, cur, 0) == 0
    # the next prefill (from the prompt point) passes 8192: the turn after it can use it in both modes
    e.append({"ids": cur, "start": 8100, "lane": 0, "mode": "lane"})
    nxt = cur + _ids(300, 5)
    assert T.expected_start("strict", SEG, e, nxt, 0) == 8192
    assert T.expected_start("1", SEG, e, nxt, 0) == len(cur)


def test_expected_start_divergence_and_drafter_token():
    p1 = _ids(20000)
    cur = p1[:16384] + _ids(5000, 9)  # diverges at 16384: the grid point 16384 needs cur[16384] = p1[16384]
    e = [{"ids": p1, "start": 0, "lane": 0, "mode": "cold"}]
    assert T.expected_start("strict", SEG, e, cur, 0) == 8192


def test_expected_start_other_lane_needs_a_spill():
    p1 = _ids(20000)
    cur = p1 + _ids(10, 1)
    e = [{"ids": p1, "start": 0, "lane": 0, "mode": "cold"}]
    assert T.expected_start("strict", SEG, e, cur, 1) == 0  # lane 0's points hold their KV on lane 0 only
    e.append({"ids": _ids(3000, 4), "start": 0, "lane": 0, "mode": "cold"})  # lane 0 spilled them
    assert T.expected_start("strict", SEG, e, cur, 1) == 16384


def test_check_turn():
    rec = {"prefix_d": {"mode": "cold", "start": 0}, "expected_start": 8192, "lane": 0}
    assert "prefilled from 0" in T.check_turn("strict", "completions", rec, None, [])
    rec = {"prefix_d": {"mode": "lane", "start": 8192}, "expected_start": 8192, "lane": 0}
    assert T.check_turn("strict", "completions", rec, {"lane": 0}, []) is None
    # cache 1, completions, same lane, nothing between: must continue its own state
    assert "own state" in T.check_turn("1", "completions", rec, {"lane": 0}, [])
    assert T.check_turn("1", "completions", rec, {"lane": 0}, [{"lane": 0}]) is None
    assert T.check_turn("1", "chat", rec, {"lane": 0}, []) is None  # chat: the reply is re-rendered, no own rule
    own = {"prefix_d": {"mode": "own", "start": 8300}, "expected_start": 8100, "lane": 0}
    assert T.check_turn("1", "completions", own, {"lane": 0}, []) is None
    assert "start unknown" in T.check_turn("1", "completions", {"expected_start": 0}, None, [])


def test_o1_failure_shape_fails():
    """O1 2026-12-22: ctx32k turn 2 (strict) after a 32752-token cold prefill came back cold"""
    p1 = _ids(32752)
    cur = p1 + _ids(460, 2)
    e = [{"ids": p1, "start": 0, "lane": 0, "mode": "cold"}]
    rec = {"prefix_d": {"mode": "cold", "start": 0}, "lane": 0,
           "expected_start": T.expected_start("strict", SEG, e, cur, 0)}
    assert rec["expected_start"] == 24576
    assert T.check_turn("strict", "completions", rec, {"lane": 0}, []) is not None


def test_hand_back_errors_counts_log_window(tmp_path):
    log = tmp_path / "serve.log"
    bad = ("(EngineCore pid=1) ERROR 12-22 02:58:50 [nc95_vllm.py:208] nc95 prefix cache: lane 0 hand-back failed "
           "(AssertionError: N29: host commit of a state with a pending folded commit); its points are dropped\n")
    log.write_text("x\n" + bad + "y\n" + bad)
    assert G.hand_back_errors(str(log), 0, settle_s=0) == 2
    assert G.hand_back_errors(str(log), 2, settle_s=0) == 1
    assert G.hand_back_errors(None, 0, settle_s=0) == 0


@pytest.mark.parametrize("text,want", [("{'mode': 'cold', 'start': 0, 'drafter': 'ok'}", {"mode": "cold", "start": 0,
                                                                                         "drafter": "ok"}),
                                       ("garbage", {})])
def test_parse_prefix(text, want):
    assert T.parse_prefix(text) == want


def _run_turns(tmp_path, monkeypatch, starts, hand_back_line=False):
    """n35_turns.main against a fake server: completion() answers 4 ids, the fake server log gets one prefill line
    per request with the given starts (in request order), plus a hand-back failure line if asked"""
    import json

    prompts = tmp_path / "p.json"
    prompts.write_text(json.dumps([{"id": "ctx32k", "tokens": _ids(20000)}]))
    log = tmp_path / "serve.log"
    log.write_text("")
    calls = []

    def completion(url, model, p, max_new, temperature, seed=None, stream=False, fields=None):
        k = len(calls)
        calls.append(len(p["tokens"]))
        mode = "cold" if starts[k] == 0 else "lane"
        with open(log, "a") as f:
            f.write(f"INFO nc95 prefill: lane 0 slot 0, {len(p['tokens'])} tokens, spec (greedy), seed None, 0.1 s, "
                    f"prefix {{'mode': '{mode}', 'start': {starts[k]}, 'drafter': 'ok'}}\n")
            if hand_back_line and k == 0:
                f.write("ERROR nc95 prefix cache: lane 0 hand-back failed (AssertionError: N29: x); its points are "
                        "dropped\n")
        return {"ids": [5, 6, 7, 8], "ttft_s": 0.1, "decode_tok_s": 50.0}

    monkeypatch.setattr(T, "completion", completion)
    monkeypatch.setattr(T, "hand_back_errors", lambda path, since=0: G.hand_back_errors(path, since, settle_s=0))
    argv = ["n35_turns", "--prompts", str(prompts), "--out", str(tmp_path / "o.json"), "--convs", "ctx32k",
            "--turns", str(len(starts)), "--greedy", "--cache", "strict", "--server-log", str(log), "--user-from",
            "ctx32k", "--user-tokens", "10"]
    monkeypatch.setattr(sys, "argv", argv)
    return T.main(), json.loads((tmp_path / "o.json").read_text())


def test_turns_main_passes_on_hits(tmp_path, monkeypatch):
    rc, out = _run_turns(tmp_path, monkeypatch, [0, 16384, 16384])
    assert rc == 0 and out["hand_back_errors"] == 0
    assert out["summary"]["ctx32k"]["expected_start"] == [0, 16384, 16384]


def test_turns_main_fails_on_a_cold_turn(tmp_path, monkeypatch):
    rc, out = _run_turns(tmp_path, monkeypatch, [0, 0, 16384])
    assert rc == 1 and "prefilled from 0" in out["summary"]["ctx32k"]["cache_fail"][0]


def test_turns_main_fails_on_hand_back_errors(tmp_path, monkeypatch):
    rc, out = _run_turns(tmp_path, monkeypatch, [0, 16384, 16384], hand_back_line=True)
    assert rc == 1 and out["hand_back_errors"] == 1


@pytest.mark.parametrize("bad", [False, True])
def test_serve_gate_fails_on_hand_back_errors(tmp_path, monkeypatch, bad):
    """n35_serve_gate.main with no checks: the verdict is the hand-back count of its server-log window alone"""
    import json

    prompts = tmp_path / "p.json"
    prompts.write_text(json.dumps([{"id": "capital", "tokens": [1, 2, 3], "max_new": 4}]))
    log = tmp_path / "serve.log"
    log.write_text("ERROR nc95 prefix cache: lane 0 hand-back failed (before this gate)\n")
    real_lines = G.log_lines

    def log_lines(path):  # the gate takes its window start (1 line), then its run logs one failure line
        lines = real_lines(path)
        if bad and not log_lines.done:
            log_lines.done = True
            with open(path, "a") as f:
                f.write("ERROR nc95 prefix cache: lane 0 hand-back failed (AssertionError: N29: x)\n")
        return lines

    log_lines.done = False
    monkeypatch.setattr(G, "log_lines", log_lines)
    monkeypatch.setattr(G, "wait_health", lambda url, timeout: 0.0)
    out = tmp_path / "g.json"
    monkeypatch.setattr(sys, "argv", ["n35_serve_gate", "--prompts", str(prompts), "--out", str(out), "--server-log",
                                      str(log), "--checks"])
    assert G.main() == (1 if bad else 0)
    assert json.loads(out.read_text())["hand_back_errors"] == (1 if bad else 0)


def test_check_turn_fails_a_start_below_the_expected_one():
    """post3 O1 chat ctx32k: lane 8192 where 24576 / 32768 were expected passed (only start 0 failed)"""
    rec = {"prefix_d": {"mode": "lane", "start": 8192}, "expected_start": 24576, "lane": 0}
    why = T.check_turn("strict", "chat", rec, {"lane": 0}, [])
    assert why is not None and "prefilled from 8192" in why and ">= 24576" in why
    rec = {"prefix_d": {"mode": "host", "start": 32768}, "expected_start": 24576, "lane": 0}
    assert T.check_turn("strict", "chat", rec, {"lane": 0}, []) is None  # above the expected start: fine
