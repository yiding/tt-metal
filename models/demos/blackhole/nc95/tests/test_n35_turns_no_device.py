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
