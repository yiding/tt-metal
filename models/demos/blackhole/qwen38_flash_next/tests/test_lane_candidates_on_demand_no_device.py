# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""D5: the lane step's sampling candidate row as an on-demand tail segment (``Qwen38ChainLanes.replay``).

The lane trace is captured as body + greedy epilogue | pause | candidate row; a step without a sampled lane stops at
the pause, a sampled step runs on to the end. With the switch off the candidate row is in the body's last segment."""

from types import SimpleNamespace

import pytest

from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chain_lanes as cl


class FakeReplayer:
    def __init__(self, stops):
        self.stops = list(stops)
        self.calls = []

    def run(self, trace, start=0):
        self.calls.append(start)
        return self.stops.pop(0)


def lanes_with(tail_cursor, segments, stops):
    lanes = cl.Qwen38ChainLanes(2, host_slots=0)
    lanes.captures = [SimpleNamespace(trace=SimpleNamespace(segments=segments), tail_cursor=tail_cursor)]
    lanes.replayer = FakeReplayer(stops)
    return lanes


def test_greedy_step_stops_at_the_candidate_pause():
    lanes = lanes_with(4, 5, [4])
    assert lanes.replay(0, candidates=False) == 4
    assert lanes.replayer.calls == [0]


def test_sampled_step_runs_the_candidate_segment():
    lanes = lanes_with(4, 5, [4, 5])
    assert lanes.replay(0, candidates=True) == 5
    assert lanes.replayer.calls == [0, 4]


def test_without_a_tail_every_step_runs_the_whole_trace():
    for candidates in (False, True):
        lanes = lanes_with(None, 4, [4])
        assert lanes.replay(0, candidates=candidates) == 4
        assert lanes.replayer.calls == [0]


def test_a_replay_that_stops_elsewhere_is_refused():
    with pytest.raises(cl.Qwen38ChainLanesError, match="candidate pause"):
        lanes_with(4, 5, [3]).replay(0, candidates=False)
    with pytest.raises(cl.Qwen38ChainLanesError, match="stopped at segment"):
        lanes_with(4, 5, [4, 4]).replay(0, candidates=True)
    with pytest.raises(cl.Qwen38ChainLanesError, match="stopped at segment"):
        lanes_with(None, 5, [3]).replay(0)


def test_switch():
    assert cl.candidates_on_demand({}) is True
    assert cl.candidates_on_demand({cl.CANDIDATES_ON_DEMAND_ENV: "0"}) is False
    assert cl.candidates_on_demand({cl.CANDIDATES_ON_DEMAND_ENV: "1"}) is True
    with pytest.raises(ValueError):
        cl.candidates_on_demand({cl.CANDIDATES_ON_DEMAND_ENV: "yes"})


def test_epilogue_is_the_tokens_then_the_candidate_row():
    lanes = cl.Qwen38ChainLanes(2, host_slots=0)
    order = []
    lanes.model = SimpleNamespace(resolve_lane_tokens=lambda output, state: order.append("tokens") or ("c", "t"))
    lanes.state = None
    lanes.candidate_constants = lanes.candidate_rows = None
    lanes.lm_head = SimpleNamespace(sampling_candidates=lambda logits, constants, into: order.append("row") or "r")
    assert lanes._epilogue(SimpleNamespace(logits=None)) == ("c", "t", "r")
    assert order == ["tokens", "row"]
