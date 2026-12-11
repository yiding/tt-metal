# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""SL1 F1 (lab note ``2026-12-11 - lanes switch traces and single-lane early pass``), without a device: each MTP lane
captures U18's mode switches (seed / store per ring residue) on its own buffers, so a lane's pass loop enters by
replaying them instead of the eager ``enter_verify_mode``.

* ``QWEN38_LANE_SWITCH_TRACES``: unset = on at TP2 only (``QWEN38_EARLY_NEXT_PASS``'s style); ``1`` / ``0``; off
  whenever the chain's own switch traces are (``QWEN38_MTP_SWITCH_TRACES=0``);
* the lanes' trace reserve does not change with it (the residency lists stay as they are);
* the lane chain's pass-loop entries (``mtp_enter`` and the half pass's ``_open_loop``) enqueue the lane's captured
  seed of ``P % 4``, and its leave the captured store with the lane's hand-off inputs; without captured switches both
  stay eager;
* the lanes' capture captures the switches after a lane's forms, and ``close`` deallocates the hand-off inputs.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest

from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chain_mtp_lanes as chain_lanes
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_session as chat_session
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2


def test_no_device_lane_switch_traces_env(monkeypatch) -> None:
    env = chain_lanes.LANE_SWITCH_TRACES_ENV
    assert env == "QWEN38_LANE_SWITCH_TRACES"
    monkeypatch.delenv(chat_session.MTP_SWITCH_TRACES_ENV, raising=False)
    assert chain_lanes.lane_switch_traces_from_env({}, tp=2) is True
    assert chain_lanes.lane_switch_traces_from_env({}, tp=1) is False
    assert chain_lanes.lane_switch_traces_from_env({}, tp=4) is False
    assert chain_lanes.lane_switch_traces_from_env({env: "1"}, tp=1) is True
    assert chain_lanes.lane_switch_traces_from_env({env: "0"}, tp=2) is False
    assert chain_lanes.lane_switch_traces_from_env({env: "off"}, tp=2) is False
    with pytest.raises(ValueError, match=env):
        chain_lanes.lane_switch_traces_from_env({env: "2"}, tp=2)
    monkeypatch.setenv(chat_session.MTP_SWITCH_TRACES_ENV, "0")  # the chain's own switches eager: the lanes' too
    assert chain_lanes.lane_switch_traces_from_env({env: "1"}, tp=2) is False


def test_no_device_lane_switch_traces_keep_the_reserve(monkeypatch) -> None:
    monkeypatch.delenv(chain_lanes.LANES_TRACE_RESERVE_ENV, raising=False)
    for lanes, batch in ((2, True), (4, True), (2, False)):
        on = chain_lanes.Qwen38ChainMTPLanes(lanes, batch=batch, switch_traces=True)
        off = chain_lanes.Qwen38ChainMTPLanes(lanes, batch=batch, switch_traces=False)
        assert on.switch_traces is True and off.switch_traces is False
        assert on.trace_reserve_bytes_per_device() == off.trace_reserve_bytes_per_device()


def _lane_chain(switches):
    """A ``Qwen38MTPLaneChain`` on stubs: flat (no lane view), position 9 (ring residue 1)."""

    chain = object.__new__(chain_lanes.Qwen38MTPLaneChain)
    enqueued: list = []
    chain.parent = SimpleNamespace()
    chain.lane = SimpleNamespace(view=None, index=0)
    chain.mesh = "mesh"
    chain.built_target = SimpleNamespace(model=SimpleNamespace())
    chain.state = SimpleNamespace(position=SimpleNamespace(read=lambda: 9))
    chain.mtp = SimpleNamespace(
        switch_traces=switches,
        verify="verify",
        draft="draft",
        split_traces="split",
        split_verify_output="split_out",
        head_output="head",
        traces="fused",
        verify_output="fused_out",
        ple_early=False,
    )
    chain.sampling = None
    chain._enqueue = enqueued.append
    chain._replay = lambda trace: None
    return chain, enqueued


@pytest.mark.parametrize("captured", [True, False])
def test_no_device_lane_open_loop_replays_the_seed(monkeypatch, captured) -> None:
    switches = None
    if captured:
        switches = SimpleNamespace(seed=("s0", "s1", "s2", "s3"), store=("t0", "t1", "t2", "t3"), handoff_inputs="h")
    chain, enqueued = _lane_chain(switches)
    calls = []

    def fake_enter(model, state, verify, *, position, ple_context, seed=None):
        calls.append(dict(position=position, ple_context=ple_context, seed=seed is not None))
        if seed is not None:
            seed(position % mtp_v2.SWITCH_RESIDUES)

    monkeypatch.setattr(mtp_v2, "enter_verify_mode", fake_enter)
    monkeypatch.setattr(mtp_v2, "Qwen38TTNNMTPChain", lambda *args, **kwargs: SimpleNamespace(kwargs=kwargs))
    chain._open_loop(9, (3, 4), decide=None, sampled=True)
    assert calls == [dict(position=9, ple_context=(3, 4), seed=captured)]
    assert enqueued == (["s1"] if captured else [])
    assert chain.mtp.chain.kwargs["head_output"] == "head"


def test_no_device_lane_chain_switch_wiring() -> None:
    """The lane chain's ``mtp_enter`` / ``mtp_leave`` are the chain's (they read ``mtp.switch_traces``); the lanes'
    capture captures every lane's switches when on, and close releases the hand-off inputs."""

    assert chain_lanes.Qwen38MTPLaneChain.mtp_enter.__name__ == "mtp_enter"
    enter = inspect.getsource(chat_session.Qwen38TracedChain.mtp_enter)
    leave = inspect.getsource(chat_session.Qwen38TracedChain.mtp_leave)
    assert "switches.seed[residue]" in enter and "switches.store[residue]" in leave
    lanes_source = inspect.getsource(chain_lanes.Qwen38ChainMTPLanes._capture_lane)
    assert "if self.switch_traces:" in lanes_source and "_capture_lane_switches" in lanes_source
    switches_source = inspect.getsource(chain_lanes.Qwen38ChainMTPLanes._capture_lane_switches)
    assert "capture_mode_switches" in switches_source and "handoff_table" in switches_source
    close = inspect.getsource(chain_lanes.Qwen38ChainMTPLanes.close)
    assert "switches.handoff_inputs.deallocate()" in close
