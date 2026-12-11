# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""SL1 F2 (lab note ``2026-12-11 - lanes switch traces and single-lane early pass``), without a device: the lanes
adapter's D42 early next pass when a single lane is live (its own B=1 pass through the lane driver), on scripted lanes
whose chains log the prelaunches and resumes.

The streams must equal the same requests served without it (and alone at B=1), and every prelaunched lane pass must be
resumed by the next step or drained, on each transition: a prefill (a second lane joining, an admission), a release
(a request that ended on a prelaunched pass, an abort), the batch pass taking over and handing back, and the
speculative path (greedy / sampled rows; a sampled row prelaunches only on a device-accept loop, never penalized);
``QWEN38_LANE_EARLY_NEXT_PASS=0`` is main's adapter (no lane prelaunch, ``fallback:not a batch pass``).
"""

from __future__ import annotations

import pytest

from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_early_pass_no_device import (
    FakeEarlyMTPLanes,
    LaneGate,
)
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_mtp_batch_no_device import (
    BatchLoop,
    FakeMTPLaneChain,
    alone,
)
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_mtp_no_device import (
    FakeMTPChain,
    plugin_spec,
    reference,
)
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_no_device import prompt, sampled_params
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm as vllm_adapter
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_mtp as mtp_adapter
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_mtp_batch as mtp_batch
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatSession
from models.demos.blackhole.qwen38_flash_next.ttnn import early_pass

PLANNER = object()  # stands for a device-accept loop's planner (only the adapter's refusal reads it)


@pytest.fixture(autouse=True)
def _spec_types(monkeypatch):
    monkeypatch.setattr(mtp_adapter, "spec_types", lambda: plugin_spec)
    monkeypatch.setattr(mtp_batch, "spec_types", lambda: plugin_spec)


class FakeEarlyLaneChain(FakeMTPLaneChain):
    """A lane whose own pass can be prelaunched (``Qwen38MTPLaneChain.mtp_prelaunch``): logged in ``events``; the next
    ``mtp_step`` (the plugin's step, or a drain) resumes it. ``planner``: the pass loop's device-accept planner."""

    def __init__(self, index: int, events: list, *, spread: bool, planner=None) -> None:
        super().__init__(spread=spread)
        self.index, self.events, self.planner = index, events, planner
        self.prelaunched = False

    def _pass(self, fed):
        record = super()._pass(fed)
        self.mtp.chain.spec_planner = self.planner
        return record

    def half_complete(self, chosen, accepted=0):
        record = super().half_complete(chosen, accepted)
        self.mtp.chain.spec_planner = self.planner
        return record

    def mtp_prelaunch_refusal(self):
        if self.mtp.chain is None:
            return "the MTP pass loop is not active"
        return "already prelaunched" if self.prelaunched else None

    def mtp_prelaunch(self):
        assert self.guard_depth == 1 and not self.prelaunched and self.half is None and self.pending is not None
        self.prelaunched = True
        self.events.append(("prelaunch", self.index, len(self.inputs) + len(self.pending)))

    def mtp_step(self):
        if self.prelaunched:
            self.prelaunched = False
            self.events.append(("resume", self.index, len(self.inputs) + len(self.pending)))
        return super().mtp_step()

    def mtp_leave(self, *, position, committed_rows):
        assert not self.prelaunched, "leaving the pass loop with a prelaunched pass"
        return super().mtp_leave(position=position, committed_rows=committed_rows)

    def mtp_restart(self, tokens):
        assert not self.prelaunched, "a restart over a prelaunched pass"
        return super().mtp_restart(tokens)

    def half_begin(self, token, position, ple_context, *, decide, sampled, drafts=None):
        assert not self.prelaunched, "a half pass over a prelaunched pass"
        return super().half_begin(token, position, ple_context, decide=decide, sampled=sampled, drafts=drafts)


class FakeEarlyLanes(FakeEarlyMTPLanes):
    """The batch pass's D42 calls (``FakeEarlyMTPLanes``) on lanes that also prelaunch their own pass; a batch pass
    never runs over a lane's own prelaunched pass."""

    def __init__(self, chain, lanes, *, spread: bool, batch: bool, planner=None) -> None:
        super().__init__(chain, lanes, spread=spread, batch=batch)
        chains = [FakeEarlyLaneChain(index, self.events, spread=spread, planner=planner) for index in range(lanes)]
        self.items = [type(item)(chain=lane, mtp=lane.mtp) for item, lane in zip(self.items, chains)]

    def run_batch(self, live):
        assert not any(self.items[index].chain.prelaunched for index in live), "a batch pass over a lane's prelaunch"
        return super().run_batch(live)

    def prelaunch_batch(self, lanes):
        assert not any(item.chain.prelaunched for item in self.items)
        super().prelaunch_batch(lanes)


def make(
    monkeypatch, *, lane_early: bool = True, spread: bool = False, batch: bool = True, planner=None, lanes: int = 2
):
    monkeypatch.setenv(early_pass.EARLY_NEXT_PASS_ENV, "1")
    monkeypatch.setenv(early_pass.LANE_EARLY_NEXT_PASS_ENV, "1" if lane_early else "0")
    chain = FakeMTPChain(spread=spread)
    session = Qwen38ChatSession(chain, None, prefill_mode="chunked")
    sequence = vllm_adapter.Qwen38VLLMSequence(session)
    ext = FakeEarlyLanes(chain, lanes, spread=spread, batch=batch, planner=planner)
    adapter = mtp_batch.Qwen38MTPBatchForCausalLM(sequence, lane_device=ext)
    drained: list[tuple] = []
    original = adapter.lanes.drain

    def drain():
        single = adapter.lanes.lane_prelaunched
        done = original()
        if done:
            drained.append(("lane" if single is not None else "batch", tuple(done)))
        return done

    adapter.lanes.drain = drain
    early: list = []
    original_release = adapter.release_request

    def release(slot):
        early.append(dict(adapter.early))  # the adapter's counters (logged and reset by the release)
        return original_release(slot)

    adapter.release_request = release
    return adapter, ext, drained, early


def gated(adapter, loop, *, always=False):
    gate = LaneGate(loop, always=always)
    forward = adapter.decode_forward
    adapter.decode_forward = lambda **kwargs: forward(early_next_pass=gate, **kwargs)
    return gate


def counts(ext) -> dict:
    kinds = [kind for kind, *_ in ext.events]
    return {kind: kinds.count(kind) for kind in ("prelaunch", "resume", "drain", "batch")}


def merged(early: list) -> dict:
    total: dict = {}
    for entry in early:
        for key, value in entry.items():
            total[key] = total.get(key, 0) + value
    return total


def lane_prelaunches(ext) -> int:
    return sum(1 for event in ext.events if event[0] == "prelaunch" and isinstance(event[1], int))


@pytest.mark.parametrize("length,max_tokens", [(60, 40), (300, 96)])
def test_no_device_single_lane_early_pass_keeps_the_stream(monkeypatch, length, max_tokens) -> None:
    ids = prompt(length, seed=3)
    plain, plain_ext, _, plain_early = make(monkeypatch, lane_early=False)
    loop = BatchLoop(plain)
    gated(plain, loop)
    loop.add("a", ids, max_tokens)
    expected = loop.run()["a"]
    assert expected == reference(ids, max_tokens)
    assert lane_prelaunches(plain_ext) == 0
    assert set(merged(plain_early)) == {"fallback:not a batch pass"}  # main's adapter: no lane prelaunch

    adapter, ext, drained, early = make(monkeypatch)
    loop = BatchLoop(adapter)
    gate = gated(adapter, loop)
    loop.add("a", ids, max_tokens)
    assert loop.run()["a"] == expected
    prelaunches = lane_prelaunches(ext)
    resumes = sum(1 for event in ext.events if event[0] == "resume")
    assert prelaunches >= 1 and prelaunches == resumes and not drained  # the honest gate: every prelaunch resumed
    totals = merged(early)
    assert totals.get("early_lane") == prelaunches and "fallback:not a batch pass" not in totals
    assert gate.calls >= prelaunches
    # the device saw the same passes (fed block and position) as without the early pass
    assert ext.items[0].chain.passes == plain_ext.items[0].chain.passes


@pytest.mark.parametrize("always", [False, True])
def test_no_device_lane_early_pass_drains_on_every_transition(monkeypatch, always) -> None:
    """a alone (lane prelaunches), b's prefill drains a's (a second lane joins: batch passes), a ends (release; with
    ``always`` on a prelaunched pass), b alone again (lane prelaunches), c's prefill drains b's, b and c to the end."""

    specs = {"a": (prompt(60, seed=5), 30), "b": (prompt(140, seed=6), 70), "c": (prompt(90, seed=8), 23)}
    adapter, ext, drained, early = make(monkeypatch)
    loop = BatchLoop(adapter)
    gated(adapter, loop, always=always)
    loop.add("a", *specs["a"])
    for _ in range(4):
        loop.step()
    assert adapter.lanes.lane_prelaunched == 0  # a single lane's next pass waits for its step
    loop.add("b", *specs["b"])  # admission: a's prelaunched pass drained first
    assert drained and drained[-1] == ("lane", (0,)) and adapter.lanes.lane_prelaunched is None
    while "a" in loop.requests:
        loop.step()
    for _ in range(3):
        loop.step()  # b alone
    assert adapter.lanes.prelaunched is not None or not always
    loop.add("c", *specs["c"])
    done = loop.run()
    for name, (ids, max_tokens) in specs.items():
        assert done[name] == reference(ids, max_tokens), name
    c = counts(ext)
    assert c["batch"] >= 1 and lane_prelaunches(ext) >= 2
    # every prelaunch (lane or batch) was resumed by its step or drained (a lane's drain resumes it to its readback)
    assert c["prelaunch"] == c["resume"] + c["drain"]
    assert sum(1 for kind, _ in drained if kind == "lane") >= 2  # a's at b's prefill, b's at c's
    totals = merged(early)
    assert totals.get("drained_prefill", 0) >= 1 and totals.get("early_lane", 0) == lane_prelaunches(ext)
    assert adapter.lanes.active_lanes() == [] and adapter.lanes.prelaunched is None
    assert not any(item.chain.prelaunched for item in ext.items)


def test_no_device_lane_early_pass_abort_drains_and_the_slot_serves_again(monkeypatch) -> None:
    ids, other = prompt(80, seed=9), prompt(50, seed=10)
    adapter, ext, drained, _ = make(monkeypatch)
    loop = BatchLoop(adapter)
    gated(adapter, loop)
    loop.add("a", ids, 60)
    for _ in range(5):
        loop.step()
    assert adapter.lanes.lane_prelaunched == 0
    out = list(loop.requests["a"]["out"])
    adapter.release_request(loop.requests.pop("a")["slot"])  # an abort after the gate answered
    assert drained == [("lane", (0,))] and adapter.lanes.prelaunched is None
    assert out == reference(ids, len(out))
    loop.add("b", other, 30)
    assert loop.run()["b"] == reference(other, 30)


@pytest.mark.parametrize("planner,penalized", [(None, False), (PLANNER, False), (PLANNER, True)])
def test_no_device_lane_early_pass_sampled_rows(monkeypatch, planner, penalized) -> None:
    """A sampled lane prelaunches only on a device-accept loop (``host decision`` otherwise) and never penalized; the
    stream is the request served alone, next to a greedy neighbour joining and leaving."""

    a, b = prompt(70, seed=11), prompt(40, seed=12)
    extra = {"presence_penalty": [1.5]} if penalized else {}
    params = dict(seed=7, **extra)
    adapter, ext, _, early = make(monkeypatch, spread=True, planner=planner)
    loop = BatchLoop(adapter)
    gated(adapter, loop)
    loop.add("a", a, 50, params=sampled_params(**params))
    for _ in range(4):
        loop.step()
    loop.add("b", b, 12)
    done = loop.run()
    assert done["a"] == alone(a, 50, params=sampled_params(**params), spread=True)
    assert done["b"] == alone(b, 12, spread=True)
    totals = merged(early)
    if planner is None:
        assert lane_prelaunches(ext) == 0 and totals.get("fallback_lane:host decision", 0) >= 1
    elif penalized:
        assert lane_prelaunches(ext) == 0 and totals.get("fallback_lane:penalized", 0) >= 1
    else:
        assert lane_prelaunches(ext) >= 1 and totals.get("early_lane") == lane_prelaunches(ext)


def test_no_device_lane_early_pass_logits_neighbour_drains(monkeypatch) -> None:
    """A host-sampled (logprobs) request joining makes the next steps ``logits`` verifies: the prefill drains the
    lane's prelaunched pass and the half passes run on a lane holding none."""

    a, b = prompt(70, seed=13), prompt(60, seed=14)
    adapter, ext, drained, _ = make(monkeypatch)
    answered = []
    original = mtp_batch.Qwen38MTPLaneDriver._drained_half

    def drained_half(self, token, drafts, position):
        answered.append(position)
        return original(self, token, drafts, position)

    monkeypatch.setattr(mtp_batch.Qwen38MTPLaneDriver, "_drained_half", drained_half)
    loop = BatchLoop(adapter)
    gated(adapter, loop)
    loop.add("a", a, 40)
    for _ in range(4):
        loop.step()
    loop.add("b", b, 20, params="host")
    assert drained and drained[-1] == ("lane", (0,))
    position = adapter.lanes.owners[0].driver.drained_step[2]
    done = loop.run()
    assert done["a"] == reference(a, 40) and done["b"] == reference(b, 20)
    assert "logits" in loop.steps
    # the drained pass answered the logits verify of its block (no head ran there); later steps ran real half passes
    assert answered == [position] and position not in ext.items[0].chain.logits_heads
    assert ext.items[0].chain.logits_heads


def test_no_device_drained_batch_pass_answers_a_logits_neighbour(monkeypatch) -> None:
    """The same transition after a prelaunched *batch* pass (seqs 3: two lanes batch-prelaunched, a host-sampled
    request arrives): both lanes' drained passes answer the logits verify of their blocks."""

    a, b, c = prompt(70, seed=15), prompt(90, seed=16), prompt(50, seed=17)
    adapter, ext, drained, _ = make(monkeypatch, lanes=3)
    loop = BatchLoop(adapter)
    gated(adapter, loop, always=True)
    loop.add("a", a, 40)
    loop.add("b", b, 40)
    for _ in range(4):
        loop.step()
    assert adapter.lanes.prelaunched == (0, 1)
    loop.add("c", c, 16, params="host")
    assert drained[-1] == ("batch", (0, 1))
    done = loop.run()
    assert done == {"a": reference(a, 40), "b": reference(b, 40), "c": reference(c, 16)}
    assert "logits" in loop.steps


def test_no_device_lane_early_pass_switch(monkeypatch) -> None:
    env = early_pass.LANE_EARLY_NEXT_PASS_ENV
    assert env == "QWEN38_LANE_EARLY_NEXT_PASS"
    assert early_pass.lane_early_next_pass_from_env({}, tp=2) is True
    assert early_pass.lane_early_next_pass_from_env({}, tp=1) is False
    assert early_pass.lane_early_next_pass_from_env({env: "0"}, tp=2) is False
    assert early_pass.lane_early_next_pass_from_env({env: "1"}, tp=4) is True
    with pytest.raises(ValueError, match=env):  # allow-pytest.raises: contract
        early_pass.lane_early_next_pass_from_env({env: "x"}, tp=2)
    on, *_ = make(monkeypatch)
    off, *_ = make(monkeypatch, lane_early=False)
    assert on.lane_early_next_pass and not off.lane_early_next_pass
    monkeypatch.setenv(early_pass.EARLY_NEXT_PASS_ENV, "0")  # the lane form needs the early next pass itself
    monkeypatch.setenv(env, "1")
    chain = FakeMTPChain()
    sequence = vllm_adapter.Qwen38VLLMSequence(Qwen38ChatSession(chain, None, prefill_mode="chunked"))
    lanes = FakeEarlyLanes(chain, 2, spread=False, batch=True)
    adapter = mtp_batch.Qwen38MTPBatchForCausalLM(sequence, lane_device=lanes)
    assert not adapter.lane_early_next_pass
