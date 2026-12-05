# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D42 no-device gates of the early next pass.

* ``early_pass.launch_prefix`` + ``resume_prefix`` put exactly the events of ``Qwen38SegmentReplayer.run`` on the
  device, in the same order (the plain and the overlapped cut, one and two queues), with the caller's work between the
  first host-routed cut's enqueue and its service; the pass hook runs once, the counters match;
* the B=1 adapter on the plugin's gate: the greedy stream and every pass's fed block are the no-gate run's; the device
  calls are the no-gate run's with the prelaunch between two passes; a gate refusal changes nothing; a request that ends
  with a prelaunched pass (an abort after the gate answered) drains it, and the next request is still exact; a
  proposal that commits fewer rows than a prelaunched pass is refused;
* the switch ``QWEN38_EARLY_NEXT_PASS``.
"""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_mtp_no_device import (  # noqa: F401
    K,
    FakeMTPChain,
    PluginLoop,
    _spec_types,
    reference,
)
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_no_device import prompt
from models.demos.blackhole.qwen38_flash_next.tests.test_segments_no_device import (  # noqa: F401
    HIDDEN_SIZE,
    TOP_K,
    Qwen38HostRoutedExperts,
    fake_moe,
    fake_ttnn,
    packed_readback,
)
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm as vllm_adapter
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_mtp as mtp_adapter
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatChainError, Qwen38ChatSession
from models.demos.blackhole.qwen38_flash_next.ttnn import early_pass, segments

# -- the prefix and its resume against the replayer's own run ----------------------------------------------------------


def _verify_trace(fake_ttnn, *, overlap: bool, defers: list | None = None):
    """A pass launch as the chain captures it: segments with host-routed cuts at layers 4 and 9 (no pause). With
    ``defers``, each cut hands its bookkeeping to ``defers[-1]`` (a replayer's ``defer``, D43) and logs it when it runs."""

    def routed(layer, hidden, indices, scores, out=None):
        fake_ttnn.events.append(("routed", layer))
        if defers:
            work = partial(fake_ttnn.events.append, ("bookkeeping", layer))
            if not defers[-1](work):
                work()
        out.zero_()
        return out

    recorder = segments.Qwen38SegmentRecorder(mesh_device=object(), overlap=overlap)
    readbacks = {}
    with recorder.capture("verify_head") as trace:
        for layer in (4, 9):
            readbacks[layer] = SimpleNamespace(name=f"rb{layer}")
            experts = Qwen38HostRoutedExperts(layer, routed)
            recorder.host_routed_cut(fake_moe(layer), experts, readbacks[layer])
            recorder.host_routed_resume(fake_moe(layer), experts)
    for layer in (4, 9):
        fake_ttnn.readbacks[id(readbacks[layer])] = packed_readback(
            torch.zeros((1, HIDDEN_SIZE)), torch.zeros((1, TOP_K)), torch.zeros((1, TOP_K), dtype=torch.int64)
        )
    return trace


def _replayer(fake_ttnn, read_cq: int, hooks: list):
    woken = []
    replayer = segments.Qwen38SegmentReplayer(object(), read_cq_id=read_cq, wake=lambda: woken.append("wake"))
    replayer.pass_hooks.append(lambda trace: (hooks.append(trace.label), fake_ttnn.events.append(("hook",))))
    return replayer, woken


@pytest.mark.parametrize("defer", [False, True])
@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("read_cq", [0, 1])
def test_prefix_and_resume_put_the_runs_events_on_the_device(fake_ttnn, overlap, read_cq, defer) -> None:
    defers: list = []
    trace = _verify_trace(fake_ttnn, overlap=overlap, defers=defers)

    fake_ttnn.events.clear()
    hooks: list = []
    replayer, woken = _replayer(fake_ttnn, read_cq, hooks)
    replayer.defer_bookkeeping = defer
    defers.append(replayer.defer)
    assert replayer.run(trace) == trace.segments
    assert sum(event[0] == "bookkeeping" for event in fake_ttnn.events) == 2
    expected = list(fake_ttnn.events)
    expected_counters = (replayer.counters.runs, replayer.counters.segments, replayer.counters.cuts)
    assert hooks == ["verify_head"] and woken == ["wake", "wake"]

    fake_ttnn.events.clear()
    hooks = []
    replayer, woken = _replayer(fake_ttnn, read_cq, hooks)
    replayer.defer_bookkeeping = defer
    defers.append(replayer.defer)
    handle = segments.Qwen38SegmentedReplay(trace, replayer)
    pending = early_pass.launch_prefix(handle, lambda _: pytest.fail("a segmented launch goes through the replayer"))
    assert isinstance(pending, early_pass.Qwen38PendingCut) and pending.overlapped == overlap
    fake_ttnn.events.append(("plugin",))  # the plugin's between-step Python
    assert woken == []  # the CPU workers are woken at the resume
    early_pass.resume_prefix(pending)
    events = list(fake_ttnn.events)
    marker = events.index(("plugin",))
    assert events[:marker] + events[marker + 1 :] == expected
    # the device has the hook, the first segment (and the shared expert's) before the plugin's work, nothing read
    first = [("hook",), ("execute", 100)]
    if overlap:
        first += ([("record", 0)] if read_cq == 1 else []) + [("execute", 101)]
    assert events[:marker] == first
    assert hooks == ["verify_head"] and woken == ["wake", "wake"]
    assert (replayer.counters.runs, replayer.counters.segments, replayer.counters.cuts) == expected_counters
    assert not replayer._deferred


def test_prefix_of_an_unsegmented_launch_enqueues_it_whole() -> None:
    enqueued = []
    assert early_pass.launch_prefix(42, enqueued.append) == early_pass.LAUNCHED
    assert enqueued == [42]
    early_pass.resume_prefix(early_pass.LAUNCHED)  # nothing outstanding


def test_prefix_refuses_a_replayer_already_replaying(fake_ttnn) -> None:
    trace = _verify_trace(fake_ttnn, overlap=False)
    replayer, _ = _replayer(fake_ttnn, 0, [])
    replayer._depth = 1
    with pytest.raises(segments.Qwen38SegmentError, match="another replay"):  # allow-pytest.raises: contract
        early_pass.launch_prefix(segments.Qwen38SegmentedReplay(trace, replayer), lambda _: None)


@pytest.mark.parametrize(
    "value,tp,expected",
    [("", 2, True), ("", 1, False), ("", 4, False), ("1", 1, True), ("0", 2, False), ("default", 2, True)],
)
def test_early_next_pass_switch(value, tp, expected) -> None:
    assert early_pass.early_next_pass_from_env({early_pass.EARLY_NEXT_PASS_ENV: value}, tp=tp) is expected


def test_early_next_pass_switch_refuses_other_values() -> None:
    with pytest.raises(ValueError, match="QWEN38_EARLY_NEXT_PASS"):  # allow-pytest.raises: contract
        early_pass.early_next_pass_from_env({early_pass.EARLY_NEXT_PASS_ENV: "maybe"}, tp=2)


# -- the B=1 adapter on the plugin's gate ---------------------------------------------------------------------------


class FakeEarlyMTPChain(FakeMTPChain):
    """The scripted MTP chain with the session's prelaunch calls: the prelaunch is logged where the device would get
    the next pass's commit and prefix; the next ``mtp_step`` resumes it."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.prelaunched = False

    def mtp_prelaunch_refusal(self):
        if self.mtp.chain is None:
            return "the MTP pass loop is not active"
        return "already prelaunched" if self.prelaunched else None

    def mtp_prelaunch(self):
        assert self.guard_depth == 1 and not self.prelaunched
        self.prelaunched = True
        self.log.append("prelaunch")

    def mtp_step(self):
        if self.prelaunched:
            self.prelaunched = False
            self.log.append("resume")
        return super().mtp_step()

    def mtp_leave(self, *, position, committed_rows):
        assert not self.prelaunched, "leaving the pass loop with a prelaunched pass"
        return super().mtp_leave(position=position, committed_rows=committed_rows)


def make_early_adapter(monkeypatch, *, enabled: bool = True):
    monkeypatch.setenv(early_pass.EARLY_NEXT_PASS_ENV, "1" if enabled else "0")
    chain = FakeEarlyMTPChain()
    session = Qwen38ChatSession(chain, None, prefill_mode="chunked")
    sequence = vllm_adapter.Qwen38VLLMSequence(session)
    return mtp_adapter.Qwen38MTPForCausalLM(sequence), chain


class Gate:
    """The plugin gate's per-row rules on one request (``vllm_tt_plugin.early_next_pass``): yes unless the step's
    tokens hold a stop id or the outputs come within a block of ``max_tokens``; ``always`` says yes regardless (an
    abort or a new request that arrives after the gate answered)."""

    def __init__(self, adapter, prompt_len: int, max_tokens: int, stop_ids=(), *, always=False, refuse=False):
        self.adapter, self.prompt_len, self.max_tokens = adapter, prompt_len, max_tokens
        self.stop_ids, self.always, self.refuse = set(stop_ids), always, refuse
        self.calls = 0

    def __call__(self, emitted):
        self.calls += 1
        assert list(emitted) == [0]
        if self.refuse:
            return "engine queue"
        if self.always:
            return None
        outputs = self.adapter.mtp.position - self.prompt_len + 1  # after this step
        if set(emitted[0]) & self.stop_ids:
            return "stop token"
        return "max_tokens" if outputs + K + 1 >= self.max_tokens else None


def run_request(adapter, ids, max_tokens, gate=None, **kwargs):
    forward = adapter.decode_forward
    if gate is not None:
        adapter.decode_forward = partial(forward, early_next_pass=gate)
    try:
        loop = PluginLoop(adapter)
        return loop.request(ids, max_tokens, **kwargs), loop
    finally:
        adapter.decode_forward = forward


def device_calls(chain) -> list[str]:
    return [entry for entry in chain.log if entry.split(":")[0] in ("pass", "mtp_next", "prelaunch", "resume")]


@pytest.mark.parametrize("length,max_tokens", [(40, 37), (300, 96), (1000, 64)])
def test_early_next_pass_keeps_the_stream_and_the_device_order(monkeypatch, length, max_tokens) -> None:
    ids = prompt(length)
    plain, plain_chain = make_early_adapter(monkeypatch, enabled=False)
    expected, _ = run_request(plain, ids, max_tokens, Gate(plain, length, max_tokens))
    assert expected == reference(ids, max_tokens)
    assert plain.mtp.early == {} and "prelaunch" not in plain_chain.log

    adapter, chain = make_early_adapter(monkeypatch)
    gate = Gate(adapter, length, max_tokens)
    with monkeypatch.context() as patch:
        logged = []
        patch.setattr(mtp_adapter.logger, "info", lambda *args: logged.append(args[0] % args[1:]))
        output, loop = run_request(adapter, ids, max_tokens, gate)
    assert output == expected
    assert chain.passes == plain_chain.passes  # every pass fed the same block at the same position
    calls = device_calls(chain)
    assert [c for c in calls if c not in ("prelaunch", "resume")] == device_calls(plain_chain)
    early = calls.count("prelaunch")
    assert early == calls.count("resume") >= 1  # every prelaunched pass resumed by the next step, none drained
    early_line = [line for line in logged if line.startswith("qwen38 early next pass")]
    assert len(early_line) == 1 and f"'early': {early}" in early_line[0] and "drained" not in early_line[0]
    assert gate.calls >= early


def test_early_next_pass_refused_by_the_gate_changes_nothing(monkeypatch) -> None:
    ids = prompt(300)
    adapter, chain = make_early_adapter(monkeypatch)
    gate = Gate(adapter, 300, 96, refuse=True)
    output, _ = run_request(adapter, ids, 96, gate)
    assert output == reference(ids, 96)
    assert "prelaunch" not in chain.log and gate.calls >= 1
    assert adapter.mtp.early == {} or set(adapter.mtp.early) == {"fallback:engine queue"}


def test_a_request_ending_on_a_prelaunched_pass_drains_it(monkeypatch) -> None:
    """``always``: the gate says yes on the request's last step too (an abort after it answered): the release drains
    the prelaunched pass (it runs to its readback, held as the pending pass), the next prefill settles it, and the
    continuation is still the model's."""

    ids = prompt(300)
    adapter, chain = make_early_adapter(monkeypatch)
    drained = []
    original = adapter.mtp.drain
    adapter.mtp.drain = lambda: (drained.append(adapter.mtp.prelaunched), original())
    first, _ = run_request(adapter, ids, 40, Gate(adapter, 300, 40, always=True))
    assert first == reference(ids, 40)
    assert drained.count(True) == 1 and not chain.prelaunched
    history = ids + first
    second, _ = run_request(adapter, history, 30, Gate(adapter, len(history), 30))
    assert second == reference(history, 30)
    other = prompt(200)
    third, _ = run_request(adapter, other, 20, Gate(adapter, 200, 20, always=True))
    assert third == reference(other, 20)


def test_a_short_commit_of_a_prelaunched_pass_is_refused(monkeypatch) -> None:
    ids = prompt(300)
    adapter, chain = make_early_adapter(monkeypatch)
    loop = PluginLoop(adapter, short_drafts={})
    gate = Gate(adapter, 300, 96, always=True)
    adapter.decode_forward = partial(adapter.decode_forward, early_next_pass=gate)
    original = adapter.propose_draft_tokens

    def short(num_drafts, committed_tokens, committed_positions, accepted_counts, hidden=None):
        if adapter.mtp.prelaunched and int(accepted_counts[0]) > 1:
            accepted_counts = accepted_counts - 1
        return original(num_drafts, committed_tokens, committed_positions, accepted_counts, hidden)

    adapter.propose_draft_tokens = short
    with pytest.raises(Qwen38ChatChainError, match="D42 gate violated"):  # allow-pytest.raises: contract
        loop.request(ids, 96)
    assert adapter.sequence.failed


def test_the_capability_follows_the_switch(monkeypatch) -> None:
    on, _ = make_early_adapter(monkeypatch)
    off, _ = make_early_adapter(monkeypatch, enabled=False)
    assert on.model_capabilities.get("supports_early_next_pass") is True
    assert "supports_early_next_pass" not in off.model_capabilities
    assert "supports_early_next_pass" not in mtp_adapter.Qwen38MTPForCausalLM.model_capabilities


# -- the MTP lanes' batch pass on the plugin's gate (seqs 2) ---------------------------------------------------------

from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_mtp_batch_no_device import (  # noqa: E402
    BatchLoop,
    FakeMTPLanes,
)
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_mtp_batch as mtp_batch  # noqa: E402


@pytest.fixture(autouse=True)
def _batch_spec_types(monkeypatch):
    from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_mtp_no_device import plugin_spec

    monkeypatch.setattr(mtp_batch, "spec_types", lambda: plugin_spec)


class FakeEarlyMTPLanes(FakeMTPLanes):
    """The lanes' batch pass with ``Qwen38ChainMTPLanes``'s prelaunch calls: ``events`` logs the batch passes, their
    prelaunches, resumes and drains."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.prelaunched_batch = None
        self.events: list[tuple] = []

    @property
    def batch_prelaunched(self):
        return self.prelaunched_batch

    def prelaunch_refusal(self, lanes):
        if self.prelaunched_batch is not None:
            return "already prelaunched"
        return None if self.batch_ready(list(lanes)) else "batch not ready"

    def prelaunch_batch(self, lanes):
        assert self.prelaunch_refusal(lanes) is None
        self.prelaunched_batch = tuple(lanes)
        self.events.append(("prelaunch", tuple(lanes)))

    def run_batch(self, live):
        if self.prelaunched_batch is not None:
            assert tuple(live) == self.prelaunched_batch, "a batch pass of other lanes over a prelaunched one"
            self.prelaunched_batch = None
            self.events.append(("resume", tuple(live)))
        self.events.append(("batch", tuple(live)))
        return super().run_batch(live)

    def drain_batch(self):
        lanes, self.prelaunched_batch = self.prelaunched_batch, None
        self.events.append(("drain", lanes))
        records = {}
        for index in lanes:
            lane = self.items[index].chain
            with lane.loop_guard():
                records[index] = lane.mtp_step()
        return records


def make_early_lanes(monkeypatch, *, enabled: bool = True):
    monkeypatch.setenv(early_pass.EARLY_NEXT_PASS_ENV, "1" if enabled else "0")
    chain = FakeMTPChain()
    session = Qwen38ChatSession(chain, None, prefill_mode="chunked")
    sequence = vllm_adapter.Qwen38VLLMSequence(session)
    ext = FakeEarlyMTPLanes(chain, 2, spread=False, batch=True)
    return mtp_batch.Qwen38MTPBatchForCausalLM(sequence, lane_device=ext), ext


class LaneGate:
    """The plugin gate's per-row rule on the batch loop: yes unless a row's request reaches its ``max_tokens`` within
    a block after this step (``always``: yes regardless, a race)."""

    def __init__(self, loop: BatchLoop, *, always: bool = False) -> None:
        self.loop, self.always, self.calls = loop, always, 0

    def __call__(self, emitted):
        self.calls += 1
        if self.always:
            return None
        by_slot = {request["slot"]: request for request in self.loop.requests.values()}
        for row, tokens in emitted.items():
            request = by_slot[row]
            if len(request["out"]) + len(tokens) + K + 1 >= request["max"]:
                return "max_tokens"
        return None


def run_lanes(adapter, specs, *, always: bool = False, stagger: bool = False):
    loop = BatchLoop(adapter)
    gate = LaneGate(loop, always=always)
    forward = adapter.decode_forward
    adapter.decode_forward = lambda **kwargs: forward(early_next_pass=gate, **kwargs)
    first, second, third = specs
    loop.add(first, *specs[first])
    if stagger:
        for _ in range(3):
            loop.step()
    loop.add(second, *specs[second])
    while len(loop.requests) == 2:
        loop.step()
    loop.add(third, *specs[third])  # into the finished request's slot, next to a decoding lane
    return loop.run(), gate


@pytest.mark.parametrize("always", [False, True])
@pytest.mark.parametrize("stagger", [False, True])
def test_early_next_batch_pass_keeps_every_stream(monkeypatch, always, stagger) -> None:
    specs = {"a": (prompt(60, seed=5), 40), "b": (prompt(140, seed=6), 52), "c": (prompt(90, seed=8), 23)}
    plain, plain_ext = make_early_lanes(monkeypatch, enabled=False)
    expected, _ = run_lanes(plain, specs, stagger=stagger)
    for name, (ids, max_tokens) in specs.items():
        assert expected[name] == reference(ids, max_tokens)
    assert not any(kind == "prelaunch" for kind, _ in plain_ext.events)

    adapter, ext = make_early_lanes(monkeypatch)
    done, gate = run_lanes(adapter, specs, always=always, stagger=stagger)
    assert done == expected
    kinds = [kind for kind, _ in ext.events]
    assert kinds.count("prelaunch") >= 1 and gate.calls >= kinds.count("prelaunch")
    assert kinds.count("prelaunch") == kinds.count("resume") + kinds.count("drain")
    if not always:
        assert kinds.count("drain") == 0  # the gate refused every step whose next step is not the batch pass
    else:
        assert kinds.count("drain") >= 1  # a request ended on a prelaunched pass (as after a late abort)
    for item, plain_item in zip(ext.items, plain_ext.items):
        # the lanes' passes: the no-gate run's, plus (always) a drained pass at a request's end
        fed = [(position, tuple(tokens)) for position, tokens, _ in item.chain.passes]
        plain_fed = [(position, tuple(tokens)) for position, tokens, _ in plain_item.chain.passes]
        if not always:
            assert fed == plain_fed
    assert adapter.lanes.active_lanes() == [] and ext.prelaunched_batch is None
