# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D26 wiring without a device: the switch, the planner (modes, streams, counters, admission), the traces' accept
form, and the chain's device-decided split pass (launch order, no host stop, the decision from the statistics row,
the next pass's q source)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.tests.helpers.sampling import sampling_parameters
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_sampling as step
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_draft_sampling as mds
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2
from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import ZERO_EMBEDDING_TOKEN
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import mtp_spec_accept as msa
from models.demos.blackhole.qwen38_flash_next.ttnn.sampling import UniformStream

K = 4
RECOMMENDED = dict(temperature=1.0, top_p=0.95, top_k=20, seed=7)


def _request(**overrides):
    return step.Qwen38SamplingRequest(sampling_parameters(**{**RECOMMENDED, **overrides}))


def test_no_device_switch_defaults_on(expect_error) -> None:
    # D31: unset / empty is on, 0 off, anything else an error (as QWEN38_MTP_SAMPLED_DRAFTS since D21b)
    assert mtp_v2.spec_device_accept_from_env({}) is True
    assert mtp_v2.spec_device_accept_from_env({mtp_v2.SPEC_DEVICE_ACCEPT_ENV: ""}) is True
    assert mtp_v2.spec_device_accept_from_env({mtp_v2.SPEC_DEVICE_ACCEPT_ENV: " "}) is True
    assert mtp_v2.spec_device_accept_from_env({mtp_v2.SPEC_DEVICE_ACCEPT_ENV: "0"}) is False
    assert mtp_v2.spec_device_accept_from_env({mtp_v2.SPEC_DEVICE_ACCEPT_ENV: "1"}) is True
    with expect_error(ValueError, match=mtp_v2.SPEC_DEVICE_ACCEPT_ENV):
        mtp_v2.spec_device_accept_from_env({mtp_v2.SPEC_DEVICE_ACCEPT_ENV: "on"})
    assert mtp_v2.SPEC_DEVICE_ACCEPT_ENV == "QWEN38_MTP_SPEC_DEVICE_ACCEPT"


def test_no_device_admission_keeps_the_host_route_for_what_the_device_policy_refuses() -> None:
    assert step.spec_device_admission(None) is None
    assert step.spec_device_admission(_request()) is None
    assert step.spec_device_admission(_request(top_k=32, min_p=0.1, top_p=0.5)) is None
    for overrides in (dict(top_k=33), dict(presence_penalty=0.5), dict(repetition_penalty=1.1)):
        assert step.spec_device_admission(_request(**overrides)) is not None, overrides
    logprobs = step.Qwen38SamplingRequest(sampling_parameters(**RECOMMENDED), logprobs=True)
    assert step.spec_device_admission(logprobs) is not None
    with pytest.raises(ValueError):
        step.Qwen38SpecDevicePlanner(logprobs)


def test_no_device_planner_modes_and_streams() -> None:
    assert step.Qwen38SpecDevicePlanner(None).plan([1] * (K + 1), None, msa.MODE_SPEC_A) is mtp_v2.GREEDY_SPEC_PLAN
    request = _request()
    planner = step.Qwen38SpecDevicePlanner(request)
    stream, draft_stream = UniformStream(7), UniformStream(mds.draft_stream_seed(7))
    first = planner.plan([1] * (K + 1), None, msa.MODE_SPEC_A)  # bootstrap drafts: point mass
    assert first.mode == msa.MODE_POINT_MASS and first.sampled and first.previous_uniforms == ()
    assert first.accept_uniforms == tuple(stream.next_uniform() for _ in range(K + 1))
    assert first.draft_uniforms == tuple(draft_stream.next_uniform() for _ in range(K))  # the host path's draft stream
    assert first.draft_policy == request.device_policy()
    proposal = mds.Qwen38DraftProposal(torch.zeros(K, mds.ROW_WIDTH), request.device_policy(), first.draft_uniforms)
    for source in (msa.MODE_SPEC_A, msa.MODE_SPEC_B):
        plan = planner.plan([1] * (K + 1), proposal, source)
        assert plan.mode == source and plan.previous_uniforms == first.draft_uniforms
        assert plan.control_row(K).reshape(-1)[msa.CTL_MODE] == source
    other = mds.Qwen38DraftProposal(proposal.rows, _request(temperature=0.6).device_policy(), proposal.uniforms)
    assert planner.plan([1] * (K + 1), other, msa.MODE_SPEC_A).mode == msa.MODE_POINT_MASS


def test_no_device_planner_record_fills_the_request_counters() -> None:
    request = _request()
    planner = step.Qwen38SpecDevicePlanner(request)
    plan = planner.plan([1] * (K + 1), None, msa.MODE_SPEC_A)
    row = torch.full((16,), -1.0)
    row[: msa.STAT_RATIO] = torch.tensor([2, 2, 3, 77, 1, 0, 2, 9], dtype=torch.float32)
    row[msa.STAT_RATIO : msa.STAT_RATIO + 4] = torch.tensor([1.0, 1.0, 0.5, 0.25])
    row[msa.STAT_DRAWS] = 4
    spec = mtp_v2.parse_spec_statistics(row)
    assert spec.ratios == (1.0, 1.0, 0.5, 0.25) and not spec.draft_mismatch
    planner.record(plan, spec)
    missed = row.clone()
    missed[msa.STAT_MODE], missed[msa.STAT_MISS] = 1, 4
    planner.record(plan, mtp_v2.parse_spec_statistics(missed))
    assert mtp_v2.parse_spec_statistics(missed).draft_mismatch
    counters = request.mtp
    assert (counters.passes, counters.accepted_drafts, counters.draws, counters.resampled) == (2, 6, 8, 2)
    assert (counters.speculative_passes, counters.draft_mismatches, counters.guard_deviations) == (1, 1, 2)
    assert request.mtp_arithmetic == mtp_v2.DEVICE_ACCEPT_ARITHMETIC


def test_no_device_traces_take_the_accept_form_beside_the_split_only(expect_error) -> None:
    traces = mtp_v2.Qwen38TTNNMTPTraces(
        verify_first=None, draft=2, commit=3, verify_head=4, verify_tail=5, verify_accept=6
    )
    assert traces.form == "split" and 6 in traces.ids()
    with expect_error(ValueError, match="between the split head and tail"):
        mtp_v2.Qwen38TTNNMTPTraces(verify_first=1, draft=2, commit=3, verify_accept=6)


def _readback_values(accepted: int, token: int, first_draft: int, alignment: list[int]) -> torch.Tensor:
    values = torch.full((mtp_v2.READBACK_WIDTH,), float(ZERO_EMBEDDING_TOKEN))
    values[0], values[1], values[2] = float(accepted), float(token), float(first_draft)
    values[3 : 3 + len(alignment)] = torch.tensor(alignment, dtype=torch.float32)
    return values


def _spec_row(*, mode, requested, accepted, token, miss=0, draws=5) -> torch.Tensor:
    row = torch.full((16,), -1.0)
    row[: msa.STAT_RATIO] = torch.tensor([mode, requested, accepted, token, 0, miss, 0, 3], dtype=torch.float32)
    row[msa.STAT_DRAWS] = draws
    return row


def test_no_device_chain_runs_head_accept_tail_without_a_host_stop(monkeypatch) -> None:
    """The device-decided split pass: control row, head, accept, tail, draft, one wide-row read and the statistics
    row; the decision is the device's (planner recorded), the next pass sees the proposal and its q source."""

    events: list[str] = []
    monkeypatch.setattr(mtp_v2, "_validate_draft_state", lambda *args: None)
    monkeypatch.setattr(mtp_v2, "commit_verify_host", lambda verify, accepted: events.append(f"commit_host {accepted}"))
    monkeypatch.setattr(
        mtp_v2, "write_spec_control", lambda model, verify, plan: events.append(f"control mode={plan.mode}")
    )
    monkeypatch.setattr(mtp_v2, "read_verify_head", lambda *args, **kwargs: pytest.fail("a host stop"))
    monkeypatch.setattr(mtp_v2, "write_verify_decision", lambda *args: pytest.fail("a host decision write"))
    passes = iter([(1, 501, 601, 9), (4, 502, 602, 9)])
    current: dict[str, int] = {}

    def read_pass_row_sampled(verify, draft):
        accepted, token, first, _ = current["pass"]
        drafts = [11, 12, 13, 14]
        values = _readback_values(accepted, token, first, drafts[:accepted] + [token])
        readback = mtp_v2._verify_readback(values, rows=K + 1)
        events.append("read wide row")
        return readback, (token, first, 21, 22, 23), torch.zeros(K, mds.ROW_WIDTH)

    def read_spec_statistics(verify):
        accepted, token, _, _ = current["pass"]
        events.append("read statistics")
        mode = current["mode"]
        return mtp_v2.parse_spec_statistics(_spec_row(mode=mode, requested=mode, accepted=accepted, token=token))

    monkeypatch.setattr(mtp_v2, "read_pass_row_sampled", read_pass_row_sampled)
    monkeypatch.setattr(mtp_v2, "read_spec_statistics", read_spec_statistics)
    monkeypatch.setattr(mtp_v2, "write_verify_ple_rows", lambda *args, **kwargs: events.append("ple rows"))
    monkeypatch.setattr(mtp_v2, "write_verify_inputs", lambda *args, **kwargs: events.append("inputs"))
    names = {1: "commit", 2: "draft", 4: "head", 5: "tail", 6: "accept"}
    traces = mtp_v2.Qwen38TTNNMTPTraces(
        verify_first=None, draft=2, commit=3, verify_head=4, verify_tail=5, verify_accept=6
    )
    names[3] = "commit"
    sampler = SimpleNamespace(drafts=K)
    verify = SimpleNamespace(
        drafts=K, rows=K + 1, split=SimpleNamespace(spec_control=object(), draft_sampler=sampler, statistics=object())
    )
    request = _request()
    planner = step.Qwen38SpecDevicePlanner(request)
    chain = mtp_v2.Qwen38TTNNMTPChain(
        SimpleNamespace(allocated_context=1 << 16),
        verify,
        SimpleNamespace(),
        traces,
        SimpleNamespace(),
        replay=lambda trace: events.append(names[trace]),
        enqueue=lambda trace: events.append(names[trace]),
        position=100,
        head_output=SimpleNamespace(),
        decide=lambda *args: pytest.fail("the host decided"),
        spec_planner=planner,
    )
    current.update({"pass": next(passes), "mode": msa.MODE_POINT_MASS})
    record = chain.bootstrap([500, 1, 1, 1, 1])
    assert events == [
        "inputs",
        "control mode=1",
        "head",
        "accept",
        "tail",
        "draft",
        "read wide row",
        "read statistics",
        "commit_host 1",
    ]
    assert record.committed == (11, 501) and record.decision.statistics["device_spec"]
    assert record.decision.draft_uniforms is not None and chain.draft_proposal is not None
    assert chain.q_source == msa.MODE_SPEC_A and chain.spec_passes == 1
    events.clear()
    current.update({"pass": next(passes), "mode": msa.MODE_SPEC_A})
    record = chain.step()
    assert events[:3] == ["commit", "ple rows", "control mode=2"] and "read statistics" in events
    assert record.committed == (11, 12, 13, 14, 502) and record.decision.statistics["speculative"]
    assert (request.mtp.passes, request.mtp.speculative_passes, request.mtp.draft_mismatches) == (2, 1, 0)
    # a planned mode the device did not run is an error, as is a decision the pass row does not carry
    current.update({"pass": (0, 503, 603, 9), "mode": msa.MODE_POINT_MASS})
    with pytest.raises(RuntimeError, match="host planned"):
        chain.step()


def test_no_device_a_lanes_own_pass_reads_q_source_b_from_its_batch_segment(monkeypatch) -> None:
    """After a batch pass the lane's next drafts' q rows sit in its segment of the batch wide row: the lane's own
    (B=1) accept program reads source B there, the batch program likewise; a chat chain (no batch) keeps B = A."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_batch

    seen = []
    monkeypatch.setattr(mtp_v2, "spec_accept_ready", lambda verify: True)
    monkeypatch.setattr(
        mtp_v2.spec_accept_module, "mtp_spec_accept", lambda specs, **kwargs: seen.extend(specs) or "statistics"
    )
    monkeypatch.setattr(mtp_v2, "_tensor_key", lambda tensor: 0)
    monkeypatch.setattr(mtp_v2, "Qwen38TTNNVerifyHeadOutput", SimpleNamespace)
    sampler = SimpleNamespace(
        wide_row="own wide", pass_row_width=40, constants=SimpleNamespace(policy_row=1, weight_table=2),
        uniforms=3, q_index=4,
    )  # fmt: skip
    split = SimpleNamespace(
        draft_sampler=sampler, spec_control=5, accept_tile=6, accept_index=7, next_token=8, alignment_tokens=9,
        statistics=10,
    )  # fmt: skip
    verify = SimpleNamespace(split=split, draft_lanes=11, rows=K + 1)
    head = SimpleNamespace(active=True, readback="head row")
    batch = SimpleNamespace(wide_row="batch wide", wide_width=300)
    assert mtp_batch.lane_q_source_b(SimpleNamespace(wide_row=None), 1) == {}
    keywords = mtp_batch.lane_q_source_b(batch, 1)
    assert keywords == dict(q_b="batch wide", q_b_offset=300 + mtp_batch.PASS_ROW_WIDTH)
    mtp_v2.forward_spec_accept(verify, head, **keywords)
    mtp_v2.forward_spec_accept(verify, head)
    own_after_batch, chat = seen
    assert (own_after_batch.q_a, own_after_batch.q_a_offset) == ("own wide", 40)
    assert (own_after_batch.q_b, own_after_batch.q_b_offset) == ("batch wide", 300 + mtp_batch.PASS_ROW_WIDTH)
    assert (chat.q_b, chat.q_b_offset) == ("own wide", 40)


def test_no_device_the_batch_warm_compiles_each_lanes_batch_bound_accept(monkeypatch) -> None:
    """The lanes' own accept traces bind q source B to the batch wide row (compile-time offsets: one program per lane);
    the batch warm (misses allowed) runs each in mode 0 before the captures (misses forbidden)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_batch

    calls = []
    monkeypatch.setattr(mtp_v2, "_upload_replicated", lambda *args, **kwargs: "zero head")
    monkeypatch.setattr(mtp_batch.ttnn, "deallocate", lambda tensor: calls.append(("free", tensor)))
    monkeypatch.setattr(mtp_batch.ttnn, "synchronize_device", lambda mesh: None)
    monkeypatch.setattr(mtp_v2, "write_spec_control", lambda model, verify, plan: calls.append(("control", verify, plan.mode)))
    monkeypatch.setattr(
        mtp_v2,
        "forward_spec_accept",
        lambda verify, head, **keywords: calls.append(("accept", verify, head.readback, keywords["q_b_offset"])),
    )
    monkeypatch.setattr(
        mtp_v2, "read_spec_statistics", lambda verify: mtp_v2.parse_spec_statistics(_spec_row(mode=0, requested=0, accepted=0, token=0))
    )
    batch = SimpleNamespace(
        rows=K + 1, wide_row="batch wide", wide_width=300, lanes=[SimpleNamespace(verify="v0"), SimpleNamespace(verify="v1")]
    )
    model = SimpleNamespace(mesh_device=None, mesh_contract=None)
    assert mtp_batch.warm_lane_spec_accept(model, batch) == [True, True]
    p = mtp_batch.PASS_ROW_WIDTH
    assert calls == [
        ("control", "v0", msa.MODE_GREEDY), ("accept", "v0", "zero head", p),
        ("control", "v1", msa.MODE_GREEDY), ("accept", "v1", "zero head", 300 + p),
        ("free", "zero head"),
    ]  # fmt: skip


def test_no_device_the_batch_warm_runs_the_lane_accept_warm_last(monkeypatch) -> None:
    """``warm_batch`` (switch on) order: the batch accept's greedy copies, then the tail and the draft (which read the
    lanes' decision buffers), the commit, and only then the lanes' own accept warm (which overwrites those buffers):
    the tail and the commit see the greedy decisions, the split comparison holds, the report carries both D26 fields."""

    import contextlib

    from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_batch

    events: list[tuple] = []
    decisions: dict[str, tuple[int, int]] = {}  # the lanes' split decision buffers (accepted, next token)
    lanes = [
        SimpleNamespace(
            verify=f"v{u}", draft=f"d{u}", view=u,
            state=SimpleNamespace(position=SimpleNamespace(read=lambda: 0, reset=lambda *args: None)),
        )
        for u in range(2)
    ]  # fmt: skip
    batch = SimpleNamespace(rows=K + 1, sampled=True, lanes=lanes, draft_samplers=None, wide_row="batch wide", wide_width=300)
    model = SimpleNamespace(mesh_device=None, mesh_contract=None)
    greedy = {"v0": (2, 701), "v1": (3, 702)}
    readback = lambda: SimpleNamespace(accepted=1, next_token=5, first_draft=6, argmaxes=list(range(K + 1)))
    head_of = lambda verify: SimpleNamespace(
        accepted=greedy[verify][0], next_token=greedy[verify][1], argmaxes=[1] * (K + 1), candidate_rows=torch.zeros(1)
    )
    released = SimpleNamespace(release_tensors=lambda: None)
    head_lanes = iter(["v0", "v1"])  # the B=1 head references, lane by lane

    def tail(model_, batch_, head, **kwargs):
        events.append(("tail", dict(decisions)))
        return released

    def commit(model_, batch_, **kwargs):
        events.append(("commit", dict(decisions)))

    def lane_accept(verify, head, **keywords):
        events.append(("lane accept", verify, keywords["q_b_offset"]))
        decisions[verify] = (0, 0)  # the zero head's verdict

    v2 = {
        "write_verify_inputs": lambda *args, **kwargs: None,
        "forward_verify": lambda *args, **kwargs: released,
        "forward_draft": lambda *args, **kwargs: None,
        "read_pass_row": lambda verify, draft: (readback(), [1] * (K + 1)),
        "forward_verify_head": lambda *args, **kwargs: released,
        "read_verify_head": lambda head, rows: head_of(next(head_lanes)),
        "decide_greedy": lambda tokens, head: SimpleNamespace(accepted=head.accepted, next_token=head.next_token),
        "write_verify_decision": lambda model_, verify, d: decisions.__setitem__(verify, (d.accepted, d.next_token)),
        "write_spec_control": lambda model_, verify, plan: events.append(("control", verify, plan.mode)),
        "read_spec_statistics": lambda verify: SimpleNamespace(mode=0, accepted=decisions[verify][0], token=decisions[verify][1]),
        "forward_spec_accept": lane_accept,
        "_upload_replicated": lambda *args, **kwargs: "zero head",
    }  # fmt: skip
    for name, value in v2.items():
        monkeypatch.setattr(mtp_v2, name, value)
    heads = [head_of("v0"), head_of("v1")]
    rows = [(readback(), [1] * (K + 1)), (readback(), [1] * (K + 1))]
    mb = {
        "forward_verify_batch": lambda *args, **kwargs: released,
        "forward_draft_batch": lambda *args, **kwargs: events.append(("draft",)),
        "read_batch_pass_rows": lambda batch_: rows,
        "forward_verify_head_batch": lambda *args, **kwargs: released,
        "read_batch_head": lambda head, batch_: heads,
        "spec_accept_batch_ready": lambda batch_: True,
        "forward_spec_accept_batch": lambda batch_, head: events.append(("batch accept", dict(decisions))),
        "forward_verify_tail_batch": tail,
        "forward_commit_batch": commit,
    }  # fmt: skip
    for name, value in mb.items():
        monkeypatch.setattr(mtp_batch, name, value)
    monkeypatch.setattr(mtp_batch.ttnn, "synchronize_device", lambda mesh: None)
    monkeypatch.setattr(mtp_batch.ttnn, "deallocate", lambda tensor: None)
    report = mtp_batch.warm_batch(model, batch, paged_view=lambda view: contextlib.nullcontext())
    order = {name: max(i for i, event in enumerate(events) if event[0] == name) for name in ("tail", "commit")}
    first_lane = min(i for i, event in enumerate(events) if event[0] == "lane accept")
    assert order["tail"] < first_lane and order["commit"] < first_lane
    assert dict(events[order["tail"]][1]) == greedy and dict(events[order["commit"]][1]) == greedy
    assert report["spec_equal"] == [True, True] and report["spec_lane_copy"] == [True, True]
    assert report["split_equal"] == [True, True] and report["equal"]
    assert [event[2] for event in events if event[0] == "lane accept"] == [
        mtp_batch.PASS_ROW_WIDTH, 300 + mtp_batch.PASS_ROW_WIDTH
    ]  # fmt: skip
