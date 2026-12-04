# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D39 without a device: the drafter-only (bf4) LM head serves only the passes whose next drafts are sampled draws.
The head lookup and its capture scope, the split form's sampled-draft twins (B=1 traces, the batch traces), the pass
loop's and the batch pass's choice between the twins and the verify head's tail and draft, the trace reserve, and the
launchers' default (TP2, <= 32k, 1-2 sequences)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.sampling import sampling_parameters
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chain_mtp_lanes as lanes_module
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_sampling as step
from models.demos.blackhole.qwen38_flash_next.ttnn import hybrid
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_batch
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_draft_sampling as mds
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import draft_lm_head_plan
from models.demos.blackhole.qwen38_flash_next.ttnn.device_sampler import Qwen38DeviceSamplerPolicy
from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import ZERO_EMBEDDING_TOKEN
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import mtp_spec_accept as msa

K = 4
TOOLS = Path(__file__).resolve().parents[1] / "tools"
SAMPLED = dict(temperature=1.0, top_p=0.95, top_k=20, seed=7)


def _model(copy: bool = True):
    verify_head = object()
    draft_head = object() if copy else verify_head
    return SimpleNamespace(model_io=SimpleNamespace(lm_head=verify_head, draft_lm_head=draft_head))


def _policy(**overrides):
    return step.Qwen38SamplingRequest(sampling_parameters(**{**SAMPLED, **overrides})).device_policy()


GREEDY_POLICY = Qwen38DeviceSamplerPolicy.greedy_policy()  # the device sampler's greedy row (argmax drafts)


# --------------------------------------------------------------------------- the head and its scope


def test_no_device_kill_switch_values_share_the_verify_head() -> None:
    for value in ("off", "0", "none", "shared", "OFF", ""):
        assert draft_lm_head_plan({"QWEN38_MTP_DRAFT_LM_HEAD_DTYPE": value}).dtype is None
    assert draft_lm_head_plan({"QWEN38_MTP_DRAFT_LM_HEAD_DTYPE": "bf4"}).dtype == ttnn.bfloat4_b
    # bf8 is the verify head's own dtype: the builder shares the head (no copy)
    assert draft_lm_head_plan({"QWEN38_MTP_DRAFT_LM_HEAD_DTYPE": "bf8"}).dtype == ttnn.bfloat8_b


def test_no_device_the_copy_serves_only_inside_the_sampled_scope(expect_error) -> None:
    model = _model()
    verify_head, draft_head = model.model_io.lm_head, model.model_io.draft_lm_head
    assert mtp_v2.has_drafter_head_copy(model)
    assert mtp_v2.drafter_lm_head(model) is verify_head  # greedy forms, argmax drafts, eager bodies
    with mtp_v2.sampled_draft_head(model):
        assert mtp_v2.drafter_lm_head(model) is draft_head
        with expect_error(RuntimeError, match="already selected"):
            with mtp_v2.sampled_draft_head(model):
                pass
    assert mtp_v2.drafter_lm_head(model) is verify_head
    with pytest.raises(KeyError):  # allow-pytest.raises: the scope resets even when the capture fails
        with mtp_v2.sampled_draft_head(model):
            raise KeyError("capture failed")
    assert mtp_v2.drafter_lm_head(model) is verify_head
    shared = _model(copy=False)
    assert not mtp_v2.has_drafter_head_copy(shared)
    with expect_error(ValueError, match="drafter-only LM head copy"):
        mtp_v2.sampled_draft_head(shared)
    legacy = SimpleNamespace(model_io=SimpleNamespace(lm_head=verify_head))
    assert mtp_v2.drafter_lm_head(legacy) is verify_head and not mtp_v2.has_drafter_head_copy(legacy)


def test_no_device_twins_need_a_copy_and_a_draft_sampler() -> None:
    assert mtp_v2.sampled_head_twins_wanted(_model(), object())
    assert not mtp_v2.sampled_head_twins_wanted(_model(), None)  # QWEN38_MTP_SAMPLED_DRAFTS=0: argmax drafts only
    assert not mtp_v2.sampled_head_twins_wanted(_model(copy=False), object())  # the kill switch / other launches


def test_no_device_twins_need_the_row_a_and_greedy_from_row_forms() -> None:
    # the program-only warm covers the 1-row (B-row) head forms; D37 items 7b and 2 off run the R-row head instead
    assert mtp_v2.sampled_head_forms_supported(environ={})
    assert not mtp_v2.sampled_head_forms_supported(environ={"QWEN38_FUSED_OFF": "mtp_tail_row_a"})
    assert not mtp_v2.sampled_head_forms_supported(environ={"QWEN38_FUSED_OFF": "sampler_greedy_from_row"})
    assert mtp_v2.sampled_head_forms_supported(SimpleNamespace(greedy_from_row=True), environ={})
    assert not mtp_v2.sampled_head_forms_supported(SimpleNamespace(greedy_from_row=False), environ={})
    assert not mtp_v2.sampled_head_twins_wanted(_model(), object(), SimpleNamespace(greedy_from_row=False))


def _warm_fakes(monkeypatch, model):
    """Record the program-only warms' head calls: which head (the copy in scope), the logits form and the target."""

    calls = []
    monkeypatch.setattr(mtp_v2, "drafter_logits", lambda head, hidden, *, chunks: ("logits", head, hidden, chunks))
    monkeypatch.setattr(
        mtp_v2,
        "split_candidate_rows",
        lambda head, logits, split, *, into: calls.append((head, logits, into, mtp_v2.drafter_lm_head(model))) or into,
    )
    monkeypatch.setattr(mtp_v2, "release_logits", lambda logits: None)
    monkeypatch.setattr(mtp_v2, "_deallocate", lambda *tensors: None)
    return calls


def test_no_device_b1_twin_warm_runs_the_copy_without_a_model_pass(monkeypatch) -> None:
    model = _model()
    sampler = SimpleNamespace(first_row="first_row", scratch_row="scratch_row")
    split = SimpleNamespace(draft_sampler=sampler, greedy_from_row=True, fused_candidates=False)
    alignment = SimpleNamespace(residual="residual", final_mixer=lambda residual: ("hidden", residual))
    verify = SimpleNamespace(split=split, alignment=alignment)
    for name in ("forward_verify", "forward_verify_head", "forward_verify_tail", "forward_draft", "forward_commit"):
        monkeypatch.setattr(mtp_v2, name, lambda *a, **k: pytest.fail("the twin warm must not run a model pass"))
    calls = _warm_fakes(monkeypatch, model)
    assert mtp_v2.warm_sampled_head_programs(model, verify)
    draft_head = model.model_io.draft_lm_head
    assert [into for *_, into, _ in calls] == ["first_row", "scratch_row"]  # the row-a head, a draft step
    for head, logits, _into, in_scope in calls:
        assert head is draft_head and in_scope is draft_head and logits[1] is draft_head
        assert logits[2] == ("hidden", "residual")
    assert mtp_v2.drafter_lm_head(model) is model.model_io.lm_head  # the scope closed
    calls.clear()
    assert not mtp_v2.warm_sampled_head_programs(_model(copy=False), verify)  # kill switch: nothing to compile
    no_sampler = SimpleNamespace(split=SimpleNamespace(draft_sampler=None, greedy_from_row=True), alignment=alignment)
    assert not mtp_v2.warm_sampled_head_programs(model, no_sampler)
    assert calls == []


def test_no_device_batch_twin_warm_runs_the_copy_without_a_model_pass(monkeypatch) -> None:
    model = _model()
    split = SimpleNamespace(greedy_from_row=True, fused_candidates=False)
    alignment = SimpleNamespace(
        residual=SimpleNamespace(tensor_topology=lambda: "topology"),
        final_mixer=SimpleNamespace(rows=lambda rows_in, flat_views: ("hidden", rows_in)),
    )
    lanes = [SimpleNamespace(verify=SimpleNamespace(split=split, alignment=alignment)) for _ in range(2)]
    batch = SimpleNamespace(lanes=lanes, batch=2, draft_rows="draft_rows", draft_samplers=[object(), object()])

    class RowsIn:
        def update_tensor_topology(self, topology):
            self.topology = topology

    rows_in = RowsIn()
    monkeypatch.setattr(mtp_batch, "ttnn", SimpleNamespace(DRAM_MEMORY_CONFIG="dram", concat=lambda *a, **k: rows_in))
    monkeypatch.setattr(mtp_batch, "_deallocate", lambda *tensors: None)
    for name in ("forward_verify_batch", "forward_verify_head_batch", "forward_verify_tail_batch", "forward_draft_batch"):
        monkeypatch.setattr(mtp_batch, name, lambda *a, **k: pytest.fail("the twin warm must not run a model pass"))
    calls = _warm_fakes(monkeypatch, model)
    rows_seen = []
    monkeypatch.setattr(
        mtp_v2,
        "head_logits_rows",
        lambda m, hidden, *, rows: rows_seen.append(rows) or ("logits", mtp_v2.drafter_lm_head(m), hidden),
    )
    assert mtp_batch.warm_batch_sampled_head_programs(model, batch)
    draft_head = model.model_io.draft_lm_head
    assert rows_seen == [2] and rows_in.topology == "topology"
    ((head, logits, into, in_scope),) = calls
    assert head is draft_head and in_scope is draft_head and logits[1] is draft_head and into == "draft_rows"
    assert mtp_v2.drafter_lm_head(model) is model.model_io.lm_head
    assert not mtp_batch.warm_batch_sampled_head_programs(_model(copy=False), batch)


def test_no_device_serve_warms_have_no_twin_model_pass() -> None:
    # D37's lesson: a warm-up for new programs must not run the MoE layers (it moves the expert cache at serve start)
    chat = (TOOLS / "qwen38_chat_session.py").read_text()
    assert '"split_sampled_head"' not in chat  # the old twin warm form (a verify pass per residue)
    warm = chat.index("warm_mtp_chain(chain_mtp)")
    assert chat.index("mtp_v2.warm_sampled_head_programs(model, chain_mtp.verify)", warm) < chat.index(
        'marker("after-chat-mtp-warm-pass")', warm
    )
    batch = (Path(mtp_batch.__file__)).read_text()
    assert "sampled_head_verdict_equal" not in batch
    assert 'report["sampled_head"] = warm_batch_sampled_head_programs(model, batch)' in batch


def test_no_device_sampled_draws_are_the_non_greedy_policies() -> None:
    assert not mtp_v2.draws_sampled(None)  # greedy requests, logprobs, vLLM's half-pass verdicts
    assert not mtp_v2.draws_sampled(GREEDY_POLICY)
    assert mtp_v2.draws_sampled(_policy())


# --------------------------------------------------------------------------- the B=1 traces and pass loop


def test_no_device_split_traces_take_both_twins_or_none(expect_error) -> None:
    plain = mtp_v2.Qwen38TTNNMTPTraces(verify_first=None, draft=2, commit=3, verify_head=4, verify_tail=5)
    assert not plain.sampled_head
    assert plain.tail_and_draft(True) == (5, 2, False) and plain.tail_and_draft(False) == (5, 2, False)
    twins = mtp_v2.Qwen38TTNNMTPTraces(
        verify_first=None,
        draft=2,
        commit=3,
        verify_head=4,
        verify_tail=5,
        verify_tail_sampled_head=7,
        draft_sampled_head=8,
    )
    assert twins.sampled_head and {7, 8} <= set(twins.ids())
    assert twins.tail_and_draft(True) == (7, 8, True)
    assert twins.tail_and_draft(False) == (5, 2, False)
    with expect_error(ValueError, match="tail and the draft together"):
        mtp_v2.Qwen38TTNNMTPTraces(
            verify_first=None, draft=2, commit=3, verify_head=4, verify_tail=5, verify_tail_sampled_head=7
        )
    with expect_error(ValueError, match="belong to the split verify"):
        mtp_v2.Qwen38TTNNMTPTraces(
            verify_first=1, draft=2, commit=3, verify_tail_sampled_head=7, draft_sampled_head=8
        )


def _readback_values(accepted: int, token: int, first_draft: int, alignment: list[int]) -> torch.Tensor:
    values = torch.full((mtp_v2.READBACK_WIDTH,), float(ZERO_EMBEDDING_TOKEN))
    values[0], values[1], values[2] = float(accepted), float(token), float(first_draft)
    values[3 : 3 + len(alignment)] = torch.tensor(alignment, dtype=torch.float32)
    return values


NAMES = {1: "verify", 2: "draft", 3: "commit", 4: "head", 5: "tail", 6: "accept", 7: "tail_s", 8: "draft_s"}


def _twin_traces(**extra):
    return mtp_v2.Qwen38TTNNMTPTraces(
        verify_first=None,
        draft=2,
        commit=3,
        verify_head=4,
        verify_tail=5,
        verify_tail_sampled_head=7,
        draft_sampled_head=8,
        **extra,
    )


def _patch_pass_rows(monkeypatch, events, current) -> None:
    def read_pass_row_sampled(verify, draft):
        accepted, token, first = current["pass"]
        drafts = [11, 12, 13, 14]
        values = _readback_values(accepted, token, first, drafts[:accepted] + [token])
        return mtp_v2._verify_readback(values, rows=K + 1), (token, first, 21, 22, 23), torch.zeros(K, mds.ROW_WIDTH)

    monkeypatch.setattr(mtp_v2, "_validate_draft_state", lambda *args: None)
    monkeypatch.setattr(mtp_v2, "commit_verify_host", lambda verify, accepted: None)
    monkeypatch.setattr(mtp_v2, "read_pass_row_sampled", read_pass_row_sampled)
    monkeypatch.setattr(mtp_v2, "write_verify_ple_rows", lambda *args, **kwargs: None)
    monkeypatch.setattr(mtp_v2, "write_verify_inputs", lambda *args, **kwargs: None)


def _chain(traces, events, **kwargs):
    verify = SimpleNamespace(
        drafts=K,
        rows=K + 1,
        split=SimpleNamespace(spec_control=object(), draft_sampler=SimpleNamespace(drafts=K), statistics=object()),
    )
    return mtp_v2.Qwen38TTNNMTPChain(
        SimpleNamespace(allocated_context=1 << 16),
        verify,
        SimpleNamespace(),
        traces,
        SimpleNamespace(),
        replay=lambda trace: events.append(NAMES[trace]),
        enqueue=lambda trace: events.append(NAMES[trace]),
        position=100,
        head_output=SimpleNamespace(),
        **kwargs,
    )


@pytest.mark.parametrize("sampled", [True, False])
def test_no_device_host_decided_pass_takes_the_twins_for_sampled_draws(monkeypatch, sampled: bool) -> None:
    """The host-decided split pass (head, verdict, tail, draft): the decision's draft policy picks the tail and the
    draft; argmax drafts (a greedy verdict, logprobs) keep the verify head's."""

    events: list[str] = []
    current = {"pass": (1, 501, 601)}
    _patch_pass_rows(monkeypatch, events, current)
    head = mtp_v2.Qwen38TTNNVerifyHeadReadback(1, 501, (11, 501, 0, 0, 0), torch.zeros(K + 1, 128))
    monkeypatch.setattr(mtp_v2, "read_verify_head", lambda *args, **kwargs: head)
    monkeypatch.setattr(mtp_v2, "write_verify_decision", lambda *args: events.append("decision"))
    policy = _policy() if sampled else None

    def decide(tokens, head):
        return mtp_v2.Qwen38TTNNVerifyDecision(
            1,
            501,
            (11, 501, ZERO_EMBEDDING_TOKEN, ZERO_EMBEDDING_TOKEN, ZERO_EMBEDDING_TOKEN),
            {},
            draft_policy=policy,
            draft_uniforms=(0.25,) * K if sampled else None,
        )

    monkeypatch.setattr(mds, "proposal_for", lambda *args: None)
    chain = _chain(_twin_traces(), events, decide=decide)
    chain.bootstrap([500, 1, 1, 1, 1])
    expected = ["tail_s", "draft_s"] if sampled else ["tail", "draft"]
    assert events == ["head", "decision", *expected]
    assert chain.sampled_head_passes == int(sampled)


@pytest.mark.parametrize("kind", ["sampled", "greedy", "none"])
def test_no_device_device_decided_pass_takes_the_twins_for_sampled_draws(monkeypatch, kind: str) -> None:
    """The D26 device-decided split pass: the plan's draft policy (known before the head) picks the tail and draft."""

    events: list[str] = []
    current = {"pass": (1, 501, 601)}
    _patch_pass_rows(monkeypatch, events, current)
    monkeypatch.setattr(mtp_v2, "write_spec_control", lambda *args: events.append("control"))
    monkeypatch.setattr(mtp_v2, "read_verify_head", lambda *args, **kwargs: pytest.fail("a host stop"))
    monkeypatch.setattr(mds, "proposal_for", lambda *args: None)

    def read_spec_statistics(verify):
        row = torch.full((16,), -1.0)
        mode = msa.MODE_POINT_MASS
        row[: msa.STAT_RATIO] = torch.tensor([mode, mode, 1, 501, 0, 0, 0, 3], dtype=torch.float32)
        row[msa.STAT_DRAWS] = 5
        return mtp_v2.parse_spec_statistics(row)

    monkeypatch.setattr(mtp_v2, "read_spec_statistics", read_spec_statistics)
    policy = {"sampled": _policy(), "greedy": GREEDY_POLICY, "none": None}[kind]
    plan = mtp_v2.Qwen38TTNNSpecPlan(
        msa.MODE_POINT_MASS,
        draft_policy=policy,
        draft_uniforms=(0.25,) * K if kind == "sampled" else None,
        sampled=True,
    )
    planner = SimpleNamespace(plan=lambda *args: plan, record=lambda *args: None)
    chain = _chain(
        _twin_traces(verify_accept=6), events, decide=lambda *args: pytest.fail("the host decided"), spec_planner=planner
    )
    monkeypatch.setattr(mtp_v2, "spec_accept_ready", lambda verify: True)
    chain.bootstrap([500, 1, 1, 1, 1])
    expected = ["tail_s", "draft_s"] if kind == "sampled" else ["tail", "draft"]
    assert events == ["control", "head", "accept", *expected]
    assert chain.sampled_head_passes == int(kind == "sampled")


@pytest.mark.parametrize("device", [False, True])
@pytest.mark.parametrize("sampled", [True, False])
def test_no_device_prelaunched_pass_takes_the_twins_by_the_same_policy(monkeypatch, device: bool, sampled: bool) -> None:
    """D42: a prelaunched split pass (the head launched up to its first cut by ``prelaunch``) resumes in
    ``_finish_pass(resumed=...)``; its tail and draft are picked by the plan's (device) or the decision's (host) draft
    policy exactly as an unprelaunched pass picks them; the early path changes nothing the choice reads."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import early_pass

    events: list[str] = []
    current = {"pass": (1, 501, 601)}
    _patch_pass_rows(monkeypatch, events, current)
    monkeypatch.setattr(mds, "proposal_for", lambda *args: None)
    monkeypatch.setattr(early_pass, "resume_prefix", lambda pending: events.append("resume"))
    policy = _policy() if sampled else None
    uniforms = (0.25,) * K if sampled else None
    head = mtp_v2.Qwen38TTNNVerifyHeadReadback(1, 501, (11, 501, 0, 0, 0), torch.zeros(K + 1, 128))
    monkeypatch.setattr(mtp_v2, "read_verify_head", lambda *args, **kwargs: head)
    monkeypatch.setattr(mtp_v2, "write_verify_decision", lambda *args: events.append("decision"))

    def decide(tokens, head):
        return mtp_v2.Qwen38TTNNVerifyDecision(
            1,
            501,
            (11, 501, ZERO_EMBEDDING_TOKEN, ZERO_EMBEDDING_TOKEN, ZERO_EMBEDDING_TOKEN),
            {},
            draft_policy=policy,
            draft_uniforms=uniforms,
        )

    chain = _chain(_twin_traces(verify_accept=6), events, decide=decide)
    chain.bootstrap([500, 1, 1, 1, 1])
    events.clear()
    plan = None
    if device:
        plan = mtp_v2.Qwen38TTNNSpecPlan(msa.MODE_POINT_MASS, draft_policy=policy, draft_uniforms=uniforms, sampled=True)

        def read_spec_statistics(verify):
            row = torch.full((16,), -1.0)
            mode = msa.MODE_POINT_MASS
            row[: msa.STAT_RATIO] = torch.tensor([mode, mode, 1, 501, 0, 0, 0, 3], dtype=torch.float32)
            row[msa.STAT_DRAWS] = 5
            return mtp_v2.parse_spec_statistics(row)

        monkeypatch.setattr(mtp_v2, "read_spec_statistics", read_spec_statistics)
        chain.spec_planner = SimpleNamespace(plan=lambda *args: plan, record=lambda *args: None)
        monkeypatch.setattr(mtp_v2, "spec_accept_ready", lambda verify: True)
    before = chain.sampled_head_passes
    chain._finish_pass(list(chain.next_tokens), {}, resumed=("verify_head", plan, object()))
    expected = ["tail_s", "draft_s"] if sampled else ["tail", "draft"]
    middle = ["accept"] if device else ["decision"]
    assert events == ["resume", *middle, *expected]
    assert chain.sampled_head_passes - before == int(sampled)


def test_no_device_the_fused_pass_keeps_its_own_draft(monkeypatch) -> None:
    events: list[str] = []
    traces = mtp_v2.Qwen38TTNNMTPTraces(verify_first=1, draft=2, commit=3)
    monkeypatch.setattr(mtp_v2, "_validate_draft_state", lambda *args: None)
    monkeypatch.setattr(mtp_v2, "write_verify_inputs", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        mtp_v2,
        "read_pass_row",
        lambda verify, draft: (
            mtp_v2._verify_readback(_readback_values(0, 501, 601, [501]), rows=K + 1),
            (501, 601, 21, 22, 23),
        ),
    )
    monkeypatch.setattr(mtp_v2, "commit_verify_host", lambda verify, accepted: None)
    chain = mtp_v2.Qwen38TTNNMTPChain(
        SimpleNamespace(allocated_context=1 << 16),
        SimpleNamespace(drafts=K, rows=K + 1, split=None),
        SimpleNamespace(),
        traces,
        SimpleNamespace(),
        replay=lambda trace: events.append(NAMES[trace]),
        position=100,
    )
    chain.bootstrap([500, 1, 1, 1, 1])
    assert events == ["verify", "draft"] and chain.sampled_head_passes == 0


# --------------------------------------------------------------------------- the batch (B=2)


def test_no_device_batch_traces_twins() -> None:
    output = SimpleNamespace(name="twin output")
    traces = mtp_batch.Qwen38TTNNMTPBatchTraces(
        commit=1, verify=2, draft=3, verify_output=SimpleNamespace(), verify_head=4, verify_tail=5, split_draft=6
    )
    assert not traces.sampled_head and traces.tail_and_draft(True) == (5, 6, False)
    traces.verify_tail_sampled_head, traces.split_draft_sampled_head = 7, 8
    traces.split_output_sampled_head = output
    assert traces.tail_and_draft(True) == (7, 8, True) and traces.tail_and_draft(False) == (5, 6, False)
    assert {7, 8} <= set(traces.handles()) and output in traces.outputs()


def test_no_device_the_batch_takes_the_twins_only_when_no_lane_is_greedy() -> None:
    sampled, greedy = _policy(), GREEDY_POLICY
    assert lanes_module.batch_draws_sampled([sampled, sampled])
    assert not lanes_module.batch_draws_sampled([sampled, None])  # a fused-form (greedy) lane or argmax drafts
    assert not lanes_module.batch_draws_sampled([sampled, greedy])
    assert not lanes_module.batch_draws_sampled([None, None])
    assert not lanes_module.batch_draws_sampled([])


class _Loop:
    def __init__(self, split: bool, policy, planner: bool):
        self.traces = SimpleNamespace(split=split, device_sampled=False)
        self.records, self.finished = [object()], False
        self.next_tokens = (500, 1, 1, 1, 1)
        self.policy = policy
        self.draft_proposal, self.q_source = None, msa.MODE_SPEC_A
        self.spec_planner = SimpleNamespace(plan=self._plan) if planner else None
        self.completed: list = []

    def _plan(self, tokens, proposal, source):
        return mtp_v2.Qwen38TTNNSpecPlan(msa.MODE_POINT_MASS, draft_policy=self.policy)

    def _require_room(self):
        return None

    def decide_pass(self, tokens, head):
        return mtp_v2.Qwen38TTNNVerifyDecision(1, 501, tuple(tokens), {}, draft_policy=self.policy)

    def complete_pass(self, tokens, segments, readback, next_tokens, decision, **kwargs):
        self.completed.append(decision)
        return "record"


def _batch_lanes(monkeypatch, loops, *, device: bool):
    events: list[str] = []
    names = {1: "commit", 4: "head", 5: "tail", 6: "draft", 7: "tail_s", 8: "draft_s", 9: "accept"}
    traces = mtp_batch.Qwen38TTNNMTPBatchTraces(
        commit=1,
        verify=2,
        draft=3,
        verify_output=SimpleNamespace(),
        verify_head=4,
        verify_tail=5,
        split_draft=6,
        head_output=SimpleNamespace(logits=None),
        verify_accept=9 if device else None,
        verify_tail_sampled_head=7,
        split_draft_sampled_head=8,
    )
    lanes = lanes_module.Qwen38ChainMTPLanes.__new__(lanes_module.Qwen38ChainMTPLanes)
    lanes.batch = SimpleNamespace(rows=K + 1, draft_samplers=None)
    lanes.batch_traces = traces
    lanes.pending_batch = None
    lanes.batch_passes = lanes.batch_sampled_head_passes = 0
    lanes.clock_ns = lambda: 0
    lanes.items = [
        SimpleNamespace(
            mtp=SimpleNamespace(chain=loop, verify=SimpleNamespace(), record=lambda record: record),
            chain=SimpleNamespace(half=None, full_logits_rows=None),
            owned=True,
        )
        for loop in loops
    ]
    lanes.model = SimpleNamespace()
    lanes.prelaunched_batch = None  # D42: no prelaunched batch pass
    lanes.chain = SimpleNamespace(
        loop_guard=lambda: __import__("contextlib").nullcontext(),
        _enqueue=lambda trace: events.append(names[trace]),
        sampling=None,
        _cache_pass_tail=lambda: None,  # M5 C6: no expert cache here
    )
    head = mtp_v2.Qwen38TTNNVerifyHeadReadback(1, 501, (11, 501, 0, 0, 0), torch.zeros(K + 1, 128))
    monkeypatch.setattr(lanes, "batch_ready", lambda live: True)
    monkeypatch.setattr(lanes, "_park_riders", lambda live: None)
    monkeypatch.setattr(mtp_v2, "write_verify_ple_rows", lambda *args: None)
    monkeypatch.setattr(mtp_v2, "write_verify_decision", lambda *args: None)
    monkeypatch.setattr(mtp_v2, "write_spec_control", lambda *args: None)
    monkeypatch.setattr(mtp_batch, "read_batch_head", lambda head_output, batch: [head] * len(loops))
    readback = mtp_v2._verify_readback(_readback_values(1, 501, 601, [11, 501]), rows=K + 1)
    monkeypatch.setattr(
        mtp_batch, "read_batch_pass_rows", lambda batch: [(readback, (501, 601, 21, 22, 23))] * len(loops)
    )
    return lanes, events


@pytest.mark.parametrize("device", [False, True])
@pytest.mark.parametrize(
    "kinds, twins",
    [
        (("sampled", "sampled"), True),
        (("sampled", "greedy-split"), False),  # a split lane with argmax drafts (logprobs, temperature 0)
        (("sampled", "fused"), False),  # a greedy request's fused-form lane in a split batch
    ],
)
def test_no_device_batch_pass_picks_the_twins_by_every_lanes_policy(monkeypatch, device, kinds, twins) -> None:
    def loop(kind):
        if kind == "sampled":
            return _Loop(True, _policy(), planner=device)
        if kind == "greedy-split":
            return _Loop(True, None, planner=device)
        return _Loop(False, None, planner=False)

    loops = [loop(kind) for kind in kinds]
    lanes, events = _batch_lanes(monkeypatch, loops, device=device)
    records = lanes.run_batch([0, 1])
    assert set(records) == {0, 1}
    expected = ["tail_s", "draft_s"] if twins else ["tail", "draft"]
    assert events[-2:] == expected and "head" in events
    assert lanes.batch_sampled_head_passes == int(twins)


# --------------------------------------------------------------------------- the trace reserve


def test_no_device_trace_reserve_adds_the_twins_with_the_split_form(monkeypatch) -> None:
    for name in (hybrid.DECODE_ENV, hybrid.TRACE_RESERVE_ENV, hybrid.CHUNK_TRACES_ENV):
        monkeypatch.delenv(name, raising=False)
    for tp in (1, 2, 4):
        table = hybrid.MTP_TRACE_RESERVE_BYTES_PER_DEVICE[tp]
        split = ("fused", "split")
        base = hybrid.mtp_trace_reserve_bytes_per_device(tp, forms=split)
        assert hybrid.mtp_trace_reserve_bytes_per_device(tp, forms=split, sampled_head=True) == base + table["sampled_head"]
        # no split form, no twins
        assert hybrid.mtp_trace_reserve_bytes_per_device(tp, forms=("fused",), sampled_head=True) == (
            hybrid.mtp_trace_reserve_bytes_per_device(tp, forms=("fused",))
        )
        assert hybrid.trace_reserve_bytes_per_device(tp, mtp_forms=split, mtp_sampled_head=True) == (
            hybrid.trace_reserve_bytes_per_device(tp, mtp_forms=split) + table["sampled_head"]
        )
    assert hybrid.MTP_TRACE_RESERVE_BYTES_PER_DEVICE[2]["sampled_head"] > 0
    assert hybrid.MTP_TRACE_RESERVE_BYTES_PER_DEVICE[4]["sampled_head"] == 0


def test_no_device_lanes_reserve_adds_the_twins_per_lane(monkeypatch) -> None:
    monkeypatch.delenv(lanes_module.LANES_TRACE_RESERVE_ENV, raising=False)
    for batch in (False, True):
        lanes = lanes_module.Qwen38ChainMTPLanes(2, batch=batch)
        lanes.forms = ("fused", "split")
        plain = lanes.trace_reserve_bytes_per_device()
        lanes.sampled_head = True
        twins = lanes_module.lane_trace_reserve_bytes_per_device(("sampled_head",))
        if twins:  # TP1 / TP2 (TP4 reserves no MTP traces)
            assert lanes.trace_reserve_bytes_per_device() > plain
        else:
            assert lanes.trace_reserve_bytes_per_device() == plain


# --------------------------------------------------------------------------- the launchers' default


def _gate(*args: str, value: str | None = None) -> tuple[str | None, str]:
    env = {k: v for k, v in os.environ.items() if k != "QWEN38_MTP_DRAFT_LM_HEAD_DTYPE"}
    if value is not None:
        env["QWEN38_MTP_DRAFT_LM_HEAD_DTYPE"] = value
    script = (
        f'source "{TOOLS / "qwen38_pinned_cache.sh"}"; qwen38_draft_lm_head_gate {" ".join(args)}; '
        'echo "dtype=${QWEN38_MTP_DRAFT_LM_HEAD_DTYPE-unset}"'
    )
    done = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, check=True)
    dtype = done.stdout.strip().rsplit("dtype=", 1)[1]
    return (None if dtype == "unset" else dtype), done.stderr


@pytest.mark.parametrize("seqs", ["1", "2"])
def test_no_device_launch_gate_defaults_on_at_tp2_32k(seqs: str) -> None:
    dtype, info = _gate("2", "32704", seqs, "1")
    assert dtype == "bf4" and info.count("INFO") == 1 and "bf8 turns it off" in info


@pytest.mark.parametrize(
    "args, why",
    [
        (("1", "32768", "1", "1"), "TP1"),
        (("4", "32768", "1", "1"), "TP4"),
        (("2", "262080", "1", "1"), "--max-model-len 262080"),
        (("2", "32704", "3", "1"), "--max-num-seqs 3"),
    ],
)
def test_no_device_launch_gate_is_off_elsewhere_with_one_info_line(args, why: str) -> None:
    dtype, info = _gate(*args)
    assert dtype is None and info.count("INFO") == 1 and why in info


def test_no_device_launch_gate_keeps_an_explicit_value_and_skips_without_mtp() -> None:
    assert _gate("2", "32704", "1", "1", value="bf8") == ("bf8", "")  # the kill switch
    assert _gate("1", "32768", "1", "1", value="bf4") == ("bf4", "")  # an explicit experiment elsewhere
    assert _gate("2", "32704", "1", "0") == (None, "")  # no MTP, no drafter


def test_no_device_both_launchers_call_the_gate() -> None:
    for name in ("qwen38_vllm_serve.sh", "run_qwen38_chat_server.sh"):
        assert "qwen38_draft_lm_head_gate " in (TOOLS / name).read_text(), name
