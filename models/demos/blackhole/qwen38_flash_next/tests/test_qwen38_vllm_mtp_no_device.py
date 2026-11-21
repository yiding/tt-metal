# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""V7: MTP speculative decoding under vLLM on a scripted MTP chain (no device; vLLM and the plugin optional).

The fake chain models the pass loop's contract: a pass feeds ``[t, d_1 .. d_k]``, decides the greedy acceptance,
defers its commit to the next pass or the leave (which may commit fewer rows), and assembles the next pass's tokens
with a drafter that is right for a position-dependent number of drafts. ``PluginLoop`` drives the adapter the way
vllm-tt-plugin's runner does on one sequence (ordinary decode after a prefill, verify when drafts are published or an
accepted count is unresolved, the greedy accept walk, a proposal after every decode step, the request's stop decided
after the step). With the plugin importable (the vLLM venv) its own value types, accept walk and admission are used.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.chat import EOS_TOKEN_IDS, IM_END_ID, VOCAB_SIZE
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_no_device import (
    CONTEXT,
    FakeChain,
    decode,
    greedy_params,
    next_token,
    prefill,
    prompt,
)
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm as vllm_adapter
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_mtp as mtp_adapter
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatChainError, Qwen38ChatSession

K = mtp_adapter.MTP_DEPTH

try:  # the plugin's own contract types (the vLLM venv)
    from vllm_tt_plugin import spec_decode as plugin_spec

    PLUGIN = True
except ImportError:  # python_env: stand-ins with the contract's fields
    PLUGIN = False

    @dataclass(frozen=True)
    class _SpecPlan:
        effective_k: int
        lanes_per_request: int
        extra_bytes_per_seq: int
        extra_bytes_per_token: int
        accept_modes: tuple
        drafter_state: str
        drafter_target_cache_requires: tuple = ()
        supports_narrow_decode: bool = False
        k_by_rows: tuple = ()

    @dataclass(frozen=True)
    class _SpecReject:
        reason: str
        supported_k: tuple = ()

    @dataclass(frozen=True)
    class _DraftOutput:
        draft_token_ids: torch.Tensor
        num_valid: torch.Tensor | None = None
        draft_scores: torch.Tensor | None = None

    @dataclass(frozen=True)
    class _VerifyOutput:
        spec_mode: str
        argmax_ids: torch.Tensor | None = None
        logits: torch.Tensor | None = None
        hidden: object = None

    def _accept_greedy_drafts(argmax_ids, draft_token_ids, num_valid_drafts):
        ids = argmax_ids.to(torch.int32)
        counts = []
        for row in range(ids.shape[0]):
            count = 1
            for column in range(int(num_valid_drafts[row])):
                if int(draft_token_ids[row, column]) != int(ids[row, column]):
                    break
                count += 1
            counts.append(count)
        committed = ids.clone()
        for row, count in enumerate(counts):
            committed[row, count:] = -1
        return committed, torch.tensor(counts, dtype=torch.int32)

    plugin_spec = SimpleNamespace(
        SpecPlan=_SpecPlan,
        SpecReject=_SpecReject,
        DraftOutput=_DraftOutput,
        VerifyOutput=_VerifyOutput,
        accept_greedy_drafts=_accept_greedy_drafts,
        PLACEHOLDER_TOKEN_ID=-1,
    )


@pytest.fixture(autouse=True)
def _spec_types(monkeypatch):
    monkeypatch.setattr(mtp_adapter, "spec_types", lambda: plugin_spec)


# -- the scripted MTP chain ----------------------------------------------------------------------------------------


def draft_hits(position: int) -> int:
    """How many of a pass's drafts the fake drafter gets right (0..K), by the pass's position."""

    return (position * 7 + 3) % (K + 1)


class FakeMTP:
    def __init__(self) -> None:
        self.drafts = K
        self.chain = None


class FakeMTPChain(FakeChain):
    """``inputs`` are the committed rows; a pass's rows wait in ``pending`` for the next pass or the leave."""

    def __init__(self, *, room: int = CONTEXT) -> None:
        super().__init__(device_sampler=False)
        self.mtp = FakeMTP()
        self.room = room
        self.pending: list[int] | None = None  # the uncommitted rows of the last pass
        self.passes: list[tuple[int, tuple[int, ...], int]] = []  # (position, fed, accepted)
        self.bootstrap_drafts: list[int] | None = None  # None: the chain's placeholder 0s
        self.leaves: list[int] = []

    def write_mtp_next_token(self, next_token_id) -> None:
        self.log.append(f"mtp_next:{next_token_id}")

    def mtp_pass_fits(self, position: int) -> bool:
        return (position & ~31) + 64 <= self.room

    def _pass(self, fed: list[int]):
        history = list(self.inputs)
        argmaxes = [next_token(history + fed[: index + 1]) for index in range(K + 1)]
        accepted = 0
        while accepted < K and fed[accepted + 1] == argmaxes[accepted]:
            accepted += 1
        self.passes.append((len(history), tuple(fed), accepted))
        self.pending = fed[: accepted + 1]
        # the drafter: right for draft_hits(next position) drafts after t', then off by one
        after = history + self.pending
        t_next = argmaxes[accepted]
        hits = draft_hits(len(after))
        drafts, context = [], after + [t_next]
        for index in range(K):
            true = next_token(context)
            drafts.append(true if index < hits else true + 1)
            context.append(drafts[-1])
        self.mtp.chain = SimpleNamespace(next_tokens=(t_next, *drafts))
        self.log.append(f"pass:{len(history)}:{accepted}")
        return SimpleNamespace(accepted=accepted, argmaxes=tuple(argmaxes) + (0,) * 27, tokens=tuple(fed))

    def mtp_enter(self, first_token, ple_context):
        assert self.mtp.chain is None, "the pass loop is already active"
        assert self.guard_depth == 0, "the mode switch synchronizes: not under the loop guard"
        drafts = self.bootstrap_drafts or [0] * K
        return self._pass([first_token, *drafts])

    def mtp_step(self):
        assert self.mtp.chain is not None and self.guard_depth == 1
        self.inputs.extend(self.pending)
        return self._pass(list(self.mtp.chain.next_tokens))

    def mtp_leave(self, *, position, committed_rows):
        assert self.mtp.chain is not None and 1 <= committed_rows <= len(self.pending)
        self.inputs.extend(self.pending[:committed_rows])
        assert position == len(self.inputs)
        self.leaves.append(committed_rows)
        self.pending, self.mtp.chain = None, None
        self.row = next_token(self.inputs)
        return (self.inputs[-1], self.inputs[-2] if len(self.inputs) > 1 else 0)

    def execute_head(self, residue: int) -> None:
        assert self.mtp.chain is None, "a 1-row step in verify mode"
        super().execute_head(residue)


def make_mtp_adapter(*, room: int = CONTEXT):
    chain = FakeMTPChain(room=room)
    session = Qwen38ChatSession(chain, None, prefill_mode="chunked")
    sequence = vllm_adapter.Qwen38VLLMSequence(session)
    return mtp_adapter.Qwen38MTPForCausalLM(sequence), chain


def reference(history: list[int], steps: int) -> list[int]:
    history, out = list(history), []
    for _ in range(steps):
        out.append(next_token(history))
        history.append(out[-1])
    return out


class PluginLoop:
    """The plugin runner's per-request sequence on one row (synchronous scheduling, greedy, narrow decode)."""

    def __init__(self, adapter, *, short_drafts: dict[int, int] | None = None) -> None:
        self.adapter = adapter
        self.short_drafts = dict(short_drafts or {})  # step index -> num_valid_drafts cap (the runner's length cap)
        self.steps: list[str] = []

    def request(self, ids, max_tokens, *, stop_ids=(), abort_after=None, greedy=True):
        """``greedy=False``: a sampled request, which the plugin host-samples (no device sampling parameters)."""

        adapter = self.adapter
        params = greedy_params() if greedy else None
        out = prefill(adapter, ids, sampling_params=params)[0]
        output = [int(out.reshape(-1)[0]) if greedy else int(out[0, -1].argmax())]
        drafts: list[int] = []
        counts = 1
        step = 0
        while len(output) < max_tokens and not set(output) & set(stop_ids):
            if abort_after is not None and step >= abort_after:
                break
            position = len(ids) + len(output) - 1
            if drafts or counts > 1:
                cap = self.short_drafts.get(step)
                if cap is not None:
                    drafts = drafts[:cap]
                block = [output[-1], *drafts] + [-1] * (K - len(drafts))
                positions = [position + index for index in range(len(drafts) + 1)] + [-1] * (K - len(drafts))
                verify = adapter.decode_forward(
                    tokens=torch.tensor([block], dtype=torch.int32),
                    start_pos=torch.tensor([positions], dtype=torch.int32),
                    num_valid_drafts=torch.tensor([len(drafts)], dtype=torch.int32),
                    accepted_counts=torch.tensor([counts], dtype=torch.int32),
                    spec_mode="argmax_ids",
                    sampling_params=params,
                    reload_inputs=True,
                )
                assert isinstance(verify, plugin_spec.VerifyOutput) and verify.spec_mode == "argmax_ids"
                assert tuple(verify.argmax_ids.shape) == (1, K + 1) and verify.argmax_ids.dtype == torch.int32
                padded = torch.tensor([drafts + [-1] * (K - len(drafts))], dtype=torch.int32)
                committed, count = plugin_spec.accept_greedy_drafts(
                    verify.argmax_ids, padded, torch.tensor([len(drafts)], dtype=torch.int32)
                )
                counts = int(count[0])
                new = [int(value) for value in committed[0, :counts]]
                self.steps.append(f"verify:{len(drafts)}:{counts}")
            else:
                result = decode(adapter, output[-1], position, sampling_params=params)
                new = [int(result.reshape(-1)[0]) if greedy else int(result[0, -1].argmax())]
                counts = 1
                self.steps.append("decode")
            output.extend(new)
            block = torch.full((1, K + 1), -1, dtype=torch.int32)
            block[0, : len(new)] = torch.tensor(new, dtype=torch.int32)
            proposal = adapter.propose_draft_tokens(
                K,
                block,
                torch.tensor([[position + 1 + index for index in range(K + 1)]], dtype=torch.int32),
                torch.tensor([counts], dtype=torch.int32),
                hidden=None,
            )
            assert proposal.draft_token_ids.dtype == torch.int32 and tuple(proposal.draft_token_ids.shape) == (1, K)
            offered = int(proposal.num_valid[0])
            drafts = [int(value) for value in proposal.draft_token_ids[0, :offered]] if greedy else []
            step += 1
        # vLLM's stop check after the step: cut at a stop token, then at max_tokens
        for index, token in enumerate(output):
            if token in stop_ids:
                output = output[: index + 1]
                break
        output = output[:max_tokens]
        adapter.release_request(0)
        return output


# -- greedy parity --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("length,max_tokens", [(5, 1), (5, 2), (40, 37), (300, 96), (1000, 64)])
def test_no_device_mtp_greedy_stream_is_the_models(length, max_tokens) -> None:
    adapter, chain = make_mtp_adapter()
    ids = prompt(length, seed=length)
    loop = PluginLoop(adapter)
    assert loop.request(ids, max_tokens) == reference(ids, max_tokens)
    if max_tokens > 2:
        assert loop.steps[0] == "decode"  # the first step after the prefill is the drafter-answered ordinary decode
        assert any(step.startswith("verify:4") for step in loop.steps)
        passes = len(chain.passes)
        assert passes < max_tokens - 1  # more than one token per pass on average
        assert adapter.mtp.stats.rollbacks == 0


def test_no_device_mtp_passes_feed_exactly_the_verified_blocks() -> None:
    adapter, chain = make_mtp_adapter()
    ids = prompt(64, seed=3)
    out = PluginLoop(adapter).request(ids, 80)
    history = ids + out
    # every pass was fed the true history's next token at row 0 and its rows are the committed history (the last
    # pass may accept drafts past the request's max_tokens)
    for position, fed, accepted in chain.passes[:-1]:
        assert fed[0] == history[position]
        assert list(fed[1 : accepted + 1]) == history[position + 1 : position + 1 + accepted]
    # the device consumed the history up to the last pass's rows (its commit is pending)
    assert chain.inputs == history[: len(chain.inputs)] and chain.pending is not None


# -- the request lifecycle ------------------------------------------------------------------------------------------


def test_no_device_mtp_continuation_after_length_reuses_the_device_state() -> None:
    adapter, chain = make_mtp_adapter()
    loop = PluginLoop(adapter)
    first = prompt(300, seed=1)
    out = loop.request(first, 64)
    assert out == reference(first, 64)
    second = first + out + prompt(18, seed=9)
    out2 = loop.request(second, 48)
    assert out2 == reference(second, 48)
    record = adapter.sequence.last_prefill
    # the server's length settle: the last delivered token stays unconsumed, the rest of the pass is committed
    assert record.reuse == "extends" and record.prefix_reused == len(first) + 63
    assert chain.resets == 0  # a fresh chain extends the empty sequence; the continuation extends the first


@pytest.mark.parametrize("stop_index", range(20, 32))
def test_no_device_mtp_stop_token_settles_through_it(stop_index) -> None:
    """A stop token anywhere in a pass (a row, or t'): vLLM cuts the step there; the next request finds the stop
    token consumed and the rest of the pass rolled back, as the server's settle leaves it."""

    adapter, chain = make_mtp_adapter()
    loop = PluginLoop(adapter)
    first = prompt(200, seed=2)
    full = reference(first, 60)
    stop = full[stop_index]
    out = loop.request(first, 60, stop_ids=(stop,))
    assert out == full[: full.index(stop) + 1]
    adapter.mtp.stop_ids = (stop,)  # the session's stop ids (EOS) in production; the fake's stop here
    second = first + out + prompt(12, seed=5)
    assert loop.request(second, 30) == reference(second, 30)
    record = adapter.sequence.last_prefill
    assert record.reuse == "extends" and record.prefix_reused == len(first) + len(out)  # the stop token consumed


def test_no_device_mtp_eos_as_t_prime_is_consumed_by_a_forced_step() -> None:
    adapter, chain = make_mtp_adapter()
    driver = adapter.mtp
    ids = prompt(100, seed=4)
    prefill(adapter, ids, sampling_params=greedy_params())
    first = int(chain.row)
    decode(adapter, first, len(ids), sampling_params=greedy_params())
    run = driver.run
    # the history the next request sends: the pass's rows, t' replaced... as if t' were EOS: patch the run
    driver.run = mtp_adapter.Qwen38MTPRun(
        run.position, run.rows, run.emitted[:-1] + (IM_END_ID,), run.argmaxes, run.next_tokens
    )
    history = ids + list(driver.run.rows) + [IM_END_ID, 198]
    rows = driver.settle_for_prompt(history)
    assert rows == len(run.rows) and chain.leaves[-1] == len(run.rows)
    assert adapter.sequence.session.committed == ids + list(run.rows) + [IM_END_ID]  # EOS consumed (forced step)


def test_no_device_mtp_abort_mid_request_then_an_unrelated_prompt() -> None:
    adapter, chain = make_mtp_adapter()
    loop = PluginLoop(adapter)
    first = prompt(150, seed=6)
    out = loop.request(first, 90, abort_after=4)  # the client went away after 4 decode steps
    assert out == reference(first, len(out))
    assert adapter.mtp.run is not None  # the last pass is still pending
    other = prompt(80, seed=11)
    assert loop.request(other, 40) == reference(other, 40)
    assert adapter.sequence.last_prefill.reuse == "reset"
    assert chain.mtp.chain is not None or adapter.mtp.run is None


def test_no_device_mtp_regenerate_restores_the_snapshot() -> None:
    adapter, chain = make_mtp_adapter()
    loop = PluginLoop(adapter)
    first = prompt(260, seed=7)
    out = loop.request(first, 40)
    again = loop.request(first[:-1] + [first[-1] + 1], 40)  # a different last prompt token: the snapshot path
    assert again == reference(first[:-1] + [first[-1] + 1], 40)
    assert adapter.sequence.last_prefill.reuse == "snapshot"
    assert out == reference(first, 40)


def test_no_device_mtp_settle_rules() -> None:
    adapter, chain = make_mtp_adapter()
    driver = adapter.mtp
    ids = prompt(100, seed=8)

    def pending_run():
        adapter.sequence.reset()
        prefill(adapter, ids, sampling_params=greedy_params())
        decode(adapter, int(chain.row), len(ids), sampling_params=greedy_params())
        return driver.run

    run = pending_run()
    committed = list(adapter.sequence.session.committed)
    delivered = [*run.rows, run.emitted[-1]]
    # all delivered and more: t' stays unconsumed
    assert driver.settle_for_prompt(committed + delivered + [7, 8]) == len(run.rows)
    run = pending_run()
    delivered = [*run.rows, run.emitted[-1]]
    # only row 0 then something else: one row
    assert driver.settle_for_prompt(committed + [run.rows[0], 12345]) == 1
    run = pending_run()
    # an unrelated history: one row, then the prefix rule decides
    assert driver.settle_for_prompt([1, 2, 3]) == 1
    assert driver.run is None


# -- the contract's edges --------------------------------------------------------------------------------------------


def test_no_device_mtp_short_draft_block_rolls_back_and_stays_exact() -> None:
    adapter, chain = make_mtp_adapter()
    loop = PluginLoop(adapter, short_drafts={2: 1, 5: 0, 6: 2})
    ids = prompt(120, seed=12)
    assert loop.request(ids, 70) == reference(ids, 70)
    assert adapter.mtp.stats.rollbacks >= 1 and chain.leaves


def test_no_device_mtp_bootstrap_placeholder_match_rolls_back() -> None:
    adapter, chain = make_mtp_adapter()
    ids = prompt(90, seed=13)
    chain.bootstrap_drafts = reference(ids, K + 1)[1:]  # the bootstrap's drafts happen to be right
    loop = PluginLoop(adapter)
    assert loop.request(ids, 40) == reference(ids, 40)
    assert chain.leaves[0] == 1 and adapter.mtp.stats.rollbacks >= 1  # the ordinary decode committed one token


def test_no_device_mtp_no_room_for_a_pass_falls_back_to_one_row_steps() -> None:
    adapter, chain = make_mtp_adapter(room=192)
    ids = prompt(150, seed=14)
    loop = PluginLoop(adapter)
    assert loop.request(ids, 60) == reference(ids, 60)
    assert adapter.mtp.stats.one_row_steps > 0 and adapter.mtp.run is None
    assert all((position & ~31) + 64 <= 192 for position, _, _ in chain.passes)


def test_no_device_mtp_sampled_request_decodes_plainly_then_greedy_drafts_again() -> None:
    adapter, chain = make_mtp_adapter()
    loop = PluginLoop(adapter)
    ids = prompt(70, seed=15)
    out = loop.request(ids, 20, greedy=False)
    assert chain.passes == [] and set(loop.steps) == {"decode"}  # MTP off for the request: host-sampled 1-row
    assert out == reference(ids, 20)  # the fake's logits put all mass on the model's token
    second = ids + out + prompt(10, seed=16)
    assert loop.request(second, 30) == reference(second, 30)
    assert chain.passes


def test_no_device_mtp_without_a_speculative_config_is_refused_at_the_second_decode() -> None:
    adapter, chain = make_mtp_adapter()
    ids = prompt(50, seed=17)
    first = int(prefill(adapter, ids, sampling_params=greedy_params())[0].reshape(-1)[0])
    second = int(decode(adapter, first, len(ids), sampling_params=greedy_params()).reshape(-1)[0])
    with pytest.raises(Qwen38ChatChainError, match="speculative config"):
        decode(adapter, second, len(ids) + 1, sampling_params=greedy_params())


def test_no_device_mtp_verify_refuses_a_block_it_did_not_offer() -> None:
    adapter, chain = make_mtp_adapter()
    ids = prompt(50, seed=18)
    first = int(prefill(adapter, ids, sampling_params=greedy_params())[0].reshape(-1)[0])
    token = int(decode(adapter, first, len(ids), sampling_params=greedy_params()).reshape(-1)[0])
    block = torch.full((1, K + 1), -1, dtype=torch.int32)
    block[0, 0] = token
    proposal = adapter.propose_draft_tokens(
        K, block, torch.arange(K + 1).reshape(1, -1) + len(ids) + 1, torch.tensor([1], dtype=torch.int32)
    )
    drafts = proposal.draft_token_ids[0].tolist()
    wrong = [token, drafts[0] + 1, *drafts[1:]]
    with pytest.raises(Qwen38ChatChainError, match="not the device's next pass"):
        adapter.decode_forward(
            tokens=torch.tensor([wrong], dtype=torch.int32),
            start_pos=torch.tensor([[len(ids) + 1 + index for index in range(K + 1)]]),
            num_valid_drafts=torch.tensor([K], dtype=torch.int32),
            accepted_counts=torch.tensor([1], dtype=torch.int32),
            spec_mode="argmax_ids",
            sampling_params=greedy_params(),
        )
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="spec_mode"):
        adapter.decode_forward(
            tokens=torch.tensor([wrong], dtype=torch.int32),
            start_pos=torch.tensor([[0] * (K + 1)]),
            num_valid_drafts=torch.tensor([K], dtype=torch.int32),
            spec_mode="logits",
            sampling_params=greedy_params(),
        )


def test_no_device_mtp_propose_refuses_a_commit_the_device_did_not_make() -> None:
    adapter, chain = make_mtp_adapter()
    ids = prompt(50, seed=19)
    first = int(prefill(adapter, ids, sampling_params=greedy_params())[0].reshape(-1)[0])
    decode(adapter, first, len(ids), sampling_params=greedy_params())
    block = torch.full((1, K + 1), -1, dtype=torch.int32)
    block[0, 0] = 5  # not the pass's token
    with pytest.raises(Qwen38ChatChainError, match="emitted"):
        adapter.propose_draft_tokens(K, block, torch.zeros(1, K + 1), torch.tensor([1], dtype=torch.int32))


def test_no_device_mtp_padding_row_and_one_row_mode_decline() -> None:
    adapter, chain = make_mtp_adapter()
    block = torch.full((1, K + 1), -1, dtype=torch.int32)
    padding = adapter.propose_draft_tokens(K, block, torch.full((1, K + 1), -1), torch.tensor([1], dtype=torch.int32))
    assert int(padding.num_valid[0]) == 0
    ids = prompt(40, seed=20)
    prefill(adapter, ids, sampling_params=greedy_params())
    idle = adapter.propose_draft_tokens(K, block, torch.zeros(1, K + 1), torch.tensor([1], dtype=torch.int32))
    assert int(idle.num_valid[0]) == 0 and chain.passes == []


# -- declarations, admission, lifecycle ------------------------------------------------------------------------------


@pytest.mark.parametrize("cls", [vllm_adapter.Qwen38ForCausalLM, mtp_adapter.Qwen38MTPForCausalLM])
def test_no_device_mtp_capabilities_and_spec_plan(cls, monkeypatch) -> None:
    """The registered class (the plugin reads its declarations at config time) and the MTP class it builds declare
    the same: vLLM's ``mtp`` method served by the chain's MTP layer, depth 4 exactly, one sequence."""

    capabilities = cls.model_capabilities
    assert capabilities == vllm_adapter.Qwen38ForCausalLM.model_capabilities
    assert capabilities["supports_spec_decode"] is True
    assert capabilities["spec_requirements"] == ["device_propose", "hidden_feed", "checkpoint_mtp"]
    assert capabilities["spec_hidden_handoff"] == ["on_device"]
    assert capabilities["supports_async_decode"] is False
    assert "spec_ids_are_sampled" not in capabilities and "output_tokens_per_step" not in capabilities
    config = SimpleNamespace(speculative_config=SimpleNamespace(method="mtp"))
    plan = cls.spec_plan(config, 1, 4)
    assert isinstance(plan, plugin_spec.SpecPlan)
    assert plan.effective_k == 4 and plan.accept_modes == ("argmax_ids",) and plan.supports_narrow_decode
    assert plan.drafter_state == "internal"
    for depth in (3, 5, 6):  # the traces are captured for depth 4: any other is refused, naming 4
        reject = cls.spec_plan(config, 1, depth)
        assert isinstance(reject, plugin_spec.SpecReject) and tuple(reject.supported_k) == (4,)
    assert isinstance(cls.spec_plan(config, 2, 4), plugin_spec.SpecReject)
    for method in ("ngram", "custom_class"):
        other = SimpleNamespace(speculative_config=SimpleNamespace(method=method))
        reject = cls.spec_plan(other, 1, 4)
        assert isinstance(reject, plugin_spec.SpecReject) and '"method": "mtp"' in reject.reason
    assert mtp_adapter.Qwen38MTPForCausalLM.mtp_depth() == 4 and vllm_adapter.Qwen38ForCausalLM.mtp_depth() is None
    # the KV pool budget: one context, plus the scheduler's lookahead (k + 1) when the launch speculates
    monkeypatch.setattr(vllm_adapter, "launch_speculative_config", lambda: None)
    base = cls.get_max_tokens_all_users(max_model_len=32704, max_num_seqs=1)
    assert base == 32704
    monkeypatch.setattr(
        vllm_adapter, "launch_speculative_config", lambda: SimpleNamespace(method="mtp", num_speculative_tokens=K)
    )
    assert cls.get_max_tokens_all_users(max_model_len=32704, max_num_seqs=1) == base + K + 1


def test_no_device_the_serving_class_follows_the_speculative_config() -> None:
    assert vllm_adapter.serving_class(None) is vllm_adapter.Qwen38ForCausalLM
    mtp = SimpleNamespace(method="mtp", num_speculative_tokens=4)
    assert vllm_adapter.serving_class(mtp) is mtp_adapter.Qwen38MTPForCausalLM
    for bad in (
        SimpleNamespace(method="mtp", num_speculative_tokens=2),
        SimpleNamespace(method="custom_class", num_speculative_tokens=4),
        SimpleNamespace(method="ngram", num_speculative_tokens=4),
    ):
        with pytest.raises(vllm_adapter.Qwen38VLLMError, match=mtp_adapter.SPECULATIVE_CONFIG):
            vllm_adapter.serving_class(bad)
    assert mtp_adapter.SPECULATIVE_CONFIG == '{"method": "mtp", "num_speculative_tokens": 4}'


def test_no_device_mtp_chain_config_is_the_servers_mtp_chain(tmp_path) -> None:
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chain_build as chain_build

    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    settings = vllm_adapter.Qwen38VLLMSettings.from_env(
        SimpleNamespace(_name_or_path=str(checkpoint)), 32704, environ={}
    )
    config = settings.chain_config(command_queues=2, mtp=mtp_adapter.Qwen38MTPForCausalLM.mtp_depth())
    assert config.mtp == 4 and config.sampling and not config.device_sampler and not config.mtp_device_accept
    plan = chain_build.chain_plan(config, streamed_wanted=lambda: True, slab_rows_from_env=lambda: (2048, 512))
    assert plan.mtp_ple_early and plan.command_queues == 2 and plan.mtp_sampled


def test_no_device_mtp_class_meets_vllm_text_generation_checks() -> None:
    import inspect

    init = inspect.signature(mtp_adapter.Qwen38MTPForCausalLM.__init__)
    assert "vllm_config" in init.parameters and "prefix" in init.parameters
    for name in ("embed_input_ids", "forward", "compute_logits", "propose_draft_tokens", "spec_plan"):
        assert callable(getattr(mtp_adapter.Qwen38MTPForCausalLM, name))


def _plugin_serves_checkpoint_mtp() -> bool:
    try:
        from vllm_tt_plugin.spec_decode import SPEC_REQUIREMENTS
    except ImportError:
        return False
    return "checkpoint_mtp" in SPEC_REQUIREMENTS


@pytest.mark.skipif(
    not _plugin_serves_checkpoint_mtp(),
    reason="the plugin's mtp admission needs vllm_tt_plugin with checkpoint_mtp (the vLLM venv, plugin q38fn/vllm-mtp2)",
)
def test_no_device_mtp_plugin_admission_resolves_the_plan() -> None:
    """The plugin's own admission of vLLM's ``mtp`` method against the registered class (as vLLM builds it: the
    speculative ``model`` is the target checkpoint)."""

    from vllm_tt_plugin.spec_admission import resolve_speculative_plan

    cls = vllm_adapter.Qwen38ForCausalLM
    config = SimpleNamespace(
        model_config=SimpleNamespace(model="/ckpt", model_weights=""),
        speculative_config=SimpleNamespace(method="mtp", model="/ckpt", num_speculative_tokens=4),
    )
    plan = resolve_speculative_plan(config, cls, cls.model_capabilities, 1)
    assert plan.effective_k == 4 and plan.supports_narrow_decode
    for depth in (3, 5):
        config.speculative_config.num_speculative_tokens = depth
        with pytest.raises(ValueError, match="supported draft lengths"):
            resolve_speculative_plan(config, cls, cls.model_capabilities, 1)
    config.speculative_config.num_speculative_tokens = 4
    config.speculative_config.method = "custom_class"
    config.speculative_config.model = "vllm_tt_plugin.model_owned_drafter"
    with pytest.raises(ValueError, match="mtp"):
        resolve_speculative_plan(config, cls, cls.model_capabilities, 1)


def test_no_device_mtp_warmup_smoke_runs_a_pass_and_leaves_position_zero() -> None:
    adapter, chain = make_mtp_adapter()
    adapter.warmup_model_prefill(enable_trace=False, kv_cache=[], can_sample_on_device=True)
    adapter.warmup_model_decode(
        enable_trace=False, kv_cache=[], max_batch_size=1, num_blocks=1, can_sample_on_device=True
    )
    assert chain.inputs == [] and chain.resets == 2 and len(chain.passes) >= 1 and chain.leaves
    assert adapter.mtp.run is None and chain.mtp.chain is None and not adapter.sequence.active
    passes = len(chain.passes)
    adapter.warmup_model_decode(enable_trace=True, kv_cache=[], max_batch_size=1, num_blocks=1)
    assert len(chain.passes) == passes  # once


def test_no_device_mtp_shutdown_leaves_the_pass_loop_before_the_close(caplog) -> None:
    adapter, chain = make_mtp_adapter()
    loop = PluginLoop(adapter)
    ids = prompt(60, seed=21)
    with caplog.at_level("INFO", logger="vllm.qwen38_flash_next.mtp"):
        loop.request(ids, 30)
    assert any("tokens_per_pass" in record.getMessage() for record in caplog.records)
    assert adapter.mtp.run is not None
    adapter.release_persistent_capture()
    assert chain.leaves[-1] == 1 and chain.closed and chain.mtp.chain is None


def test_no_device_mtp_eos_ids_are_the_sessions() -> None:
    assert mtp_adapter.Qwen38MTPDriver.__dataclass_fields__["stop_ids"].default == EOS_TOKEN_IDS
    assert VOCAB_SIZE > max(EOS_TOKEN_IDS)


# -- the run wrapper passes vLLM's own arguments through ------------------------------------------------------------


@pytest.mark.skipif(
    not __import__("pathlib").Path("/data/venvs/vllm-q38fn/activate-q38fn.sh").is_file(), reason="needs the vLLM venv"
)
@pytest.mark.parametrize("tp", [1, 2])
def test_no_device_the_run_wrapper_has_no_mtp_flag_of_its_own(tp) -> None:
    """MTP is vLLM's --speculative-config, passed through: the wrapper sets no class override, no hf override and no
    speculative or scheduling argument, and refuses a --mtp flag as an unknown mode."""

    import json
    import os
    import subprocess
    from pathlib import Path

    wrapper = Path(mtp_adapter.__file__).with_name("qwen38_vllm_serve.sh")
    environ = {
        key: value for key, value in os.environ.items() if not key.startswith(("TT_", "QWEN38_TP", "VIRTUAL_ENV"))
    }
    out = subprocess.run(
        ["bash", str(wrapper), "--tp", str(tp), "env"], env=environ, capture_output=True, text=True, check=True
    ).stdout
    lines = dict(line.split("=", 1) for line in out.splitlines() if "=" in line and not line.startswith("serve:"))
    serve = next(line for line in out.splitlines() if line.startswith("serve:"))
    kwargs = json.loads(lines["QWEN38_VLLM_LLM_KWARGS"])
    assert "TT_MODEL_CLASS_OVERRIDES" not in lines
    assert not {"speculative_config", "hf_overrides", "async_scheduling"} & set(kwargs)
    for flag in ("--speculative-config", "--hf-overrides", "async-scheduling"):
        assert flag not in serve
    text = wrapper.read_text()
    assert "TT_MODEL_CLASS_OVERRIDES" not in text and "hf-overrides" not in text
    bad = subprocess.run(["bash", str(wrapper), "--tp", str(tp), "--mtp", "4", "env"], env=environ, capture_output=True)
    assert bad.returncode == 2
