# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D28: presence / frequency penalties on the device-routed paths under vLLM, without a device.

vLLM 0.31's arithmetic (``apply_penalties``: ``logits -= f * counts`` then ``logits -= p * (counts > 0)`` in fp32 over
the output tokens), the candidate rows' exact guard (an unread token's penalized value is bounded by
``unread_bound``; the guard tests the top-k minimum), the incremental output counts, the speculative rows' counts
(vLLM's ``_combine_outputs_with_spec_tokens``), the penalized argmax, the admission under ``QWEN38_DEVICE_PENALTIES``
and the adapters end to end on the fake devices.
"""

from __future__ import annotations

import random
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.tests.helpers.sampling import sampling_logits, sampling_verify_head
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_no_device import (
    greedy_params,
    make_adapter,
    prompt,
    sampled_params,
    vllm_sampled,
)
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_sampling as step
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm as vllm_adapter
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_batch as batch
from models.demos.blackhole.qwen38_flash_next.chat import TOKENIZER_SIZE, VOCAB_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.sampling import (
    Qwen38CandidateFallback,
    Qwen38CandidateRow,
    Qwen38CandidateRows,
    Qwen38OutputCounts,
    Qwen38SamplingParameters,
    _filter,
    _penalize,
    candidate_distribution,
    candidate_distributions,
    candidate_greedy,
    full_distribution,
    sample_candidates,
    sample_full_vocabulary,
    unread_bound,
    vllm_penalize,
)

PENALTIES = [(1.5, 0.0), (0.0, 0.5), (1.5, 0.5), (-1.0, 0.0), (0.0, -0.5), (-2.0, -2.0), (0.7, -0.3), (-0.4, 1.1)]
NEGATIVE = [(p, f) for p, f in PENALTIES if p < 0 or f < 0]


def vllm_parameters(presence: float, frequency: float, **fields) -> Qwen38SamplingParameters:
    base = dict(temperature=1.0, top_p=1.0, top_k=32, seed=7)
    base.update(fields)
    return Qwen38SamplingParameters(
        presence_penalty=presence, frequency_penalty=frequency, vllm_penalties=True, **base
    )


def reference_penalties(logits: torch.Tensor, output: list[int], presence: float, frequency: float) -> torch.Tensor:
    """vLLM 0.31's ``apply_penalties`` written out (fp32 [1] penalty tensors, int64 counts)."""

    counts = torch.bincount(torch.tensor(output, dtype=torch.int64), minlength=VOCAB_SIZE) if output else None
    if counts is None:
        return logits.clone()
    logits = logits.reshape(1, -1).clone()
    logits -= torch.tensor([frequency], dtype=torch.float32).unsqueeze(1) * counts.reshape(1, -1)
    logits -= torch.tensor([presence], dtype=torch.float32).unsqueeze(1) * (counts > 0).reshape(1, -1)
    return logits.reshape(-1)


def _history(seed: int, ids: torch.Tensor, prompt_len: int = 6, length: int = 40, unread: float = 0.4) -> list[int]:
    """A prompt then an output that repeats some candidate ids and (a fraction ``unread``) unread ids."""

    rng = random.Random(seed)
    pool = ids.reshape(-1).tolist()
    out = [rng.choice(pool) if rng.random() >= unread else rng.randrange(TOKENIZER_SIZE) for _ in range(length)]
    out += [out[0]] * rng.randrange(4)  # a token repeated several times
    return [rng.randrange(TOKENIZER_SIZE) for _ in range(prompt_len)] + out


# --- vLLM's formula -------------------------------------------------------------------------------------------------


def test_vllm_penalize_is_vllms_formula_bitwise() -> None:
    generator = torch.Generator().manual_seed(0)
    for trial in range(6):
        logits = (torch.randn(VOCAB_SIZE, generator=generator) * 3).to(torch.bfloat16).float()
        output = torch.randint(0, 3000, (200,), generator=generator).tolist()
        for presence, frequency in PENALTIES + [(0.1, 0.3), (1.9999, -2.0)]:
            p = vllm_parameters(presence, frequency)
            mine = _penalize(logits.clone(), None, tuple(range(5)) + tuple(output), p, prompt_tokens=5)
            assert torch.equal(mine, reference_penalties(logits, output, presence, frequency)), (presence, frequency)


def test_vllm_penalize_matches_vllms_own_op() -> None:
    utils = pytest.importorskip("vllm.model_executor.layers.utils")
    generator = torch.Generator().manual_seed(1)
    for trial in range(4):
        logits = (torch.randn(VOCAB_SIZE, generator=generator) * 3).to(torch.bfloat16).float()
        output = torch.randint(0, 2000, (300,), generator=generator).tolist()
        for presence, frequency in PENALTIES:
            p = vllm_parameters(presence, frequency)
            mine = _penalize(logits.clone(), None, tuple(output), p, prompt_tokens=0)
            theirs = utils.apply_penalties(
                logits.clone().reshape(1, -1),
                torch.full((1, 1), VOCAB_SIZE),  # prompt: padding only (repetition is out of scope)
                torch.tensor([output]),
                torch.tensor([presence], dtype=torch.float32),
                torch.tensor([frequency], dtype=torch.float32),
                torch.tensor([1.0]),
            )
            assert torch.equal(mine, theirs.reshape(-1)), (presence, frequency)


def test_vllm_penalize_on_gathered_counts_is_the_full_rows() -> None:
    # vllm_penalize on the candidates' counts (the candidate path) is the full-row formula at those positions
    generator = torch.Generator().manual_seed(2)
    logits = (torch.randn(VOCAB_SIZE, generator=generator) * 4).to(torch.bfloat16).float()
    output = torch.randint(0, 64, (500,), generator=generator).tolist()
    counts = torch.bincount(torch.tensor(output), minlength=VOCAB_SIZE)
    ids = torch.arange(0, 128)
    for presence, frequency in PENALTIES:
        got = vllm_penalize(logits[ids].clone(), counts[ids], vllm_parameters(presence, frequency))
        assert torch.equal(got, reference_penalties(logits, output, presence, frequency)[ids])


def test_the_flag_refuses_repetition_and_needs_a_bool() -> None:
    with pytest.raises(ValueError):
        Qwen38SamplingParameters(
            temperature=1.0, top_p=1.0, top_k=32, presence_penalty=0.0, repetition_penalty=1.1, vllm_penalties=True, seed=1
        )
    with pytest.raises((TypeError, ValueError)):
        Qwen38SamplingParameters(temperature=1.0, top_p=1.0, top_k=32, presence_penalty=0.0, vllm_penalties=1, seed=1)
    assert not vllm_parameters(-1.0, 0.0).candidate_refuses_lift
    plain = Qwen38SamplingParameters(temperature=1.0, top_p=1.0, top_k=32, presence_penalty=-1.0, seed=1)
    assert plain.candidate_refuses_lift  # the server's own penalties keep refusing a lift on the candidate rows


# --- the incremental counts -----------------------------------------------------------------------------------------


def test_output_counts_incremental_equal_a_rebuild() -> None:
    rng = random.Random(3)
    counts = Qwen38OutputCounts()
    history = [rng.randrange(500) for _ in range(10)]
    prompt_tokens = 10
    for move in range(300):
        kind = rng.random()
        if kind < 0.75:
            history += [rng.randrange(500) for _ in range(rng.randrange(1, 6))]
        elif kind < 0.85:
            history = history[: max(prompt_tokens, len(history) - rng.randrange(1, 4))]  # a rollback
        elif kind < 0.93 and len(history) > prompt_tokens:
            history[-1] = (history[-1] + 1) % 500  # the last token replaced (a rewritten tail)
        else:
            prompt_tokens = min(len(history), max(0, prompt_tokens + rng.choice((-2, 3))))  # a new output start
        counts.update(history, prompt_tokens)
        fresh = Qwen38OutputCounts().update(history, prompt_tokens)
        assert torch.equal(counts.counts, fresh.counts), move
        assert sorted(counts.seen) == sorted(fresh.seen) == sorted(set(history[prompt_tokens:]))
        assert counts.length == len(history)
    assert 0 < counts.rebuilds < 150  # mostly incremental


def test_output_counts_refuse_tokens_outside_the_vocabulary() -> None:
    with pytest.raises(ValueError):
        Qwen38OutputCounts().update([1, 2, VOCAB_SIZE], 1)


# --- the unread bound and the candidate guard -----------------------------------------------------------------------


@pytest.mark.parametrize("presence, frequency", NEGATIVE)
def test_unread_bound_is_attained_by_a_token_at_the_floor(presence, frequency) -> None:
    p = vllm_parameters(presence, frequency)
    floor = torch.tensor(3.25)
    for counts in ([1], [3, 1, 7], [12], [2, 2]):
        seen = torch.tensor(counts)
        bound = unread_bound(floor, seen, p)
        values = vllm_penalize(floor.repeat(len(counts)), seen, p)  # every unread token at the floor: the worst case
        assert torch.equal(bound, torch.maximum(floor, values.max())), counts
        below = vllm_penalize(torch.full((len(counts),), 3.0), seen, p)  # below the floor: never above the bound
        assert bool((below <= bound).all())
    assert torch.equal(unread_bound(floor, torch.tensor([4]), vllm_parameters(1.5, 0.5)), floor)


def test_unread_counts_give_the_brute_force_bound() -> None:
    rng = random.Random(5)
    for trial in range(200):
        history = [rng.randrange(60) for _ in range(rng.randrange(1, 120))]
        start = rng.randrange(len(history) + 1)
        counts = Qwen38OutputCounts().update(history, start)
        ids = torch.tensor(sorted(rng.sample(range(80), rng.randrange(1, 40))), dtype=torch.int64)
        extra = torch.tensor([rng.randrange(70) for _ in range(rng.randrange(0, 5))], dtype=torch.int64)
        floor = torch.tensor(rng.uniform(-2, 12))
        output = history[start:] + extra.tolist()
        unread = [t for t in set(output) if t not in ids.tolist()]
        brute = torch.tensor([output.count(t) for t in unread], dtype=torch.int64)
        for presence, frequency in PENALTIES:
            p = vllm_parameters(presence, frequency)
            got = unread_bound(floor, counts.unread_counts(ids, extra if extra.numel() else None), p)
            assert torch.equal(got, unread_bound(floor, brute, p)), (trial, presence, frequency)


@pytest.mark.parametrize("presence, frequency", PENALTIES)
def test_candidate_distribution_is_the_full_distribution_or_falls_back(presence, frequency) -> None:
    exact = fallbacks = 0
    for seed in range(30):
        logits = sampling_logits(seed, below_tokenizer=True)
        row = Qwen38CandidateRow.emulate(logits)
        history = _history(seed, row.ids)
        settings = [dict(top_k=32, top_p=1.0), dict(top_k=20, top_p=0.95, temperature=0.7), dict(top_k=5, top_p=0.8)]
        p = vllm_parameters(presence, frequency, **settings[seed % 3])
        reference = full_distribution(logits.float(), p, token_history=history, prompt_tokens=6)
        try:
            got = candidate_distribution(row, p, token_history=history, prompt_tokens=6)
        except Qwen38CandidateFallback:
            fallbacks += 1
            continue
        exact += 1
        assert torch.equal(got.tokens, reference.tokens), seed
        assert torch.equal(got.probabilities, reference.probabilities), seed
        # and the counts kept per request give the same law
        counts = Qwen38OutputCounts().update(history, 6)
        kept = candidate_distribution(row, p, prompt_tokens=6, output_counts=counts)
        assert torch.equal(kept.probabilities, got.probabilities) and torch.equal(kept.tokens, got.tokens)
    assert exact >= 10


def _guard_case() -> tuple[torch.Tensor, list[int], Qwen38SamplingParameters, int]:
    """Ten peaks 10, 9, .., 1 at ids 100..109; top_k 8 keeps 10..3 and top_p 0.9 the nucleus {10, 9, 8}. Unread
    token 5000 (raw -1, below every shard's floor) is in the output twice: presence -2, frequency -2 lift it to 5,
    between the nucleus minimum (8) and the top-k minimum (3)."""

    generator = torch.Generator().manual_seed(9)
    logits = (torch.randn(VOCAB_SIZE, generator=generator) * 0.1).clamp(-0.4, 0.4)
    for index in range(10):
        logits[100 + index] = 10.0 - index
    unread = 5000
    logits[unread] = -1.0
    logits = logits.to(torch.bfloat16)
    p = vllm_parameters(-2.0, -2.0, top_k=8, top_p=0.9)
    return logits, [1, 2, 3, unread, unread], p, unread


def test_the_guard_tests_the_top_k_minimum_not_the_nucleus_minimum() -> None:
    logits, history, p, unread = _guard_case()
    row = Qwen38CandidateRow.emulate(logits)
    assert unread not in row.ids.reshape(-1).tolist()
    # The truth: the unread token enters the top 8 (at 5), so the softmax every top-p cut is taken over changes.
    reference = full_distribution(logits.float(), p, token_history=history, prompt_tokens=3)
    assert reference.tokens[reference.probabilities > 0].tolist() == [100, 101, 102]  # the nucleus itself is unchanged ...
    hidden = logits.clone()
    hidden[unread] = -30.0
    naive = full_distribution(hidden.float(), p, token_history=history, prompt_tokens=3)  # the candidates-only law
    assert naive.tokens[naive.probabilities > 0].tolist() == [100, 101, 102]
    assert not torch.equal(naive.probabilities, reference.probabilities)  # ... but its probabilities move
    # A nucleus-minimum guard would pass (8 > bound); the top-k guard fails and the full row decides.
    bound = unread_bound(row.shard_floor, torch.tensor([2]), p)
    assert 3.0 < float(bound) < 8.0
    with pytest.raises(Qwen38CandidateFallback):
        candidate_distribution(row, p, token_history=history, prompt_tokens=3)
    rows = Qwen38CandidateRows.from_host_rows(row.to_host_row().reshape(1, -1))
    batched = candidate_distributions(rows, p, token_history=history[:-1], row_tokens=[history[-1]], prompt_tokens=3)
    assert isinstance(batched.outcomes[0], Qwen38CandidateFallback)
    # Without the lift (the token not in the output) the row is exact and equals the truth.
    # (109's raw 1 is read; lifted to 5 it enters the top 8, which still ends above every unread bound)
    exact = candidate_distribution(row, p, token_history=history[:3] + [109], prompt_tokens=3)
    truth = full_distribution(logits.float(), p, token_history=history[:3] + [109], prompt_tokens=3)
    assert torch.equal(exact.tokens, truth.tokens)
    assert torch.equal(exact.probabilities, truth.probabilities)


def test_a_tie_with_the_bound_falls_back() -> None:
    # the k-th value equal to the bound (ties included): not provably exact
    row_logits = torch.full((VOCAB_SIZE,), -3.0)
    for index in range(40):
        row_logits[200 + index] = 6.0 - 0.0625 * index
    row = Qwen38CandidateRow.emulate(row_logits.to(torch.bfloat16))
    floor = float(row.shard_floor)
    kth = sorted(row.values.reshape(-1).tolist(), reverse=True)[3]
    p = vllm_parameters(-(kth - floor), 0.0, top_k=4)  # an unread seen token at the floor lifts exactly to the k-th
    unread = next(t for t in range(TOKENIZER_SIZE) if t not in row.ids.reshape(-1).tolist() and row_logits[t] == -3.0)
    history = [1, unread]
    assert float(unread_bound(row.shard_floor, torch.tensor([1]), p)) == kth
    with pytest.raises(Qwen38CandidateFallback):
        candidate_distribution(row, p, token_history=history, prompt_tokens=1)


# --- the speculative rows -------------------------------------------------------------------------------------------


def _vllm_spec_outputs(output: list[int], spec: list[int]) -> list[list[int]]:
    """vLLM 0.31's ``_combine_outputs_with_spec_tokens`` (rejection_sampler.py) for one request."""

    try:
        from vllm.v1.sample.rejection_sampler import RejectionSampler

        return RejectionSampler._combine_outputs_with_spec_tokens([output], [spec])
    except ImportError:
        result = [output]
        for i in range(len(spec) - 1):
            result.append([*result[-1], spec[i]])
        return result


@pytest.mark.parametrize("presence, frequency", PENALTIES)
def test_the_pass_rows_count_vllms_speculative_outputs(presence, frequency) -> None:
    exact = 0
    for seed in range(12):
        rows_logits = [sampling_logits(40 * seed + row, peaks=8, below_tokenizer=True) for row in range(5)]
        rows = Qwen38CandidateRows.from_host_rows(
            torch.stack([Qwen38CandidateRow.emulate(l).to_host_row().reshape(-1) for l in rows_logits])
        )
        prompt_part = [7, 8, 9]
        # a lifting penalty sends a row with an unread output token to the full row (the guard tests cover that): none
        lifts = presence < 0 or frequency < 0
        committed = prompt_part + _history(seed, rows.ids[0], prompt_len=0, length=20, unread=0.0 if lifts else 0.4)
        pass_tokens = [int(rows.ids[j, 0, j]) for j in range(5)]  # drafts among the candidates
        pass_tokens[3] = pass_tokens[1]  # a draft repeated inside the pass
        # vLLM's target rows: the output (with the last sampled token t_P), then the drafts before the row
        outputs = _vllm_spec_outputs(committed[3:] + pass_tokens[:1], pass_tokens[1:] + [0])
        p = vllm_parameters(presence, frequency, top_k=20, top_p=0.95)
        counts = Qwen38OutputCounts().update(committed, 3)
        batched = candidate_distributions(
            rows, p, token_history=committed, row_tokens=pass_tokens, prompt_tokens=3, output_counts=counts
        )
        for j in range(5):
            assert committed[:3] + outputs[j] == committed + pass_tokens[: j + 1]
            reference = full_distribution(rows_logits[j].float(), p, token_history=committed[:3] + outputs[j], prompt_tokens=3)
            try:
                single = candidate_distribution(
                    Qwen38CandidateRow.emulate(rows_logits[j]), p, token_history=committed + pass_tokens[: j + 1], prompt_tokens=3
                )
            except Qwen38CandidateFallback:
                assert isinstance(batched.outcomes[j], Qwen38CandidateFallback)
                continue
            assert batched.outcomes[j] is None
            row_j = batched.row(j)
            assert torch.equal(row_j.tokens, single.tokens)
            assert torch.equal(row_j.probabilities, single.probabilities)
            assert torch.equal(single.tokens, reference.tokens)
            assert torch.equal(single.probabilities, reference.probabilities)
            exact += 1
    # presence -2 with frequency -2 lifts every unread output token by 4+: the guard sends most rows to the full row
    assert exact >= (1 if presence + frequency <= -3 else 10)


@pytest.mark.parametrize("presence, frequency", PENALTIES)
def test_candidate_greedy_is_the_penalized_argmax(presence, frequency) -> None:
    exact = 0
    p = vllm_parameters(presence, frequency, temperature=0.0, top_k=1, top_p=1.0)
    for seed in range(12):
        rows_logits = [sampling_logits(70 * seed + row, peaks=6, below_tokenizer=True) for row in range(5)]
        rows = Qwen38CandidateRows.from_host_rows(
            torch.stack([Qwen38CandidateRow.emulate(l).to_host_row().reshape(-1) for l in rows_logits])
        )
        argmaxes = [int(l.float().argmax()) for l in rows_logits]
        committed = [7, 8, 9] + argmaxes[:3] * (1 + seed % 3) + [argmaxes[4]]  # the argmaxes repeated in the output
        pass_tokens = argmaxes[:5]
        counts = Qwen38OutputCounts().update(committed, 3)
        got = candidate_greedy(rows, p, output_counts=counts, row_tokens=pass_tokens, prompt_tokens=3)
        for j in range(5):
            history = committed + pass_tokens[: j + 1]
            truth = sample_full_vocabulary(rows_logits[j].float(), p, token_history=history, prompt_tokens=3).token_id
            if got.outcomes[j] is None:
                assert int(got.tokens[j, 0]) == truth
                exact += 1
                single = sample_candidates(Qwen38CandidateRow.emulate(rows_logits[j]), p, token_history=history, prompt_tokens=3)
                assert single.token_id == truth
    assert exact >= 20


def test_accept_pass_with_penalties_is_the_per_row_reference() -> None:
    from models.demos.blackhole.qwen38_flash_next.tests.test_candidate_distributions_no_device import _same_decision

    decided = 0
    for seed in range(16):
        presence, frequency = PENALTIES[seed % len(PENALTIES)]
        p = vllm_parameters(presence, frequency, top_k=20, top_p=0.95, temperature=0.8, seed=100 + seed)
        rows_logits = [sampling_logits(900 + 7 * seed + row, peaks=8, below_tokenizer=True) for row in range(5)]
        tokens = [int(l.float().argmax()) for l in rows_logits]
        committed = [4, 5, 6] + tokens[:2] * 2 + [11, 12]
        decision, request, _ = _same_decision(p, committed, 3, tokens, rows_logits)
        decided += 1
        assert request.penalty_counts is not None and request.penalty_counts.length == len(committed)
    assert decided == 16


def test_accept_pass_greedy_penalized_takes_the_penalized_argmax() -> None:
    p = vllm_parameters(1.5, 0.5, temperature=0.0, top_k=1, top_p=1.0)
    rows_logits = [sampling_logits(1200 + row, peaks=8, below_tokenizer=True) for row in range(5)]
    argmaxes = [int(l.float().argmax()) for l in rows_logits]
    committed = [4, 5, 6, argmaxes[0], argmaxes[0]]  # row 0's argmax (d_1) is penalized in the output
    tokens = [77] + argmaxes[:4]  # t_P, then the unpenalized argmax drafts
    full_rows = torch.stack([l.float() for l in rows_logits])
    chain = SimpleNamespace(full_reads=0)
    chain.mtp_read_full_logits_rows = lambda: (setattr(chain, "full_reads", chain.full_reads + 1), full_rows)[1]
    session = SimpleNamespace(committed=list(committed), chain=chain)
    request = step.Qwen38SamplingRequest(p)
    assert request.greedy and request.device_policy() is None
    decision = step.accept_pass(session, request, 3, tokens, sampling_verify_head(rows_logits, tokens[1:]))
    # the reference: walk the rows while the draft is the penalized argmax
    accepted = 0
    while accepted < 4:
        history = committed + tokens[: accepted + 1]
        truth = sample_full_vocabulary(rows_logits[accepted].float(), p, token_history=history, prompt_tokens=3).token_id
        if truth != tokens[accepted + 1]:
            break
        accepted += 1
    history = committed + tokens[: accepted + 1]
    expected = sample_full_vocabulary(rows_logits[accepted].float(), p, token_history=history, prompt_tokens=3).token_id
    assert (decision.accepted, decision.next_token) == (accepted, expected)


# --- admission and the switch ---------------------------------------------------------------------------------------


def test_the_switch_is_default_on(monkeypatch) -> None:
    # D31: unset / empty is on, 0 off, anything else an error (as QWEN38_MTP_SAMPLED_DRAFTS since D21b)
    monkeypatch.delenv(step.DEVICE_PENALTIES_ENV, raising=False)
    assert step.device_penalties_from_env() is True
    for value, expected in (("1", True), (" 1 ", True), ("0", False), ("", True)):
        assert step.device_penalties_from_env({step.DEVICE_PENALTIES_ENV: value}) is expected
    for value in ("maybe", "on", "true", "off", "no"):
        with pytest.raises(ValueError):
            step.device_penalties_from_env({step.DEVICE_PENALTIES_ENV: value})
    assert step.penalty_drafts_from_env({}) == "argmax"
    with pytest.raises(ValueError):
        step.penalty_drafts_from_env({step.PENALTY_DRAFTS_ENV: "both"})


@pytest.mark.parametrize("switch", [False, True])
def test_admission_follows_the_switch(monkeypatch, switch) -> None:
    monkeypatch.setenv(step.DEVICE_PENALTIES_ENV, "1" if switch else "0")
    params = SimpleNamespace(presence_penalty=1.5, frequency_penalty=0.0)
    assert (batch.batch_request_refusal(params) is None) is switch
    assert (batch.batch_request_refusal(SimpleNamespace(presence_penalty=0.0, frequency_penalty=-0.5)) is None) is switch
    assert "image" in batch.batch_request_refusal(None, has_images=True)  # everything else as before
    row = vllm_adapter.Qwen38VLLMSamplingRow.from_params(sampled_params(presence_penalty=[1.5], frequency_penalty=[0.5]))
    assert (row.refusal() is None) is switch
    repetition = vllm_adapter.Qwen38VLLMSamplingRow.from_params(
        sampled_params(presence_penalty=[1.5], repetition_penalty=[1.1])
    )
    assert "penalt" in repetition.refusal()  # repetition stays on vLLM's host sampler
    logprobs = vllm_adapter.Qwen38VLLMSamplingRow.from_params(
        sampled_params(presence_penalty=[1.5], enable_log_probs=[True])
    )
    assert logprobs.refusal() is not None
    if switch:
        request = vllm_adapter.sampling_request(row)
        assert request.parameters.vllm_penalties and request.device_policy() is None
        greedy = vllm_adapter.sampling_request(
            vllm_adapter.Qwen38VLLMSamplingRow.from_params(greedy_params(presence_penalty=[1.5]))
        )
        assert greedy.greedy and greedy.parameters.top_k == 1 and greedy.parameters.vllm_penalties
    # without penalties nothing changes
    assert vllm_adapter.sampling_request(vllm_adapter.Qwen38VLLMSamplingRow.from_params(greedy_params())) is None
    plain = vllm_adapter.sampling_request(vllm_adapter.Qwen38VLLMSamplingRow.from_params(sampled_params()))
    assert not plain.parameters.vllm_penalties and plain.device_policy() is not None


@pytest.mark.parametrize("switch", [False, True])
def test_the_capability_is_declared_only_under_the_switch(monkeypatch, switch) -> None:
    monkeypatch.setenv(step.DEVICE_PENALTIES_ENV, "1" if switch else "0")
    adapter, _ = make_adapter()
    assert adapter.model_capabilities["supports_device_penalties"] is False
    assert ("device_penalties" in adapter.model_capabilities) is switch
    if switch:
        assert adapter.model_capabilities["device_penalties"] == ["presence_penalty", "frequency_penalty"]
    assert "device_penalties" not in vllm_adapter.Qwen38ForCausalLM.model_capabilities


def test_output_start_from_vllms_output_tokens() -> None:
    assert vllm_adapter.output_start(20, None) is None
    assert vllm_adapter.output_start(20, torch.tensor([[5, 6, 7, -1, -1]])) == 18
    assert vllm_adapter.output_start(20, torch.tensor([[5, 6, 7, -1]]), last_token=7) == 18
    assert vllm_adapter.output_start(20, torch.tensor([[5, 6, 7, -1]]), last_token=8) is None  # not this row's
    two = torch.tensor([[5, 6, -1], [9, 10, 11]])
    assert vllm_adapter.output_start(30, two, 1, last_token=11) == 28
    assert vllm_adapter.output_start(1, torch.tensor([[5, 6, 7]])) is None  # longer than the history
    request = step.Qwen38SamplingRequest(vllm_parameters(1.5, 0.0))
    request.prompt_tokens = 25
    vllm_adapter.sync_output_start(request, 30, two, 1, last_token=11)
    assert request.prompt_tokens == 28
    plain = step.Qwen38SamplingRequest(Qwen38SamplingParameters(temperature=1.0, top_p=1.0, top_k=20, presence_penalty=0.0, seed=1))
    plain.prompt_tokens = 25
    vllm_adapter.sync_output_start(plain, 30, two, 1, last_token=11)
    assert plain.prompt_tokens == 25  # not a penalized request: untouched


# --- the adapters end to end on the fake devices ---------------------------------------------------------------------


def _replay(ids: list[int], steps: int, p: Qwen38SamplingParameters, logits_of) -> list[int]:
    """vLLM's sampler on the fake model's full rows: penalties over the output, the request's generator."""

    generator = torch.Generator().manual_seed(p.seed)
    history, tokens = list(ids), []
    for _ in range(steps):
        sample = sample_full_vocabulary(
            logits_of(history), p, token_history=history, prompt_tokens=len(ids), generator=None if p.temperature == 0 else generator
        )
        tokens.append(sample.token_id)
        history.append(sample.token_id)
    return tokens


def _spread(history: list[int]) -> torch.Tensor:
    from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_batch_no_device import spread_logits

    return spread_logits(history)


@pytest.mark.parametrize("presence, frequency", [(1.5, 0.0), (0.0, 0.5), (1.5, 0.5), (-1.0, -0.5)])
@pytest.mark.parametrize("greedy", [False, True])
def test_the_one_sequence_adapter_serves_penalties_as_vllm(monkeypatch, presence, frequency, greedy) -> None:
    monkeypatch.setenv(step.DEVICE_PENALTIES_ENV, "1")
    ids = prompt(30, 5)
    steps = 14
    params = (greedy_params if greedy else sampled_params)(presence_penalty=[presence], frequency_penalty=[frequency])
    adapter, chain = make_adapter(spread=True)
    tokens = vllm_sampled(adapter, ids, steps, params)
    request = adapter.sequence.sampling_request
    assert request.parameters.vllm_penalties and not adapter.sequence.device_draws
    p = request.parameters
    assert tokens == _replay(ids, steps, p, _spread)
    assert chain.inputs[len(ids) :] == tokens[:-1]


@pytest.mark.parametrize("presence, frequency", [(1.5, 0.5), (-1.0, -0.5)])
def test_the_lanes_serve_penalties_as_vllm(monkeypatch, presence, frequency) -> None:
    from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_batch_no_device import Requests, _compact
    from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_batch_no_device import (
        make_adapter as make_lanes,
    )

    monkeypatch.setenv(step.DEVICE_PENALTIES_ENV, "1")
    steps = 10
    a, b = prompt(41, 1), prompt(26, 2)
    pa = sampled_params(seed=11, presence_penalty=[presence], frequency_penalty=[frequency])
    pb = greedy_params(presence_penalty=[presence], frequency_penalty=[frequency])
    adapter, _, _ = make_lanes(lanes=2, spread=True)
    runner = Requests(adapter)
    runner.add("a", a, pa)
    runner.step()
    runner.add("b", b, pb)
    _compact(runner)
    while any(len(runner.tokens[n]) < steps for n in runner.tokens):
        runner.step()
    for name, ids, params in (("a", a, pa), ("b", b, pb)):
        p = vllm_adapter.sampling_request(vllm_adapter.Qwen38VLLMSamplingRow.from_params(params)).parameters
        assert runner.tokens[name][:steps] == _replay(ids, steps, p, _spread), name


def test_penalties_zero_keep_the_device_route(monkeypatch) -> None:
    monkeypatch.setenv(step.DEVICE_PENALTIES_ENV, "1")
    ids = prompt(30, 6)
    on, chain_on = make_adapter(spread=True)
    tokens_on = vllm_sampled(on, ids, 10, sampled_params())
    monkeypatch.setenv(step.DEVICE_PENALTIES_ENV, "0")
    off, chain_off = make_adapter(spread=True)
    assert vllm_sampled(off, ids, 10, sampled_params()) == tokens_on
    assert on.sequence.device_draws and chain_on.log == chain_off.log


@pytest.mark.parametrize("greedy", [False, True])
def test_d26_device_accept_leaves_penalized_rows_to_accept_pass(monkeypatch, greedy) -> None:
    """D26 on + D28 on: a penalized request never gets the device accept planner; its passes are accept_pass's."""

    from functools import partial

    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_mtp_device_accept as device_accept
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_mtp as one
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_mtp_batch as lanes

    monkeypatch.setenv(step.DEVICE_PENALTIES_ENV, "1")
    params = (greedy_params if greedy else sampled_params)(presence_penalty=[1.5], frequency_penalty=[0.5])
    request = vllm_adapter.sampling_request(vllm_adapter.Qwen38VLLMSamplingRow.from_params(params))
    plain = vllm_adapter.sampling_request(vllm_adapter.Qwen38VLLMSamplingRow.from_params(sampled_params()))
    assert step.spec_device_admission(request) is not None and step.spec_device_admission(plain) is None
    assert device_accept.refusal(request, 4) == "refused: penalties"
    chain = SimpleNamespace(mtp_spec_device_accept=True)
    sequence = SimpleNamespace(chain=chain, sampling_request=request, session=SimpleNamespace(committed=[1, 2]))
    adapter = SimpleNamespace(sequence=sequence)
    assert one.Qwen38MTPForCausalLM._spec_planner(adapter, "sampled") is None
    decide = one.Qwen38MTPForCausalLM._decide(adapter, "sampled")
    assert isinstance(decide, partial) and decide.func is step.accept_pass
    owner = SimpleNamespace(request=request, driver=SimpleNamespace(chain=chain, session=sequence.session))
    assert lanes.Qwen38MTPBatchForCausalLM._spec_planner(None, owner, "sampled") is None
    assert lanes.Qwen38MTPBatchForCausalLM._decide(None, owner, "sampled").func is step.accept_pass
    sequence.sampling_request = owner.request = plain  # the unpenalized request keeps D26's planner
    assert one.Qwen38MTPForCausalLM._spec_planner(adapter, "sampled") is not None
    assert lanes.Qwen38MTPBatchForCausalLM._spec_planner(None, owner, "sampled") is not None
