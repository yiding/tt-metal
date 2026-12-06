# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D21: MTP drafts sampled by the device sampler, accepted by speculative sampling, without a device.

The host law of a draft (``mtp_draft_sampling.draft_law``) against the device sampler's host reference at every
interval boundary, ties and filter edges; the speculative-sampling acceptance's output law (exact and Monte Carlo);
``accept_pass``'s speculative branch, its draw check and its decision fields; the switch and the draft stream.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.tests.helpers.sampling import (
    sampling_host_rows,
    sampling_logits,
    sampling_parameters,
)
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_sampling as step
from models.demos.blackhole.qwen38_flash_next.ttnn import device_sampler as ds
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_draft_sampling as mds
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2
from models.demos.blackhole.qwen38_flash_next.ttnn import speculative_sampling as spec
from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import (
    SAMPLING_CANDIDATES_PER_DEVICE,
    TP_SIZE,
    ZERO_EMBEDDING_TOKEN,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.sampling import (
    Qwen38CandidateRow,
    Qwen38RowDistribution,
    Qwen38SamplingParameters,
    UniformStream,
)

SCALE = 1 << 24
POLICIES = (
    ds.Qwen38DeviceSamplerPolicy(temperature=1.0, top_k=20, top_p=0.95, min_p=0.0),  # the IFBench / E2 policy
    ds.Qwen38DeviceSamplerPolicy(temperature=0.6, top_k=20, top_p=0.95, min_p=0.0),
    ds.Qwen38DeviceSamplerPolicy(temperature=1.0, top_k=1, top_p=1.0, min_p=0.0),  # one kept lane
    ds.Qwen38DeviceSamplerPolicy(temperature=4.0, top_k=32, top_p=1.0, min_p=0.0),  # the widest
    ds.Qwen38DeviceSamplerPolicy(temperature=0.1, top_k=32, top_p=0.5, min_p=0.0),
    ds.Qwen38DeviceSamplerPolicy(temperature=1.5, top_k=5, top_p=0.8, min_p=0.05),
    ds.Qwen38DeviceSamplerPolicy(temperature=1.0, top_k=32, top_p=0.01, min_p=0.0),  # top-p keeps lane 0 only
    ds.Qwen38DeviceSamplerPolicy(temperature=0.7, top_k=32, top_p=1.0, min_p=1.0),  # min-p keeps the maximum's ties
)


def _rows(seeds, *, quantum: float | None = None) -> torch.Tensor:
    logits = []
    for seed in seeds:
        row = sampling_logits(seed)
        if quantum is not None:  # coarse logits: many exact ties among the candidates (rank by id)
            row = (row.to(torch.float32) / quantum).round().mul(quantum).to(torch.bfloat16)
        logits.append(row)
    return sampling_host_rows(logits).to(torch.float32)


def _drafter_rows(seeds, *, noise: float = 1.0, salt: int = 1) -> torch.Tensor:
    """A drafter's rows: the target's logits (``_rows(seeds)``) plus Gaussian noise (an MTP head's near miss)."""

    logits = []
    for seed in seeds:
        generator = torch.Generator().manual_seed(seed * 1009 + salt)
        row = sampling_logits(seed).to(torch.float32)
        logits.append((row + noise * torch.randn(row.shape, generator=generator)).to(torch.bfloat16))
    return sampling_host_rows(logits).to(torch.float32)


def _tie_row(value: float = 13.0) -> torch.Tensor:
    """Every candidate the same value: the rank is the id order alone."""

    k = SAMPLING_CANDIDATES_PER_DEVICE
    values = torch.full((TP_SIZE, k), value, dtype=torch.float32)
    ids = torch.stack([torch.arange(k, dtype=torch.int64) * 3 + 1 + d * 1000 for d in range(TP_SIZE)])
    return Qwen38CandidateRow(values, ids).to_host_row().reshape(-1).to(torch.float32)


def _reference(row: torch.Tensor, policy, n: int) -> ds.Qwen38DeviceSample:
    values, ids = ds.candidate_row_lanes(row)
    return ds.device_sampler_reference(values, ids, policy, n / SCALE)


def _check_law(row: torch.Tensor, policy) -> mds.Qwen38DraftLaw:
    law = mds.draft_law(row, policy)
    assert int(law.counts.sum()) == SCALE
    assert torch.equal(law.starts[1:], (law.starts + law.counts)[:-1])
    assert int(law.starts[0]) == 0 and bool((law.counts >= 0).all())
    first = _reference(row, policy, 0)
    assert first.kept == law.tokens.numel()
    for lane in range(law.tokens.numel()):
        count, start = int(law.counts[lane]), int(law.starts[lane])
        if count == 0:
            continue
        for n in {start, start + count - 1}:  # both ends of the lane's interval
            assert _reference(row, policy, n).token_id == int(law.tokens[lane]), (policy, lane, n)
            assert law.draw(n / SCALE) == int(law.tokens[lane])
        for n in (start - 1, start + count):  # just outside: another lane
            if 0 <= n < SCALE:
                assert _reference(row, policy, n).token_id != int(law.tokens[lane]) or bool(
                    (law.tokens == law.tokens[lane]).sum() > 1
                )
    return law


@pytest.mark.parametrize("policy", POLICIES, ids=lambda p: f"T{p.temperature}-k{p.top_k}-p{p.top_p}-m{p.min_p}")
def test_draft_law_is_the_device_sampler_reference_at_every_interval_boundary(policy) -> None:
    for row in _rows(range(3)):
        _check_law(row, policy)
    for row in _rows(range(10, 12), quantum=0.5):  # ties
        _check_law(row, policy)
    _check_law(_tie_row(), policy)


def test_draft_law_matches_the_reference_on_random_uniforms() -> None:
    generator = torch.Generator().manual_seed(21)
    policy = POLICIES[0]
    for row in _rows(range(20, 24)):
        law = mds.draft_law(row, policy)
        for n in torch.randint(0, SCALE, (200,), generator=generator).tolist():
            assert law.draw(n / SCALE) == _reference(row, policy, n).token_id


def test_draft_law_probabilities_are_exact_and_follow_the_weights() -> None:
    policy = POLICIES[3]  # top_k 32, top_p 1: q is the table weights over the 32 best, renormalised (to 2**-24)
    row = _rows([5])[0]
    law = mds.draft_law(row, policy)
    distribution = law.distribution()
    assert float(distribution.probabilities.sum()) == 1.0
    values, ids = ds.candidate_row_lanes(row)
    order = torch.argsort(-values[torch.argsort(ids)], stable=True)
    assert law.tokens.numel() == 32
    table = ds.weight_table(policy.temperature).reshape(-1)
    s = torch.sort(values, descending=True).values
    weights = table[torch.clamp(torch.floor((s - s[0]) * -float(ds.DELTA_GRID)), 0, ds.TABLE_SIZE - 1).long()][:32]
    expected = weights.double() / weights.double().sum()
    assert torch.allclose(law.counts.double() / SCALE, expected, atol=2.0 / SCALE * 2)
    assert order.numel() == values.numel()


def test_draft_law_refuses_the_greedy_policy_and_the_presence_penalty(expect_error) -> None:
    row = _rows([1])[0]
    with expect_error(ValueError, match="greedy"):
        mds.draft_law(row, ds.Qwen38DeviceSamplerPolicy.greedy_policy())
    with expect_error(ValueError, match="presence"):
        mds.draft_law(row, ds.Qwen38DeviceSamplerPolicy(1.0, 20, 0.95, 0.0, presence_penalty=0.5))
    with expect_error(ValueError, match="multiple"):
        mds.draft_law(row, POLICIES[0]).draw(0.3)


def test_check_draws_and_the_proposal() -> None:
    policy = POLICIES[0]
    rows = _rows([30, 31, 32])
    uniforms = (0.0, 12345 / SCALE, (SCALE - 1) / SCALE)
    proposal = mds.Qwen38DraftProposal(rows, policy, uniforms)
    laws = proposal.laws()
    drafts = [law.draw(u) for law, u in zip(laws, uniforms)]
    assert mds.check_draws(laws, uniforms, drafts) == []
    wrong = list(drafts)
    wrong[1] = int(laws[1].tokens[-1]) if int(laws[1].tokens[0]) == drafts[1] else int(laws[1].tokens[0])
    assert mds.check_draws(laws, uniforms, wrong) == [1]
    decision = SimpleNamespace(draft_policy=policy, draft_uniforms=uniforms)
    assert mds.proposal_for(object(), rows, decision).uniforms == uniforms
    assert mds.proposal_for(None, rows, decision) is None
    assert mds.proposal_for(object(), None, decision) is None
    assert mds.proposal_for(object(), rows, SimpleNamespace(draft_policy=None, draft_uniforms=None)) is None


def test_switch_default_follows_the_sampler_program(monkeypatch) -> None:
    """Where the active model does not admit ``fused/sampler_tail`` (the second model at TP2), unset / empty is off;
    an explicit 1 or 0 is taken as given. The first model admits it at TP1 / TP2 / TP4 (default on)."""

    monkeypatch.setattr(mds, "sampler_tail_admitted", lambda: False)
    assert mds.sampled_drafts_from_env({}) is False
    assert mds.sampled_drafts_from_env({mds.SAMPLED_DRAFTS_ENV: ""}) is False
    assert mds.sampled_drafts_from_env({mds.SAMPLED_DRAFTS_ENV: "1"}) is True
    assert mds.sampled_drafts_from_env({mds.SAMPLED_DRAFTS_ENV: "0"}) is False
    monkeypatch.setattr(mds, "sampler_tail_admitted", lambda: True)
    assert mds.sampled_drafts_from_env({}) is True


def test_switch_and_draft_stream(expect_error) -> None:
    assert mds.sampled_drafts_from_env({}) is True  # default on since D21b
    assert mds.sampled_drafts_from_env({mds.SAMPLED_DRAFTS_ENV: ""}) is True
    assert mds.sampled_drafts_from_env({mds.SAMPLED_DRAFTS_ENV: "0"}) is False
    assert mds.sampled_drafts_from_env({mds.SAMPLED_DRAFTS_ENV: "1"}) is True
    with expect_error(ValueError, match=mds.SAMPLED_DRAFTS_ENV):
        mds.sampled_drafts_from_env({mds.SAMPLED_DRAFTS_ENV: "yes"})
    request = step.Qwen38SamplingRequest(sampling_parameters(temperature=1.0, top_p=0.95, top_k=20, seed=7))
    assert request.draft_stream.seed == mds.draft_stream_seed(7) != 7
    assert request.draft_stream.next_uniform() == UniformStream(mds.draft_stream_seed(7)).next_uniform()


# --- the speculative-sampling acceptance ----------------------------------------------------------------------


def _first_token_law(p: Qwen38RowDistribution, q: Qwen38RowDistribution) -> dict[int, float]:
    """The first emitted token's law under accept_speculative's rule, integrated exactly over d ~ q and the accept
    uniform (the residual is taken from the module's own ``residual_distribution``)."""

    law: dict[int, float] = {}
    residual = spec.residual_distribution(p, q)
    for d, q_d in zip(q.tokens.tolist(), q.probabilities.tolist()):
        if q_d == 0:
            continue
        ratio = min(1.0, p.probability(d) / q_d)
        law[d] = law.get(d, 0.0) + q_d * ratio
        if ratio < 1:
            assert residual is not None and residual.probability(d) == 0.0  # the rejected draft is never re-drawn
            for token, r in zip(residual.tokens.tolist(), residual.probabilities.tolist()):
                law[token] = law.get(token, 0.0) + q_d * (1 - ratio) * r
    return law


def _laws(seeds, policy):
    return [mds.draft_law(row, policy).distribution() for row in _rows(seeds)]


@pytest.mark.parametrize("policy", POLICIES[:2] + POLICIES[3:6], ids=lambda p: f"T{p.temperature}-k{p.top_k}")
def test_speculative_first_token_law_is_the_target_exactly(policy) -> None:
    for seed in range(6):
        p, q_other = _laws([100 + seed, 200 + seed], policy)  # the target and a drafter on other logits
        q = mds.draft_law(_drafter_rows([100 + seed])[0], policy).distribution()  # a near drafter
        q_same = _laws([100 + seed], policy)[0]
        for drafter in (q, q_other, q_same):
            law = _first_token_law(p, drafter)
            assert sum(law.values()) == pytest.approx(1.0, abs=1e-12)
            for token in set(law) | set(p.tokens.tolist()):
                assert abs(law.get(token, 0.0) - p.probability(token)) < 1e-12, (seed, token)
        # q == p: every draft is accepted
        assert all(
            min(1.0, p.probability(d) / q_same.probability(d)) == 1.0
            for d, w in zip(q_same.tokens.tolist(), q_same.probabilities.tolist())
            if w > 0
        )


def test_speculative_acceptance_monte_carlo_matches_the_target_and_the_expected_acceptance() -> None:
    """D20's CPU check on the final code: k = 3 passes, drafts drawn from the device law at the draft stream's
    uniforms, accept_speculative on the request stream; the first two emitted tokens' joint law vs p_0 x p_1."""

    policy = POLICIES[0]
    targets = _laws([300, 301, 302, 303], policy)
    drafter_rows = _drafter_rows([300, 301, 302])
    drafters = [mds.draft_law(row, policy) for row in drafter_rows]
    draft_stream, stream = UniformStream(11), UniformStream(12)
    trials = 40_000
    first: dict[int, int] = {}
    accepted = 0
    for _ in range(trials):
        drafts = [law.draw(draft_stream.next_uniform()) for law in drafters]
        acceptance = spec.accept_speculative(
            lambda row: targets[row], drafts, [law.distribution() for law in drafters], stream.next_uniform
        )
        emitted = [*drafts[: acceptance.accepted], acceptance.token]
        first[emitted[0]] = first.get(emitted[0], 0) + 1
        accepted += acceptance.accepted >= 1
    p0 = targets[0]
    worst = 0.0
    for token in set(first) | set(p0.tokens.tolist()):
        expected = p0.probability(token)
        observed = first.get(token, 0) / trials
        sigma = math.sqrt(max(expected * (1 - expected), 1e-12) / trials)
        worst = max(worst, abs(observed - expected) / sigma if expected > 0 else observed * trials)
    assert worst < 5.0
    q0 = drafters[0].distribution()
    expected_accept = sum(min(p0.probability(d), w) for d, w in zip(q0.tokens.tolist(), q0.probabilities.tolist()))
    sigma = math.sqrt(expected_accept * (1 - expected_accept) / trials)
    assert expected_accept > 0.3  # a drafter near the target: the test exercises both branches
    assert abs(accepted / trials - expected_accept) < 5 * sigma


def test_speculative_acceptance_falls_back_to_the_point_mass_correction_for_a_draft_q_cannot_draw() -> None:
    p = Qwen38RowDistribution(torch.tensor([1, 2, 3]), torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64))
    q = Qwen38RowDistribution(torch.tensor([1, 2]), torch.tensor([0.25, 0.75], dtype=torch.float64))
    rest = Qwen38RowDistribution(torch.tensor([1, 2, 3]), torch.tensor([0.25, 0.5, 0.25], dtype=torch.float64))
    # q(3) = 0: ratio 0, rejection, the point-mass residual p without 3
    result = spec.accept_speculative(lambda row: p if row == 0 else rest, [3], [q], iter([0.0, 0.0]).__next__)
    assert (result.accepted, result.acceptance_probabilities) == (0, (0.0,)) and result.token in (1, 2)
    # q(2) = 0.75 > p(2) = 0.3: ratio 0.4; u = 0.5 rejects; residual norm(max(0, p - q)) = {1: 0.25, 3: 0.2} / 0.45
    result = spec.accept_speculative(lambda row: p if row == 0 else rest, [2], [q], iter([0.5, 0.0]).__next__)
    assert result.acceptance_probabilities == (pytest.approx(0.4),) and result.accepted == 0 and result.token == 1
    residual = spec.residual_distribution(p, q)
    assert residual.probability(2) == 0 and residual.probability(1) == pytest.approx(0.25 / 0.45)
    # u = 0.3 accepts; full acceptance draws from row 1
    result = spec.accept_speculative(lambda row: p if row == 0 else rest, [2], [q], iter([0.3, 0.0]).__next__)
    assert (result.accepted, result.token, result.draws) == (1, 1, 2)


# --- accept_pass -----------------------------------------------------------------------------------------------


def _head(target_rows, tokens, proposal, samplable=True):
    return mtp_v2.Qwen38TTNNVerifyHeadReadback(
        0, tokens[0], tuple(tokens), target_rows, draft_proposal=proposal, drafts_samplable=samplable
    )


def _session(full_rows=None):
    def read_full():
        if full_rows is None:
            raise AssertionError("no fallback expected")
        return full_rows

    return SimpleNamespace(committed=[11, 12, 13], chain=SimpleNamespace(mtp_read_full_logits_rows=read_full))


@pytest.mark.parametrize("k", (2, 3))
def test_accept_pass_takes_the_speculative_branch_on_a_matching_proposal(k: int) -> None:
    parameters = sampling_parameters(temperature=1.0, top_p=0.95, top_k=20, seed=3)
    policy = step.Qwen38SamplingRequest(parameters).device_policy()
    target_rows = _rows([500 + j for j in range(k + 1)])
    drafter_rows = _drafter_rows([500 + j for j in range(k)])
    for trial in range(6):
        uniforms = tuple(((trial * 7919 + j * 104729) % SCALE) / SCALE for j in range(k))
        proposal = mds.Qwen38DraftProposal(drafter_rows, policy, uniforms)
        drafts = [law.draw(u) for law, u in zip(proposal.laws(), uniforms)]
        tokens = [42, *drafts]
        request = step.Qwen38SamplingRequest(parameters)
        decision = step.accept_pass(_session(), request, 3, tokens, _head(target_rows, tokens, proposal))
        assert decision.statistics.get("speculative") is True
        assert request.mtp.speculative_passes == 1 and request.mtp.draft_mismatches == 0
        assert decision.draft_policy == policy and len(decision.draft_uniforms) == k
        fresh = UniformStream(mds.draft_stream_seed(3))
        assert decision.draft_uniforms == tuple(fresh.next_uniform() for _ in range(k))
        alignment = [*drafts[: decision.accepted], decision.next_token]
        assert list(decision.alignment_tokens) == alignment + [ZERO_EMBEDDING_TOKEN] * (k + 1 - len(alignment))
        # the same verdict as accept_speculative on the same distributions and the same request stream
        twin = step.Qwen38SamplingRequest(parameters)
        distributions = step.candidate_distributions(
            step.Qwen38CandidateRows.from_host_rows(target_rows), parameters,
            token_history=[11, 12, 13], row_tokens=tokens, prompt_tokens=3,
        )  # fmt: skip
        expected = spec.accept_speculative(
            distributions.row, drafts, [law.distribution() for law in proposal.laws()], twin.draw
        )
        assert (decision.accepted, decision.next_token) == (expected.accepted, expected.token)


def test_accept_pass_falls_back_to_the_point_mass_on_a_mismatched_draft_and_asks_no_draws_when_not_samplable() -> None:
    k = 3
    parameters = sampling_parameters(temperature=1.0, top_p=0.95, top_k=20, seed=4)
    policy = step.Qwen38SamplingRequest(parameters).device_policy()
    target_rows = _rows([700 + j for j in range(k + 1)])
    drafter_rows = _drafter_rows([700 + j for j in range(k)])
    uniforms = (0.0, 0.5, 0.75)
    proposal = mds.Qwen38DraftProposal(drafter_rows, policy, uniforms)
    laws = proposal.laws()
    drafts = [law.draw(u) for law, u in zip(laws, uniforms)]
    drafts[2] = next(int(t) for t in laws[2].tokens if int(t) != drafts[2])
    tokens = [42, *drafts]
    request = step.Qwen38SamplingRequest(parameters)
    decision = step.accept_pass(_session(), request, 3, tokens, _head(target_rows, tokens, proposal))
    assert request.mtp.draft_mismatches == 1 and request.mtp.speculative_passes == 0
    assert "speculative" not in decision.statistics
    twin = step.Qwen38SamplingRequest(parameters)
    distributions = step.candidate_distributions(
        step.Qwen38CandidateRows.from_host_rows(target_rows), parameters,
        token_history=[11, 12, 13], row_tokens=tokens, prompt_tokens=3,
    )  # fmt: skip
    expected = spec.accept_point_mass(distributions.row, drafts, twin.draw)
    assert (decision.accepted, decision.next_token) == (expected.accepted, expected.token)
    # not samplable (no sampler on the form) or a greedy request: no draft policy, no draft-stream draw
    request = step.Qwen38SamplingRequest(parameters)
    decision = step.accept_pass(_session(), request, 3, tokens, _head(target_rows, tokens, None, samplable=False))
    assert decision.draft_policy is None and decision.draft_uniforms is None
    assert request.draft_stream.draws == 0


# --------------------------------------------------------------------------- D25: the numpy law, N(c) in closed form


def test_theta_below_closed_form_equals_the_search():
    import numpy as np

    rng = np.random.default_rng(23)
    for trial in range(2000):
        total = int(rng.integers(1 << 18, 33 << 18)) if trial % 4 else int(rng.integers(2, SCALE))
        c = np.unique(
            np.concatenate(
                [
                    rng.integers(1, total + 1, 30),
                    [1, 2, total, max(1, total - 1)],
                    [1 << e for e in range(1, 24) if (1 << e) <= total],
                ]
            )
        )
        assert np.array_equal(mds._theta_below_closed(c, total), mds._theta_below(c, total)), (total, c)


@pytest.mark.parametrize("policy", POLICIES, ids=lambda p: f"T{p.temperature}-k{p.top_k}-p{p.top_p}-m{p.min_p}")
def test_numpy_law_equals_the_reference(policy):
    rows = torch.cat(
        [_rows(range(60)), _rows(range(60, 80), quantum=0.5), _drafter_rows(range(80, 120)), _tie_row().reshape(1, -1)]
    )
    for row in rows:
        got, ref = mds.draft_law(row, policy), mds.draft_law_reference(row, policy)
        assert (
            torch.equal(got.tokens, ref.tokens)
            and torch.equal(got.counts, ref.counts)
            and torch.equal(got.starts, ref.starts)
        )


def test_cached_weight_tables_are_the_sampler_tables_and_read_only():
    import numpy as np

    for temperature in (0.1, 0.6, 1.0, 1.5, 4.0):
        table = mds._table_weights(temperature)
        assert table is mds._table_weights(temperature)
        assert np.array_equal(table, ds.weight_table(temperature).reshape(-1).numpy().astype(np.int64))
        assert not table.flags.writeable


def test_draft_law_with_an_explicit_table_equals_the_cached_one():
    policy = POLICIES[0]
    for row in _drafter_rows(range(10)):
        a = mds.draft_law(row, policy)
        b = mds.draft_law(row, policy, table=ds.weight_table(policy.temperature))
        assert torch.equal(a.tokens, b.tokens) and torch.equal(a.counts, b.counts) and torch.equal(a.starts, b.starts)
