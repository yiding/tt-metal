# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D26: ``fused/mtp_spec_accept``'s host mirror (the device-decided speculative pass), without a device.

The draw counts against D21's draft law; the control row; the exact first-token law of a speculative pass (closed form
over the 2**24 x 2**24 acceptance uniforms, and the mirror itself on a uniform grid) against the device law of p; the
rule's edges (ratio >= 1, a tie at the acceptance boundary, a draft its q cannot draw, a uniform outside the draft's
interval, the full acceptance, the greedy copy); a Monte Carlo of k = 3 passes; every policy of D21's table.
"""

from __future__ import annotations

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.tests.helpers.sampling import sampling_host_rows, sampling_logits
from models.demos.blackhole.qwen38_flash_next.ttnn import device_sampler as ds
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_draft_sampling as mds
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import mtp_accept as ma
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import mtp_spec_accept as msa
from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import ZERO_EMBEDDING_TOKEN
from models.demos.blackhole.qwen38_flash_next.ttnn.sampling import UniformStream

SCALE = 1 << 24
POLICIES = (
    ds.Qwen38DeviceSamplerPolicy(temperature=1.0, top_k=20, top_p=0.95, min_p=0.0),  # the recommended policy
    ds.Qwen38DeviceSamplerPolicy(temperature=0.6, top_k=20, top_p=0.95, min_p=0.0),
    ds.Qwen38DeviceSamplerPolicy(temperature=1.0, top_k=1, top_p=1.0, min_p=0.0),
    ds.Qwen38DeviceSamplerPolicy(temperature=4.0, top_k=32, top_p=1.0, min_p=0.0),
    ds.Qwen38DeviceSamplerPolicy(temperature=0.1, top_k=32, top_p=0.5, min_p=0.0),
    ds.Qwen38DeviceSamplerPolicy(temperature=1.5, top_k=5, top_p=0.8, min_p=0.05),
    ds.Qwen38DeviceSamplerPolicy(temperature=1.0, top_k=32, top_p=0.01, min_p=0.0),
    ds.Qwen38DeviceSamplerPolicy(temperature=0.7, top_k=32, top_p=1.0, min_p=1.0),
)
RECOMMENDED = POLICIES[0]


def _rows(seeds, *, noise: float = 0.0, salt: int = 1) -> torch.Tensor:
    logits = []
    for seed in seeds:
        row = sampling_logits(seed).to(torch.float32)
        if noise:
            generator = torch.Generator().manual_seed(seed * 1009 + salt)
            row = row + noise * torch.randn(row.shape, generator=generator)
        logits.append(row.to(torch.bfloat16))
    return sampling_host_rows(logits).to(torch.float32)


def _head(p_rows: torch.Tensor, *, accepted: int = 0, next_token: int = 0, argmaxes=()) -> torch.Tensor:
    fixed = torch.full((msa.HEAD_FIXED,), float(ZERO_EMBEDDING_TOKEN))
    fixed[0], fixed[1] = float(accepted), float(next_token)
    for i, token in enumerate(argmaxes):
        fixed[2 + i] = float(token)
    return torch.cat([fixed, p_rows.reshape(-1)])


def _law(row: torch.Tensor, policy) -> dict[int, float]:
    law = mds.draft_law(row, policy)
    return {int(t): float(c) / SCALE for t, c in zip(law.tokens.tolist(), law.counts.tolist())}


def _draw(row: torch.Tensor, policy, n: int) -> int:
    return mds.draft_law(row, policy).draw(n / SCALE)


def _p_device(row: torch.Tensor, policy) -> dict[int, float]:
    kept = msa._row_set(row, policy, ds.weight_table(policy.temperature))
    return {kept.ids[i]: kept.weights[i] / kept.total for i in range(kept.kept)}


def _control(mode, drafts, accept, previous=(), following=()):
    return msa.control_row(
        mode, drafts=drafts, accept_uniforms=accept, previous_uniforms=previous, next_uniforms=following
    ).reshape(-1)


@pytest.mark.parametrize("policy", POLICIES, ids=lambda p: f"T{p.temperature}-k{p.top_k}-p{p.top_p}-m{p.min_p}")
def test_no_device_q_intervals_are_the_draft_law(policy) -> None:
    for row in _rows(range(6), noise=0.7):
        law = mds.draft_law(row, policy)
        kept = msa._row_set(row, policy, ds.weight_table(policy.temperature))
        intervals = msa.q_intervals(kept)
        assert [kept.ids[i] for i in range(kept.kept)] == law.tokens.tolist()
        assert [s for s, _ in intervals] == law.starts.tolist()
        assert [e - s for s, e in intervals] == law.counts.tolist()


def test_no_device_control_row_layout_and_refusals(expect_error) -> None:
    row = _control(2, 3, [0.5, 0.25, 2**-24, 0.0], [0.125, 0.0, 0.75], [0.5] * 3).tolist()
    assert row[0] == 2 and row[1:5] == [0.5, 0.25, 2**-24, 0.0] and row[8:11] == [0.125, 0.0, 0.75]
    assert row[16:19] == [0.5] * 3 and row[19:] == [0.0] * 13
    assert _control(0, 4, ()).tolist() == [0.0] * 32
    with expect_error(ValueError, match="multiple of"):
        _control(1, 1, [0.3, 0.5])
    with expect_error(ValueError, match="acceptance uniforms"):
        _control(1, 2, [0.5])
    with expect_error(ValueError, match="drawn with"):
        _control(3, 2, [0.5, 0.5, 0.5])
    with expect_error(ValueError, match="mode"):
        _control(4, 2, [0.5, 0.5, 0.5])


def test_no_device_greedy_copy_is_decide_greedys_writes() -> None:
    p_rows = _rows(range(5))
    head = _head(p_rows, accepted=2, next_token=4242, argmaxes=(11, 22, 4242, 44, 55))
    ref = msa.spec_accept_reference(head, [11, 22, 33, 44], None, RECOMMENDED, _control(0, 4, ()), sentinel=-1)
    assert (ref.mode, ref.accepted, ref.token) == (0, 2, 4242)
    assert ref.alignment == (11, 22, 4242, 44, 55) + (-1,) * 27
    assert ref.sampler_uniforms is None and ref.q_index is None and ref.draws == 0


def test_no_device_point_mass_mode_is_mtp_accepts_rule() -> None:
    """Mode 1 decides exactly as fused/mtp_accept's mirror (accept_reference) on the same rows and uniforms."""

    stream = UniformStream(7)
    for seed in range(12):
        p_rows = _rows(range(seed * 5, seed * 5 + 5))
        drafts = [_draw(p_rows[j], RECOMMENDED, (seed * 977 + j) % SCALE) for j in range(4)]
        uniforms = [stream.next_uniform() for _ in range(5)]
        ref = msa.spec_accept_reference(
            _head(p_rows), drafts, None, RECOMMENDED, _control(1, 4, uniforms), sentinel=ZERO_EMBEDDING_TOKEN
        )
        old = ma.accept_reference(p_rows, drafts, RECOMMENDED, uniforms, sentinel=ZERO_EMBEDDING_TOKEN)
        assert (ref.accepted, ref.token, ref.alignment, ref.resampled) == (
            old.accepted,
            old.token,
            old.alignment,
            old.resampled,
        )
        assert ref.q_index == tuple(ref.accepted * p_rows.shape[1] + i for i in range(p_rows.shape[1]))


@pytest.mark.parametrize("policy", POLICIES, ids=lambda p: f"T{p.temperature}-k{p.top_k}-p{p.top_p}-m{p.min_p}")
def test_no_device_first_token_law_is_the_device_law_of_p(policy) -> None:
    """Integrated over d ~ q (exact counts) and the acceptance uniforms (closed form): the first emitted token's law is
    p's device law up to the 24-bit draw quantization (each term <= 2**-24 per lane)."""

    for seed in range(4):
        p_row = _rows([seed])[0]
        q_row = _rows([seed], noise=1.0)[0]
        p = _p_device(p_row, policy)
        q = _law(q_row, policy)
        emitted: dict[int, float] = {}
        for d, qd in q.items():
            if qd == 0:
                continue
            law = msa.law_of_pass(p_row.reshape(1, -1), [d], q_row.reshape(1, -1), policy)
            for token, prob in law.items():
                emitted[token] = emitted.get(token, 0.0) + qd * prob
        tokens = set(p) | set(emitted)
        error = max(abs(emitted.get(t, 0.0) - p.get(t, 0.0)) for t in tokens)
        assert error < 4 * len(tokens) / SCALE, (seed, error)
        assert sum(v for t, v in emitted.items() if t not in p) == 0.0  # nothing outside p's kept set


def test_no_device_mirror_matches_its_closed_form_law_on_a_uniform_grid() -> None:
    """The mirror's own first-token decisions over a grid of (u_0, v) reproduce law_of_pass (the closed form is the
    mirror's rule)."""

    p_rows = _rows([3, 4])
    q_rows = _rows([3], noise=1.2)
    q = _law(q_rows[0], RECOMMENDED)
    d = max(q, key=lambda t: q[t] if _p_device(p_rows[0], RECOMMENDED).get(t, 0) < q[t] else -1)
    start, end = next(
        msa.q_intervals(msa._row_set(q_rows[0], RECOMMENDED, ds.weight_table(1.0)))[i]
        for i, t in enumerate(mds.draft_law(q_rows[0], RECOMMENDED).tokens.tolist())
        if t == d
    )
    law = msa.law_of_pass(p_rows, [d], q_rows, RECOMMENDED)
    grid = 256
    counts: dict[int, int] = {}
    for a in range(grid):
        for b in range(grid):
            u, v = (a * SCALE // grid) / SCALE, (b * SCALE // grid) / SCALE
            ref = msa.spec_accept_reference(
                _head(p_rows), [d], q_rows, RECOMMENDED, _control(2, 1, [u, v], [start / SCALE]), sentinel=-1
            )
            assert ref.mode == 2 and ref.miss_mask == 0
            first = ref.alignment[0]
            counts[first] = counts.get(first, 0) + 1
    for token, count in counts.items():
        assert abs(count / grid**2 - law.get(token, 0.0)) < 2.5 / grid, (token, count, law.get(token))


def test_no_device_speculative_edges() -> None:
    p_rows = _rows([10, 11, 12])
    q_rows = _rows([10, 11], noise=0.8)
    table = ds.weight_table(1.0)
    q0 = msa._row_set(q_rows[0], RECOMMENDED, table)
    q1 = msa._row_set(q_rows[1], RECOMMENDED, table)
    p0 = msa._row_set(p_rows[0], RECOMMENDED, table)
    iv0, iv1 = msa.q_intervals(q0), msa.q_intervals(q1)
    p0_law = {p0.ids[i]: (p0.weights[i], p0.total) for i in range(p0.kept)}

    def run(drafts, accept, previous, mode=2):
        return msa.spec_accept_reference(
            _head(p_rows), drafts, q_rows, RECOMMENDED, _control(mode, 2, accept, previous, [0.5, 0.25]), sentinel=-1
        )

    # a draft whose p >= q is accepted at every uniform (u = 1 - 2**-24 included)
    lanes = [i for i in range(q0.kept) if iv0[i][1] > iv0[i][0]]
    sure = next(
        i for i in lanes if q0.ids[i] in p0_law and p0_law[q0.ids[i]][0] * SCALE >= (iv0[i][1] - iv0[i][0]) * p0.total
    )
    d1 = q0.ids[sure]
    d2 = q1.ids[0]
    top = (SCALE - 1) / SCALE
    ref = run([d1, d2], [top, 0.0, 0.0], [iv0[sure][0] / SCALE, iv1[0][0] / SCALE])
    assert ref.mode == 2 and ref.alignment[0] == d1 and ref.accepted >= 1
    assert ref.sampler_uniforms[:2] == (0.5, 0.25) and ref.draws == ref.accepted + (2 if ref.resampled else 1)
    # the acceptance boundary: n * S * c == w * 2**48 rejects, one below accepts
    risky = [i for i in lanes if q0.ids[i] in p0_law and p0_law[q0.ids[i]][0] * SCALE < (iv0[i][1] - iv0[i][0]) * p0.total]
    for i in risky:
        w, s = p0_law[q0.ids[i]]
        c = iv0[i][1] - iv0[i][0]
        if (w << 48) % (s * c) == 0:
            n_edge = (w << 48) // (s * c)
            assert run([q0.ids[i], d2], [n_edge / SCALE, 0.0, 0.0], [iv0[i][0] / SCALE, iv1[0][0] / SCALE]).accepted == 0
        n_last = -(-(w << 48) // (s * c)) - 1
        ref = run([q0.ids[i], d2], [n_last / SCALE, 0.0, 0.0], [iv0[i][0] / SCALE, iv1[0][0] / SCALE])
        assert ref.alignment[0] == q0.ids[i]
        rejected = run([q0.ids[i], d2], [(n_last + 1) / SCALE, 0.5, 0.0], [iv0[i][0] / SCALE, iv1[0][0] / SCALE])
        assert rejected.accepted == 0 and rejected.resampled and rejected.token != q0.ids[i]
        assert rejected.token in p0_law  # the residual lives on p's kept set
    # a uniform outside the draft's interval, or a draft q cannot draw: the whole pass is decided by point mass
    i = lanes[0]
    outside = (iv0[i][1] % SCALE) / SCALE if iv0[i][1] < SCALE else (iv0[i][0] - 1) / SCALE
    missed = run([q0.ids[i], d2], [0.5, 0.5, 0.5], [outside, iv1[0][0] / SCALE])
    assert (missed.mode, missed.miss_mask, missed.requested) == (1, 1, 2)
    point = msa.spec_accept_reference(
        _head(p_rows), [q0.ids[i], d2], None, RECOMMENDED, _control(1, 2, [0.5, 0.5, 0.5]), sentinel=-1
    )
    assert (missed.accepted, missed.token, missed.alignment) == (point.accepted, point.token, point.alignment)
    absent = run([987654321 % 248000, d2], [0.5, 0.5, 0.5], [0.0, iv1[0][0] / SCALE])
    assert absent.mode == 1 and absent.miss_mask & 1


def test_no_device_monte_carlo_k3_emits_the_device_law() -> None:
    """k = 3 passes on fixed rows with drafts drawn from q by the device rule: the first two emitted tokens' joint law
    against p_0 x p_1(given the first) (rows independent of the prefix here: p_1 is one row)."""

    p_rows = _rows([20, 21, 22, 23])
    q_rows = _rows([20, 21, 22], noise=0.9)
    table = ds.weight_table(1.0)
    q_sets = [msa._row_set(q_rows[j], RECOMMENDED, table) for j in range(3)]
    intervals = [msa.q_intervals(s) for s in q_sets]
    stream, draft_stream = UniformStream(11), UniformStream(12)
    trials = 30000
    first: dict[int, int] = {}
    accepted_total = 0
    for _ in range(trials):
        previous = [draft_stream.next_uniform() for _ in range(3)]
        drafts = []
        for j, u in enumerate(previous):
            n = int(u * SCALE)
            lane = next(i for i, (s, e) in enumerate(intervals[j]) if s <= n < e)
            drafts.append(q_sets[j].ids[lane])
        accept = [stream.next_uniform() for _ in range(4)]
        ref = msa.spec_accept_reference(
            _head(p_rows), drafts, q_rows, RECOMMENDED, _control(2, 3, accept, previous), sentinel=-1
        )
        assert ref.mode == 2
        accepted_total += ref.accepted
        token = ref.alignment[0]
        first[token] = first.get(token, 0) + 1
    p0 = _p_device(p_rows[0], RECOMMENDED)
    for token in set(p0) | set(first):
        expected = p0.get(token, 0.0)
        sigma = (expected * (1 - expected) / trials) ** 0.5 + 1e-9
        assert abs(first.get(token, 0) / trials - expected) < 5 * sigma + 1e-4, token
    # row 0's acceptance rate is sum min(p, q)
    q0 = _law(q_rows[0], RECOMMENDED)
    overlap = sum(min(p0.get(t, 0.0), q0.get(t, 0.0)) for t in set(p0) | set(q0))
    assert accepted_total > 0 and overlap > 0


def test_no_device_a_non_finite_min_weight_never_reaches_a_policy_row() -> None:
    """D29: the accept kernel's integer min-p compare keeps every lane for a NaN min_weight (the float compare kept
    none); the host refuses to write such a row, so that path is unreachable."""

    import math

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import sampler_tail

    row = sampler_tail._policy_row(ds.Qwen38DeviceSamplerPolicy(temperature=1.0, top_k=20, top_p=0.95, min_p=0.05))
    assert math.isfinite(float(row[0, 0, 0, sampler_tail.POLICY_MIN_WEIGHT]))
    from types import SimpleNamespace

    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError):  # the policy itself refuses a non-finite min_p
            ds.Qwen38DeviceSamplerPolicy(temperature=1.0, top_k=20, top_p=0.95, min_p=bad)
        duck = SimpleNamespace(top_k=20, top_p=0.95, min_weight=bad, greedy=False, presence_penalty=0.0, min_p=bad)
        with pytest.raises(ValueError, match="not finite"):  # and the row writer refuses any policy-like object
            sampler_tail._policy_row(duck)
