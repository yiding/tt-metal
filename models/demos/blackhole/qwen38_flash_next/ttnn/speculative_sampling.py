# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Exact speculative sampling over the MTP verify rows: argmax drafts, point-mass acceptance.

Row j's target distribution ``p_j`` accepts the draft ``d_{j+1}`` iff ``u_j < p_j(d_{j+1})``. The first rejection
emits ``x ~ p_j`` with ``d_{j+1}`` removed and renormalised; full acceptance emits ``x ~ p_k``. The emitted stream
therefore has plain sampling's distribution (for any drafts drawn independently of the ``u``). ``uniform`` is consumed
in the order ``u_0, u_1, ..., v``.

D21 (:func:`accept_speculative`): drafts sampled from the drafter's ``q_j`` take the standard speculative sampling
(Leviathan et al. / Chen et al.): accept ``d_{j+1}`` iff ``u_j < min(1, p_j(d_{j+1}) / q_j(d_{j+1}))``; the first
rejection emits ``x ~ norm(max(0, p_j - q_j))`` (which never holds the rejected draft); full acceptance ``x ~ p_k``.
Exact when each ``q_j`` is the distribution ``d_{j+1}`` was drawn from. Same draw order.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from models.demos.blackhole.qwen38_flash_next.ttnn.sampling import Qwen38RowDistribution


@dataclass(frozen=True)
class Qwen38SpeculativeAcceptance:
    """One pass's verdict: accepted draft count, emitted token, per-row acceptance probabilities and draws used."""

    accepted: int
    token: int
    acceptance_probabilities: tuple[float, ...]
    draws: int
    resampled: bool

    def __post_init__(self) -> None:
        drawn = len(self.acceptance_probabilities)
        if self.accepted < 0 or drawn not in (self.accepted, self.accepted + 1):
            raise ValueError(f"{self.accepted} accepted drafts with {drawn} acceptance probabilities")
        if self.draws != (self.accepted + 2 if self.resampled else self.accepted + 1):
            raise ValueError(f"{self.draws} draws for {self.accepted} accepted drafts (resampled {self.resampled})")


def accept_point_mass(
    distribution: Callable[[int], Qwen38RowDistribution],
    drafts: Sequence[int],
    uniform: Callable[[], float],
) -> Qwen38SpeculativeAcceptance:
    """Point-mass acceptance over a pass's rows; ``distribution(j)`` is built lazily, up to the first rejection."""

    drafts = [int(draft) for draft in drafts]
    if not drafts:
        raise ValueError("a pass proposes at least one draft")
    probabilities: list[float] = []
    for row, draft in enumerate(drafts):
        target = distribution(row)
        probability = target.probability(draft)
        probabilities.append(probability)
        if float(uniform()) < probability:
            continue
        token = target.without(draft).draw(float(uniform()))
        return Qwen38SpeculativeAcceptance(row, token, tuple(probabilities), row + 2, True)
    token = distribution(len(drafts)).draw(float(uniform()))
    return Qwen38SpeculativeAcceptance(len(drafts), token, tuple(probabilities), len(drafts) + 1, False)


def residual_distribution(target: Qwen38RowDistribution, draft: Qwen38RowDistribution) -> Qwen38RowDistribution | None:
    """``norm(max(0, p - q))`` in fp64 over ``p``'s tokens, or None when it has no mass."""

    p = target.probabilities.to(torch.float64)
    q_of = dict(zip(draft.tokens.tolist(), draft.probabilities.to(torch.float64).tolist()))
    q = torch.tensor([q_of.get(int(token), 0.0) for token in target.tokens.tolist()], dtype=torch.float64)
    residual = torch.clamp(p - q, min=0.0)
    total = float(residual.sum())
    if not total > 0:
        return None
    return Qwen38RowDistribution(target.tokens, residual / total, False)


def accept_speculative(
    distribution: Callable[[int], Qwen38RowDistribution],
    drafts: Sequence[int],
    draft_distributions: Sequence[Qwen38RowDistribution],
    uniform: Callable[[], float],
) -> Qwen38SpeculativeAcceptance:
    """Speculative-sampling acceptance over a pass's rows; ``draft_distributions[j]`` is ``q_j``, the law draft
    ``j + 1`` was drawn from. ``acceptance_probabilities`` holds the ratios ``min(1, p_j / q_j)``."""

    drafts = [int(draft) for draft in drafts]
    if not drafts:
        raise ValueError("a pass proposes at least one draft")
    if len(draft_distributions) != len(drafts):
        raise ValueError(f"{len(draft_distributions)} draft distributions for {len(drafts)} drafts")
    ratios: list[float] = []
    for row, draft in enumerate(drafts):
        target = distribution(row)
        p_d = float(target.probability(draft))
        q_d = float(draft_distributions[row].probability(draft))
        ratio = 0.0 if q_d <= 0 else min(1.0, p_d / q_d)
        ratios.append(ratio)
        if float(uniform()) < ratio:
            continue
        residual = residual_distribution(target, draft_distributions[row]) if q_d > 0 else None
        if residual is None or float(residual.probability(draft)) > 0:
            # q_d = 0 (a draft its law cannot draw) or no residual mass (fp rounding of p): the point-mass correction
            residual = target.without(draft)
        token = residual.draw(float(uniform()))
        return Qwen38SpeculativeAcceptance(row, token, tuple(ratios), row + 2, True)
    token = distribution(len(drafts)).draw(float(uniform()))
    return Qwen38SpeculativeAcceptance(len(drafts), token, tuple(ratios), len(drafts) + 1, False)


__all__ = ["Qwen38SpeculativeAcceptance", "accept_point_mass", "accept_speculative", "residual_distribution"]
