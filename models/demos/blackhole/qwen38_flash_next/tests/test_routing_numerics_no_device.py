# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The routing-decision study (``tools/qwen38_routing_numerics.py``) splits a device run's expert-set changes into
the router's own rounding (direct: the exact router on the run's own MoE input) and the earlier layers' drift
(propagated: the exact router on the run's input against the reference on its own). Synthetic routings with a known
swap must land in the right component with the right margin and weight."""

from __future__ import annotations

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.tools import qwen38_routing_numerics as study_module

HIDDEN, EXPERTS, POSITIONS = 16, 32, 3


def _route(hidden: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logits = hidden @ weight.T
    probs = torch.softmax(logits, dim=-1)
    top = torch.topk(probs, study_module.TOP_K, dim=-1)
    return logits, top.indices, top.values / top.values.sum(-1, keepdim=True)


def _capture(hidden: list[torch.Tensor], weights: list[torch.Tensor], positions: list[int], swap=None):
    """A routing capture of every layer; ``swap`` = (layer, row): there the 10th expert is replaced by the 11th."""

    tensors = {}
    for layer, weight in enumerate(weights):
        logits, idx, scores = _route(hidden[layer], weight)
        if swap is not None and swap[0] == layer:
            row = swap[1]
            ranked = torch.argsort(logits[row], descending=True)
            idx = idx.clone()
            idx[row, study_module.TOP_K - 1] = ranked[study_module.TOP_K]
        tensors[f"{layer}.mlp_in"] = hidden[layer]
        tensors[f"{layer}.router_logits"] = logits
        tensors[f"{layer}.router_idx"] = idx
        tensors[f"{layer}.router_scores"] = scores
    return positions, tensors


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setattr(study_module, "LAYERS", 4)
    monkeypatch.setattr(study_module, "DEPTH_BINS", ((0, 2), (2, 4)))
    generator = torch.Generator().manual_seed(0)
    weights = [torch.randn(EXPERTS, HIDDEN, generator=generator) for _ in range(4)]
    hidden = [torch.randn(POSITIONS, HIDDEN, generator=generator) for _ in range(4)]
    return weights, hidden


def test_identical_routing_no_device(setup):
    weights, hidden = setup
    study = study_module.RoutingStudy(weights)
    capture = _capture(hidden, weights, [5, 6, 7])
    study.add_sequence("same", capture, capture, run_logits=None, ref_logits=None)
    report = study.report()
    for part in ("total", "direct", "propagated"):
        assert report[part]["pairs"] == 4 * POSITIONS
        assert report[part]["fraction_differing"] == 0
    assert report["drift"]["positions_input_rel_max_above"]["0.15"] == 0


def test_direct_swap_no_device(setup):
    """The run's router picks the 11th expert on the reference's own input: a direct change, nothing propagated."""

    weights, hidden = setup
    study = study_module.RoutingStudy(weights)
    reference = _capture(hidden, weights, [5, 6, 7])
    run = _capture(hidden, weights, [5, 6, 7], swap=(2, 1))
    study.add_sequence("direct", run, reference, run_logits=None, ref_logits=None)
    report = study.report()
    assert report["total"]["experts_differing"] == {1: 1}
    assert report["direct"]["experts_differing"] == {1: 1}
    assert report["propagated"]["fraction_differing"] == 0
    assert report["total"]["by_layer"][2] == pytest.approx(1 / POSITIONS)
    logits = hidden[2][1] @ weights[2].T
    ranked = torch.sort(logits, descending=True).values
    gap = float(ranked[study_module.TOP_K - 1] - ranked[study_module.TOP_K])
    assert report["total"]["margin"]["max"] == pytest.approx(gap, rel=1e-5)
    assert report["total"]["taken_rank"]["11"] == 1.0
    _, _, scores = _route(hidden[2], weights[2])
    assert report["total"]["mass_lost"]["max"] == pytest.approx(float(scores[1, study_module.TOP_K - 1]), rel=1e-5)


def test_propagated_change_no_device(setup):
    """The run's MoE input drifted at one layer and its router is exact on it: a propagated change, nothing direct."""

    weights, hidden = setup
    study = study_module.RoutingStudy(weights)
    reference = _capture(hidden, weights, [5, 6, 7])
    drifted = [h.clone() for h in hidden]
    drifted[3] = drifted[3] + 3.0 * torch.randn(POSITIONS, HIDDEN, generator=torch.Generator().manual_seed(1))
    run = _capture(drifted, weights, [5, 6, 7])
    study.add_sequence("propagated", run, reference, run_logits=None, ref_logits=None)
    report = study.report()
    assert report["direct"]["fraction_differing"] == 0
    assert report["propagated"]["fraction_differing"] == report["total"]["fraction_differing"] > 0
    assert report["total"]["by_layer"][:3] == [0, 0, 0]
    assert report["drift"]["positions_input_rel_max_above"]["0.5"] == 1.0  # every position's layer-3 input drifted
    assert report["drift"]["by_depth_median"][0] == 0


def test_positions_intersect_no_device(setup):
    """Device captures may hold extra rows (alignment steps before the prompt end): only common positions count."""

    weights, hidden = setup
    study = study_module.RoutingStudy(weights)
    reference = _capture([h[1:] for h in hidden], weights, [6, 7])
    run = _capture(hidden, weights, [5, 6, 7])
    study.add_sequence("extra", run, reference, run_logits=None, ref_logits=None)
    assert study.report()["total"]["pairs"] == 4 * 2
