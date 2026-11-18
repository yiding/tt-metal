# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The PLE group norms scale each residual branch by its own gamma row, on the device's post-all-gather semantics.

``ttnn.rms_norm_post_all_gather`` broadcasts row 0 of a TILE gamma over every row of its tile (the kernel's
``BroadcastDim::Row``), so the ``[1,1,4,W]`` per-branch PLE norm weights passed as ``weight=`` scale all four branches
with branch 0's gamma; on hardware that made the TP2 PLE delta 52 % off the oracle (lab note ``q38fn numerics``).
The shared torch fake (``helpers/torch_ttnn.py`` ``_gamma_row``) now has the device's semantics, so the PLE chain on
the fake (1-row decode and the rows form of the prefill chunks / slab blocks) is checked against the oracle
(``tt/ple.py``) on the residual *delta*, tight enough to see a wrong branch gamma; with the pre-fix chain
(``PER_BRANCH_NORM_GAMMA`` off) the same check fails. TP4 keeps the broadcast (its fused ``ple`` kernel is bitwise
with the chain) pending a decision: there the oracle check is a strict xfail.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.tests.helpers.torch_ttnn import (
    cat_shards,
    make_ple_module,
    ple_source_weights,
    residual_rows,
)
from models.demos.blackhole.qwen38_flash_next.tt.ple import Qwen38PLE, Qwen38PLEState
from models.demos.blackhole.qwen38_flash_next.ttnn import ple as ple_module
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import CHUNK_ROWS, TP_SIZE

TOKENS = (151644, 872, 198, 17, 9707, 11)
# The fake chain (bf16 at the op boundaries) vs the oracle on the delta: <= 0.6 % per position (decode and rows); branch
# 0's gamma on every branch is 9-19 % with these synthetic gammas (1 + 0.1 N(0,1)) and 52 % with the checkpoint's.
DELTA_BOUND = 1.5e-2
TP4_BROADCAST = pytest.mark.xfail(
    TP_SIZE == 4, strict=True, reason="TP4 keeps the row-0 gamma broadcast (fused ple kernel) pending a decision"
)


def _oracle(module, source) -> Qwen38PLE:
    """``tt/ple.py``'s equations on the same weights and the same n-gram rows as the device module."""

    oracle = object.__new__(Qwen38PLE)
    oracle.weights = source
    oracle.embedding = SimpleNamespace(lookup=module.host_embedding.lookup, config=SimpleNamespace(ngram_size=3))
    return oracle


def _oracle_deltas(oracle: Qwen38PLE, residual: torch.Tensor, tokens) -> list[torch.Tensor]:
    """One position at a time from the zero state, the state carried (``[1, 4, 2560]`` fp32 per token)."""

    state: Qwen38PLEState | None = None
    deltas = []
    for row, token in enumerate(tokens):
        hidden = residual[row].reshape(1, 1, 4 * 2560)
        output, state = oracle.forward(hidden, torch.tensor([[int(token)]], dtype=torch.long), state)
        deltas.append(output.float().reshape(1, 4, 2560))
    return deltas


def _decode_deltas(module, residual: torch.Tensor) -> list[torch.Tensor]:
    state = module.allocate_state()
    deltas = []
    for row, token in enumerate(TOKENS):
        prepared = module.prepare_decode_input(torch.tensor([[token]], dtype=torch.long), state)
        result = module.forward_prepared(residual_rows(residual[row : row + 1]), prepared, state)
        deltas.append(cat_shards(result.residual_delta, 3).float().reshape(1, 4, 2560))
    return deltas


def _rows_delta(module, residual: torch.Tensor, tokens) -> torch.Tensor:
    rows_state = module.allocate_rows_state(len(tokens))
    prepared = module.prepare_rows_input(tokens, rows_state)
    delta = module.forward_prepared_rows(residual_rows(residual), prepared, rows_state).residual_delta
    return cat_shards(delta, 3).float().reshape(len(tokens), 4, 2560)


def _relative(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float((actual.float() - expected.float()).norm() / expected.float().norm())


def _decode_errors() -> list[float]:
    source = ple_source_weights()
    module = make_ple_module(source)
    torch.manual_seed(31)
    residual = torch.randn(len(TOKENS), 4, 2560).to(torch.bfloat16)
    expected = _oracle_deltas(_oracle(module, source), residual, TOKENS)
    return [_relative(a, e) for a, e in zip(_decode_deltas(module, residual), expected)]


def test_ple_per_branch_gamma_gate_no_device():
    assert ple_module.PER_BRANCH_NORM_GAMMA == (TP_SIZE != 4)


@TP4_BROADCAST
def test_ple_decode_delta_matches_the_oracle_per_branch_no_device(rows_fake):
    errors = _decode_errors()
    assert max(errors) < DELTA_BOUND, f"decode delta vs the oracle per position: {[f'{e:.4f}' for e in errors]}"


@TP4_BROADCAST
def test_ple_rows_delta_matches_the_oracle_per_branch_no_device(rows_fake):
    source = ple_source_weights()
    module = make_ple_module(source)
    torch.manual_seed(32)
    residual = torch.randn(CHUNK_ROWS, 4, 2560).to(torch.bfloat16)
    tokens = tuple(int(v) for v in torch.randint(0, 200_000, (CHUNK_ROWS,)))
    expected = torch.cat(_oracle_deltas(_oracle(module, source), residual, tokens))
    actual = _rows_delta(module, residual, tokens)
    errors = [_relative(a, e) for a, e in zip(actual, expected)]
    assert max(errors) < DELTA_BOUND, f"rows delta vs the oracle, worst row {max(errors):.4f}"


@pytest.mark.skipif(TP_SIZE == 4, reason="TP4's chain is the broadcast form already (the xfails above)")
def test_ple_row_zero_gamma_would_be_visible_no_device(rows_fake, monkeypatch):
    """The oracle check has teeth: the pre-fix chain (the ``[1,1,4,W]`` gamma passed as ``weight=``) fails it on the
    shared fake, which the fake's former per-row weight hid."""

    monkeypatch.setattr(ple_module, "PER_BRANCH_NORM_GAMMA", False)
    errors = _decode_errors()
    assert min(errors) > 4 * DELTA_BOUND, f"broadcast gamma vs the oracle: {[f'{e:.3f}' for e in errors]}"
