# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The PLE group norms scale each residual branch by its own gamma row, on the device's post-all-gather semantics.

``ttnn.rms_norm_post_all_gather`` broadcasts row 0 of a TILE gamma over every row of its tile (the kernel's
``BroadcastDim::Row``), so the ``[1,1,4,W]`` per-branch PLE norm weights passed as ``weight=`` scale all four branches
with branch 0's gamma; on hardware that made the TP2 PLE delta 52 % off the oracle (lab note ``q38fn numerics``).
The shared torch fake applies the weight's rows per row, which hides the broadcast: here the fake op broadcasts row 0
as the device does, and the PLE chain (1-row decode and the rows form of the prefill chunks / slab blocks) must match
the per-branch math (the shared fake's). TP4 keeps the broadcast (its fused ``ple`` kernel is bitwise with the chain)
pending a decision: the gate is checked there instead.
"""

from __future__ import annotations

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.tests.helpers.torch_ttnn import (
    FakeTensor,
    cat_shards,
    make_ple_module,
    residual_rows,
    seed_ple_state,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import ple as ple_module
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import CHUNK_ROWS, TP_SIZE

TOKENS = (151644, 872, 198, 17, 9707, 11)


def _row_zero_gamma(post_all_gather):
    """The device's post-all-gather op: a TILE gamma's row 0 scales every row."""

    def op(tensor, gathered, *, epsilon, weight=None, **kwargs):
        if weight is not None:
            rows = [w[..., :1, :].expand_as(w).clone() for w in weight.torch_shards()]
            weight = FakeTensor(rows, weight.dtype, weight.layout, 3)
        return post_all_gather(tensor, gathered, epsilon=epsilon, weight=weight, **kwargs)

    return op


def _decode_deltas(module) -> list[torch.Tensor]:
    torch.manual_seed(31)
    residual = torch.randn(len(TOKENS), 4, 2560).to(torch.bfloat16)
    state = seed_ple_state(module)
    deltas = []
    for row, token in enumerate(TOKENS):
        prepared = module.prepare_decode_input(torch.tensor([[token]], dtype=torch.long), state)
        result = module.forward_prepared(residual_rows(residual[row : row + 1]), prepared, state)
        deltas.append(cat_shards(result.residual_delta, 3).float())
    return deltas


def _rows_delta(module) -> torch.Tensor:
    torch.manual_seed(32)
    residual = torch.randn(CHUNK_ROWS, 4, 2560).to(torch.bfloat16)
    tokens = tuple(int(v) for v in torch.randint(0, 200_000, (CHUNK_ROWS,)))
    rows_state = module.allocate_rows_state(CHUNK_ROWS)
    rows_state.load_from_state(seed_ple_state(module))
    prepared = module.prepare_rows_input(tokens, rows_state)
    return cat_shards(module.forward_prepared_rows(residual_rows(residual), prepared, rows_state).residual_delta, 3)


def _relative(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float((actual.float() - expected.float()).norm() / expected.float().norm())


def test_ple_per_branch_gamma_gate_no_device():
    assert ple_module.PER_BRANCH_NORM_GAMMA == (TP_SIZE != 4)


@pytest.mark.skipif(TP_SIZE == 4, reason="TP4 keeps the row broadcast (fused ple kernel) pending a decision")
def test_ple_norms_apply_each_branch_gamma_on_device_semantics_no_device(rows_fake, monkeypatch):
    module = make_ple_module()
    expected_decode = _decode_deltas(module)  # the shared fake: per-row gamma (the intended math)
    expected_rows = _rows_delta(module)
    device_op = _row_zero_gamma(rows_fake.ttnn.rms_norm_post_all_gather)
    monkeypatch.setattr(rows_fake.ttnn, "rms_norm_post_all_gather", device_op)
    actual_decode = _decode_deltas(module)
    actual_rows = _rows_delta(module)
    for position, (actual, expected) in enumerate(zip(actual_decode, expected_decode)):
        assert _relative(actual, expected) < 2e-2, f"decode position {position}: {_relative(actual, expected):.3f}"
    assert _relative(actual_rows, expected_rows) < 2e-2, f"rows: {_relative(actual_rows, expected_rows):.3f}"


@pytest.mark.skipif(TP_SIZE == 4, reason="TP4 keeps the row broadcast (fused ple kernel) pending a decision")
def test_ple_row_zero_gamma_would_be_visible_no_device(rows_fake, monkeypatch):
    """The check above has teeth: with the per-branch gate off, the device semantics move the delta far."""

    module = make_ple_module()
    expected = _decode_deltas(module)
    monkeypatch.setattr(
        rows_fake.ttnn, "rms_norm_post_all_gather", _row_zero_gamma(rows_fake.ttnn.rms_norm_post_all_gather)
    )
    monkeypatch.setattr(ple_module, "PER_BRANCH_NORM_GAMMA", False)
    broadcast = _decode_deltas(module)
    assert max(_relative(a, e) for a, e in zip(broadcast, expected)) > 0.1
