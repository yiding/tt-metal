# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D37 item 2 without a device: the sampler's greedy id from the candidate row.

The split traces' draws used to read a greedy tile from the greedy chain (per shard argmax with the lowest id, the
shards' maxima widened to fp32, owner d lowered by d * 2**-16, the first maximum in owner order, the owner's id
rebased). ``sampler_tail``'s ``greedy_from_row`` form takes the same id from the canonical candidate row: each shard's
lane 0 is its local argmax. Here the host model of that form (``greedy_from_row_reference``) is checked against a
host model of the chain over planted ties (inside a shard and across shards), signed zeros, tiny values where the
tie-break subtract rounds, all-negative rows and constants; and the split's switch resolution.
"""

from __future__ import annotations

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import registry
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import sampler_tail

K = 32
SHARDS = sampler_tail.LANES // K


def _chain_greedy(logits: torch.Tensor, width: int) -> int:
    """The greedy chain on bf16 ``[SHARDS * width]`` logits: per shard ttnn.argmax (first maximum, -0.0 == +0.0) and
    its value; ranked = fp32(value) - d * 2**-16 (fp32 RNE); the first maximum owner; id + d * width."""

    best_owner, best = 0, None
    ids = []
    for d in range(SHARDS):
        shard = logits[d * width : (d + 1) * width].float()
        local = int(torch.nonzero(shard == shard.max())[0])  # float compare: -0.0 == +0.0, the first index
        ids.append(local)
        ranked = shard[local] - torch.tensor(d * 2.0**-16, dtype=torch.float32)
        if best is None or bool(ranked > best):
            best, best_owner = ranked, d
    return ids[best_owner] + best_owner * width


def _candidate_row(logits: torch.Tensor, width: int) -> torch.Tensor:
    """The canonical candidate row (greedy_tail rows_scan + rows_merge, then the gather): per shard the top 32 by
    (value desc, id asc) with -0.0 as +0.0, [values | global ids]."""

    row = torch.zeros(SHARDS * 2 * K, dtype=torch.float32)
    for d in range(SHARDS):
        values = logits[d * width : (d + 1) * width].float()
        values = torch.where(values == 0, torch.zeros_like(values), values)
        order = torch.sort(-values, stable=True).indices[:K]
        row[d * 2 * K : d * 2 * K + K] = values[order]
        row[d * 2 * K + K : (d + 1) * 2 * K] = (order + d * width).float()
    return row


def _cases(width: int) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(37)
    n = SHARDS * width
    cases = []
    for _ in range(40):
        cases.append((torch.randn(n, generator=g) * 4).to(torch.bfloat16))
    # a tie at the maximum across every shard (the lowest owner wins) and inside one shard (the lowest id)
    tie = (torch.randn(n, generator=g)).to(torch.bfloat16)
    for d in range(SHARDS):
        tie[d * width + (7 * d + 3) % width] = 9.0
        tie[d * width + (11 * d + 5) % width] = 9.0
    cases.append(tie)
    # the maximum only in the last shard, twice
    last = (torch.randn(n, generator=g) - 5).to(torch.bfloat16)
    last[-3], last[-9] = 2.5, 2.5
    cases.append(last)
    # signed zeros as the maximum: all values <= 0 with -0.0 before +0.0 in the shards
    zeros = -(torch.rand(n, generator=g) + 0.1).to(torch.bfloat16)
    for d in range(SHARDS):
        zeros[d * width + 1] = -0.0
        zeros[d * width + 4] = 0.0
    cases.append(zeros)
    # tiny values: the tie-break subtract rounds (d * 2**-16 against values near 2**-16), across shard pairs
    for scale in (2.0**-15, 2.0**-16, 2.0**-17, 2.0**-20, 2.0**-24):
        tiny = torch.full((n,), -1.0).to(torch.bfloat16)
        for d in range(SHARDS):
            tiny[d * width + d] = torch.tensor(scale * (1 + d / 8.0)).to(torch.bfloat16)
        cases.append(tiny)
        flip = torch.full((n,), -1.0).to(torch.bfloat16)
        for d in range(SHARDS):
            flip[d * width + 2] = torch.tensor(scale * (SHARDS - d)).to(torch.bfloat16)
        cases.append(flip)
    # all negative, constant
    cases.append(-(torch.rand(n, generator=g) * 3 + 1).to(torch.bfloat16))
    cases.append(torch.full((n,), 1.25).to(torch.bfloat16))
    return cases


@pytest.mark.parametrize("width", [64, 300])
def test_no_device_reference_is_the_greedy_chain(width: int) -> None:
    cases = _cases(width)
    rows = torch.stack([_candidate_row(case, width) for case in cases])
    ids = sampler_tail.greedy_from_row_reference(rows)
    for r, case in enumerate(cases):
        assert int(ids[r]) == _chain_greedy(case, width), f"case {r}"


def test_no_device_switch_is_registered_bitwise_default_on() -> None:
    name = sampler_tail.GREEDY_FROM_ROW
    assert name == "sampler_greedy_from_row"
    assert registry.kernel(name).tolerance == registry.BITWISE
    for tp in ("1", "2", "4"):
        assert registry.enabled(name, {"QWEN38_TP": tp})
        assert not registry.enabled(name, {"QWEN38_TP": tp, "QWEN38_FUSED_OFF": name})
        assert not registry.enabled(name, {"QWEN38_TP": tp, "QWEN38_FUSED_OFF": "all"})


def test_no_device_split_resolution(monkeypatch) -> None:
    sampler = object()
    on = {"QWEN38_TP": "2"}
    off = {"QWEN38_TP": "2", "QWEN38_FUSED_OFF": sampler_tail.GREEDY_FROM_ROW}
    assert mtp_v2.greedy_from_row_resolved(draft_sampler=sampler, fused_candidates=True, environ=on) is True
    assert mtp_v2.greedy_from_row_resolved(draft_sampler=sampler, fused_candidates=True, environ=off) is False
    # the topk chain's rows are not canonical inside a tie group; no sampler, no draws
    assert mtp_v2.greedy_from_row_resolved(draft_sampler=sampler, fused_candidates=False, environ=on) is False
    assert mtp_v2.greedy_from_row_resolved(draft_sampler=None, fused_candidates=True, environ=on) is False
    field = mtp_v2.Qwen38TTNNVerifySplit.__dataclass_fields__["greedy_from_row"]
    assert field.default is False
