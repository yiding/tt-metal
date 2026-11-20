# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of the hybrid residency map (ttnn/hybrid.py): the override grammar, the budget arithmetic, the
CPU callable's 32-row blocks."""

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.ttnn import hybrid


def test_override_grammar() -> None:
    assert hybrid.parse_resident_override(None) is None
    assert hybrid.parse_resident_override("  ") is None
    assert hybrid.parse_resident_override("none") == ()
    assert hybrid.parse_resident_override("all") == tuple(range(48))
    assert hybrid.parse_resident_override("3") == (0, 1, 2)
    assert hybrid.parse_resident_override("0-2,10, 5") == (0, 1, 2, 5, 10)
    for bad in ("49", "47-48", "-1"):
        with pytest.raises(ValueError):
            hybrid.parse_resident_override(bad)


@pytest.mark.parametrize("tp,layer_bytes", [(1, 1_415_577_600), (2, 707_788_800), (4, 353_894_400)])
def test_layer_bytes(tp: int, layer_bytes: int) -> None:
    assert hybrid.expert_layer_bytes_per_device(tp) == layer_bytes


def test_budget_plan_keeps_workspace_and_two_streaming_slots() -> None:
    layer = hybrid.expert_layer_bytes_per_device(2)
    workspace = 2 << 30
    free = workspace + 2 * layer + 10 * layer + layer // 2
    plan = hybrid.plan_residency(free_bytes_per_device=free, workspace_bytes_per_device=workspace, tp_size=2)
    assert plan.resident == tuple(range(10)) and plan.offloaded == tuple(range(10, 48))
    assert plan.streaming_slot_bytes_per_device == 2 * layer and plan.source == "budget"
    # state still to allocate comes off the top
    plan = hybrid.plan_residency(
        free_bytes_per_device=free, unallocated_state_bytes_per_device=layer, workspace_bytes_per_device=workspace,
        tp_size=2,
    )
    assert len(plan.resident) == 9
    # an override may use the streaming slots' room, never the workspace's
    plan = hybrid.plan_residency(
        free_bytes_per_device=free, workspace_bytes_per_device=workspace, override=tuple(range(12)),
        override_source="12", tp_size=2,
    )
    assert plan.resident == tuple(range(12)) and plan.budget_layers == 10
    with pytest.raises(RuntimeError):
        hybrid.plan_residency(
            free_bytes_per_device=free, workspace_bytes_per_device=workspace, override=tuple(range(13)),
            override_source="13", tp_size=2,
        )
    nothing = hybrid.plan_residency(free_bytes_per_device=workspace, workspace_bytes_per_device=workspace, tp_size=1)
    assert nothing.resident == () and len(nothing.offloaded) == 48


class _FakeCPU:
    def __init__(self) -> None:
        self.rows: list[int] = []

    def routed(self, layer, hidden, indices, scores, out=None):
        assert hidden.shape[0] <= hybrid.CPU_MAX_ROWS
        self.rows.append(int(hidden.shape[0]))
        result = hidden.float() * float(layer)
        if out is not None:
            out.copy_(result)
            return out
        return result


def test_cpu_callable_splits_rows_into_blocks_of_128() -> None:
    """The 128-row prefill chunk is one CPU kernel call (U12); longer inputs split into 128-row blocks."""

    assert hybrid.CPU_MAX_ROWS == 128
    cpu = _FakeCPU()
    routed = hybrid.Qwen38HybridRoutedCPU(cpu)
    hidden = torch.randn(300, 2560, dtype=torch.bfloat16)
    indices = torch.zeros(300, 10, dtype=torch.int64)
    scores = torch.ones(300, 10, dtype=torch.bfloat16)
    out = routed(3, hidden, indices, scores)
    assert cpu.rows == [128, 128, 44]
    assert torch.equal(out, hidden.float() * 3)
    routed(3, hidden[:128], indices[:128], scores[:128])
    assert cpu.rows[-1] == 128
    routed(5, hidden[:7], indices[:7], scores[:7])
    assert cpu.rows[-1] == 7
    assert routed.counters.calls == 3 and routed.counters.rows == 435 and set(routed.counters.per_layer_ns) == {3, 5}
