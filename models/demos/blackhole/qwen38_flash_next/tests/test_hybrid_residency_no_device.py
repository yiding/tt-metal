# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of the hybrid residency map (ttnn/hybrid.py): the override grammar, the budget arithmetic, the
CPU callable's 32-row blocks."""

from types import SimpleNamespace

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


class _FakePackedCPU(_FakeCPU):
    """The fake CPU MoE with ``routed_packed``: unpacks with the model's function and calls ``routed``."""

    def __init__(self) -> None:
        super().__init__()
        self.packed_calls: list[int] = []

    def routed_packed(self, layer, bits, out):
        from models.demos.blackhole.qwen38_flash_next.ttnn.moe import unpack_host_routed_readback

        rows = bits.numel() // bits.shape[-1]
        self.packed_calls.append(rows)
        return self.routed(layer, *unpack_host_routed_readback(bits, rows), out=out)


def _fake_readback(rows: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(rows)
    bits = torch.zeros(1, 1, rows, 2592, dtype=torch.int16)
    bits[..., :2560] = torch.randn(rows, 2560, generator=generator).to(torch.bfloat16).view(torch.int16)
    bits[..., 2570:2580] = torch.randint(0, 512, (rows, 10), generator=generator).to(torch.int16)
    return bits


def test_packed_host_routed_uses_packed_or_unpacks() -> None:
    """D11: the replayer's no-unpack cut goes to the CPU MoE's ``routed_packed`` (timed in the counters); a routed
    callable without ``packed`` (a tool's wrapper, a torch fallback) gets the unpacked tensors instead."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.moe import unpack_host_routed_readback

    bits = _fake_readback(5)
    cpu = _FakePackedCPU()
    routed = hybrid.Qwen38HybridRoutedCPU(cpu)
    out = torch.empty(5, 2560)
    assert hybrid.packed_host_routed(routed, 7, bits, 5, out) is out
    assert cpu.packed_calls == [5] and cpu.rows == [5]
    assert routed.counters.calls == 1 and routed.counters.rows == 5 and set(routed.counters.per_layer_ns) == {7}
    hidden, indices, scores = unpack_host_routed_readback(bits, 5)
    assert torch.equal(out, hidden.float() * 7)
    assert torch.equal(hybrid.readback_expert_ids(bits, 5), indices)

    plain = []

    def fallback(layer, hidden, indices, scores, out=None):
        plain.append((layer, hidden.dtype, indices.dtype, scores.dtype))
        return out.copy_(hidden.float() * layer)

    out2 = torch.empty(5, 2560)
    assert torch.equal(hybrid.packed_host_routed(fallback, 7, bits, 5, out2), out)
    assert plain == [(7, torch.bfloat16, torch.int64, torch.bfloat16)]


def test_hybrid_host_routed_callable_looks_up_the_owner_routed() -> None:
    owner = object.__new__(hybrid.Qwen38HybridExperts)
    owner.routed = None
    callable_ = hybrid.Qwen38HybridHostRouted(owner)
    bits = _fake_readback(2)
    with pytest.raises(RuntimeError, match="no CPU MoE"):  # allow-pytest.raises: contract
        callable_.packed(3, bits, 2, torch.empty(2, 2560))
    cpu = _FakePackedCPU()
    owner.routed = hybrid.Qwen38HybridRoutedCPU(cpu)
    out = callable_.packed(3, bits, 2, torch.empty(2, 2560))
    assert cpu.packed_calls == [2]
    hidden = bits.reshape(2, 2592)[:, :2560].contiguous().view(torch.bfloat16)
    assert torch.equal(out, hidden.float() * 3)
    # __call__ goes through the owner's current routed (a tool may wrap it after the placement)
    seen = []
    owner.routed = lambda layer, hidden, indices, scores, out=None: seen.append(layer) or hidden.float()
    callable_(4, hidden, torch.zeros(2, 10, dtype=torch.int64), torch.ones(2, 10))
    assert seen == [4]


@pytest.mark.parametrize("defer_on", [True, False])
def test_hybrid_host_routed_defers_the_cache_bookkeeping(defer_on) -> None:
    """D43: with the replayer's ``defer`` attached (QWEN38_HOST_CUT_DEFER on), the packed call runs the kernel first
    and queues the cache's observe + routed_done (the readback's ids); off (None), the pre-D43 order: observe, kernel,
    routed_done. The output is the same either way."""

    log = []

    class Cache:
        def observe(self, layer, ids):
            log.append(("observe", layer, ids.tolist()))

        def routed_done(self, layer):
            log.append(("routed_done", layer))

    class Cpu(_FakePackedCPU):
        def routed_packed(self, *a, **k):
            log.append(("kernel",))
            return super().routed_packed(*a, **k)

    owner = object.__new__(hybrid.Qwen38HybridExperts)
    cpu = Cpu()
    owner.routed = hybrid.Qwen38HybridRoutedCPU(cpu)
    owner.expert_cache = Cache()
    queued = []
    replayer = SimpleNamespace(defer=lambda work: queued.append(work) or True, defer_bookkeeping=defer_on,
                               pass_hooks=[], tail_hooks=None)
    owner.expert_cache = None  # attach without registering hooks
    hybrid.Qwen38HybridExperts.attach_replayer(owner, replayer)
    owner.expert_cache = Cache()
    assert (owner._defer is not None) == defer_on
    bits = _fake_readback(2)
    ids = hybrid.readback_expert_ids(bits, 2).tolist()
    out = hybrid.Qwen38HybridHostRouted(owner).packed(3, bits, 2, torch.empty(2, 2560))
    hidden = bits.reshape(2, 2592)[:, :2560].contiguous().view(torch.bfloat16)
    assert torch.equal(out, hidden.float() * 3)
    if defer_on:
        assert log == [("kernel",)] and len(queued) == 1
        queued[0]()
        assert log == [("kernel",), ("observe", 3, ids), ("routed_done", 3)]
    else:
        assert log == [("observe", 3, ids), ("kernel",), ("routed_done", 3)] and not queued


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
