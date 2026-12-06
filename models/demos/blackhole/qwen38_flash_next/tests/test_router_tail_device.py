# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Masked LLK router sort versus the current composed operations, with fresh inputs and trace reuse.

The kernel works on the replicated router logits, so it is TP-free: the test runs on the process's mesh
(``MESH_SHAPE``: 1x4 at TP4, 1x2 at TP2, 1x1 at TP1) and the result must be bitwise the chain's on every device.
``QWEN38_ROUTER_TAIL_TIMING=1`` also prints the traced device time of both forms."""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, download_replica
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import router_tail

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh")


def _traced_ms(mesh_device, body, replays: int = 20) -> float:
    import time

    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    try:
        outputs = body()
    finally:
        ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
    started = time.perf_counter()
    for _ in range(replays):
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh_device)
    elapsed = (time.perf_counter() - started) * 1000 / replays
    ttnn.release_trace(mesh_device, trace_id)
    for tensor in outputs:
        ttnn.deallocate(tensor)
    return elapsed


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 2_000_000}], indirect=True)
@pytest.mark.parametrize("rows", [1, 5, 32])
@pytest.mark.parametrize("logit_values", ["bf16", "fp32"])
def test_router_tail_current_llk_and_reuse(mesh_device, rows, logit_values):
    """``logit_values``: the chain's bf16 router linear drained to fp32, or a router linear with an fp32 output (U5's
    proposal): full fp32 mantissas, with near-ties below bf16 / TF32 resolution."""

    cached = None
    for seed in (310, 311):
        generator = torch.Generator().manual_seed(seed)
        values = torch.randn((1, 1, rows, router_tail.EXPERTS), generator=generator)
        if logit_values == "bf16":
            values = values.to(torch.bfloat16).float()
        # Repeated maxima exercise the default unstabilized tie order, independent for each row.
        values[..., :16] = 3.0
        if logit_values == "fp32":
            # just below the tied maxima, 2^-11 apart: distinct in fp32, four to a TF32 ulp, one bf16 value
            values[..., 16:32] = 3.0 - 2.0**-11 * torch.arange(1, 17, dtype=torch.float32)
            values[..., :4] = 3.0 + 2.0**-13 * torch.arange(1, 5, dtype=torch.float32)  # above it, below a TF32 ulp
        logits = ttnn.from_torch(
            values,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        expected = router_tail.router_tail_composed(logits)
        outputs = router_tail.router_tail(logits)
        for got, reference in zip(outputs, expected):
            assert torch.equal(download_replica(got), download_replica(reference))
        # Independent numeric control on probabilities; ties need not use PyTorch's index order.
        scores, indices = (download_replica(t) for t in outputs)
        probabilities = torch.softmax(values, dim=-1)
        selected = probabilities.gather(-1, indices.long())
        selected /= selected.sum(dim=-1, keepdim=True)
        torch.testing.assert_close(scores.float(), selected, rtol=0.02, atol=0.001)
        current = mesh_device.num_program_cache_entries()
        if cached is not None:
            assert current == cached
        cached = current
        trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        try:
            router_tail.router_tail_into(logits, *outputs)
        finally:
            ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
        try:
            for _ in range(3):
                ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
                for got, reference in zip(outputs, expected):
                    assert torch.equal(download_replica(got), download_replica(reference))
            assert mesh_device.num_program_cache_entries() == cached
        finally:
            ttnn.release_trace(mesh_device, trace_id)
        if os.environ.get("QWEN38_ROUTER_TAIL_TIMING") == "1" and seed == 310:
            composed_ms = _traced_ms(mesh_device, lambda: router_tail.router_tail_composed(logits))
            fused_ms = _traced_ms(mesh_device, lambda: router_tail.router_tail(logits))
            print(
                f"\nrouter tail rows={rows} mesh={MESH_SHAPE}: composed {composed_ms * 1000:.1f} us, fused {fused_ms * 1000:.1f} us"
            )
        for tensor in (logits, *outputs, *expected):
            ttnn.deallocate(tensor)
