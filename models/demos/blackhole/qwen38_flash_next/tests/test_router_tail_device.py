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


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 2_000_000}], indirect=True)
@pytest.mark.parametrize("rows", [1, 2, 5, 10, 32])
def test_router_tail_reads_the_router_shard(mesh_device, rows):
    """No fp32 drain: the tail on the router linear's bf16 L1 width shard (read by NoC address) is bitwise the tail on
    the drained fp32 DRAM logits and the composed chain, eagerly and on trace replay with fresh router outputs."""

    from models.demos.blackhole.qwen38_flash_next.config import DIMS
    from models.demos.blackhole.qwen38_flash_next.ttnn import grids
    from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import (
        dram_sharded_matmul_configs,
        dram_sharded_weight_memory_config,
    )

    hidden_size, experts = DIMS.hidden_size, router_tail.EXPERTS
    activation_config, program_config = dram_sharded_matmul_configs(
        mesh_device, hidden_size, experts, num_cores=grids.MOE_STORAGE_CORES
    )
    compute_config = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    replicate = ttnn.ReplicateTensorToMesh(mesh_device)
    generator = torch.Generator().manual_seed(2026121300 + rows)
    # few distinct logit values: many exact bf16 ties inside the top-k and at its boundary
    weight_t = (torch.randint(-1, 2, (hidden_size, experts), generator=generator).float() * 2.0**-5).to(torch.bfloat16)
    weight_t[:, experts // 2 :] = weight_t[:, : experts // 2]  # every logit twice: exact ties in every row's top-k
    weight = ttnn.from_torch(
        weight_t.reshape(1, 1, hidden_size, experts),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=dram_sharded_weight_memory_config(mesh_device, hidden_size, experts),
        mesh_mapper=replicate,
    )

    def hidden_of(seed):
        values = torch.randint(-1, 2, (1, 1, rows, hidden_size), generator=torch.Generator().manual_seed(seed))
        dram = ttnn.from_torch(
            values.to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate,
        )
        sharded = ttnn.to_memory_config(dram, activation_config)
        ttnn.deallocate(dram)
        return sharded

    def router(hidden):
        return ttnn.linear(
            hidden,
            weight,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=program_config,
            compute_kernel_config=compute_config,
        )

    def references(logits_ws):
        drained = ttnn.to_memory_config(logits_ws, ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.float32)
        fused = [download_replica(t) for t in router_tail.router_tail(drained)]
        composed = [download_replica(t) for t in router_tail.router_tail_composed(drained)]
        ttnn.deallocate(drained)
        for a, b in zip(fused, composed):
            assert torch.equal(a, b)
        return fused, drained_ties(logits_ws)

    def drained_ties(logits_ws):
        values = download_replica(logits_ws).float().reshape(rows, experts)
        top = values.sort(dim=-1, descending=True).values[:, : router_tail.TOP_K + 1]
        return int((top[:, 1:] == top[:, :-1]).any(dim=-1).sum())

    hidden = hidden_of(1)
    logits_ws = router(hidden)
    assert logits_ws.memory_config().buffer_type == ttnn.BufferType.L1
    assert router_tail.logits_shards(logits_ws) is not None
    expected, tied_rows = references(logits_ws)
    assert tied_rows > 0, "the inputs must exercise exact ties"
    outputs = router_tail.router_tail(logits_ws)
    for got, reference in zip(outputs, expected):
        assert torch.equal(download_replica(got), reference)
    # bf16 logits through the accessor (DRAM): the index tiles are read at their own 4 KB page size
    bf16_dram = ttnn.to_memory_config(logits_ws, ttnn.DRAM_MEMORY_CONFIG)
    for got, reference in zip(router_tail.router_tail(bf16_dram), expected):
        assert torch.equal(download_replica(got), reference)
    ttnn.deallocate(bf16_dram)

    # trace: the router linear and the tail on its shard, replayed on a fresh hidden row
    ttnn.deallocate(logits_ws)
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    try:
        traced_ws = router(hidden)
        router_tail.router_tail_into(traced_ws, *outputs)
    finally:
        ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    try:
        for seed in (2, 3):
            fresh = hidden_of(seed)
            ttnn.copy(fresh, hidden)
            ttnn.deallocate(fresh)
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
            expected, _ = references(traced_ws)
            for got, reference in zip(outputs, expected):
                assert torch.equal(download_replica(got), reference)
    finally:
        ttnn.release_trace(mesh_device, trace_id)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 2_000_000}], indirect=True)
@pytest.mark.parametrize("rows", [1, 2, 5, 10, 16])
@pytest.mark.parametrize("leaves", [1, 4])
def test_router_tail_tree_topk_and_k_softmax(mesh_device, rows, leaves, monkeypatch):
    """The tree top-k (``leaves`` 4: four leaf sorts per lane and the merge; 1: the serial chain) over the raw logits and
    the softmax over the k winners, with tie groups inside the top k, across the k boundary and scattered.

    Bitwise the composed chain (``topk_softmax_chain`` with the same tree); the selected logits are exactly torch's
    top-k values in order (ties may pick other equal-valued experts); the scores are the k-wide softmax of the selected
    logits to bf16 rounding; with one leaf the indices are those of the softmax -> top-k chain (softmax is monotonic, so
    the sort makes the same comparisons and keeps the tie order)."""

    monkeypatch.setattr(router_tail, "TOPK_FIRST", True)  # the tree form at the active model's dims
    monkeypatch.setattr(router_tail, "LEAVES", leaves)
    experts, k = router_tail.EXPERTS, router_tail.TOP_K
    for seed in (1, 2, 3):
        generator = torch.Generator().manual_seed(seed)
        values = (torch.randn((1, 1, rows, experts), generator=generator) * 2).to(torch.bfloat16).float()
        values[..., 5:9] = values[..., 5:9].max().item() + 0.5  # an interior tie group (top 4)
        tie = [experts // 5, 2 * experts // 5, 3 * experts // 5]
        values[..., tie] = values[..., tie[2] : tie[2] + 1].clone()  # a scattered tie
        boundary = torch.topk(values, k + 1, dim=-1).values[..., k - 1 : k]
        values[..., [experts - 1, experts // 2 + 3]] = boundary  # ties at the k-th value
        logits = ttnn.from_torch(
            values,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        fused = [download_replica(t) for t in router_tail.router_tail(logits)]
        composed = [download_replica(t) for t in router_tail.router_tail_composed(logits)]
        for got, reference in zip(fused, composed):
            assert torch.equal(got, reference)
        scores, indices = fused[0].reshape(rows, k), fused[1].long().reshape(rows, k)
        flat = values.reshape(rows, experts)
        selected = flat.gather(-1, indices)
        assert torch.equal(selected, torch.topk(flat, k, dim=-1).values)
        assert all(len(set(row.tolist())) == k for row in indices)
        expected = torch.softmax(selected.double(), dim=-1)
        assert ((scores.double() - expected).abs() / expected).max().item() <= 2.0**-8
        if leaves == 1:
            probabilities = ttnn.softmax(logits, dim=-1, numeric_stable=True)
            chain = download_replica(ttnn.topk(probabilities, k=k, dim=-1, largest=True, sorted=True)[1])
            assert torch.equal(indices, chain.long().reshape(rows, k))
        ttnn.deallocate(logits)
