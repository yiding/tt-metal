# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The host-routed layers' fused shared expert with its eltwise and down linear as one program
(``moe_dense.shared_down``, the MoE dense composite's G2 + G3) against the two programs it replaces (the eltwise
program and the down ``ttnn.linear``): the ungated partial and the sigmoid tile bitwise equal on every device, eagerly
and on trace replay, at bf16 (HiFi4) and bf8 (HiFi2) shared weights.

The programs work on the device's own shared columns, so the test runs on the process's mesh (``MESH_SHAPE``) with
random weights (no checkpoint)."""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, replicate_tensor_2d_mesh_mapper
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import dram_sharded_weight_memory_config
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import moe_dense
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import shared_expert as se

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh")


def _shards(tensor):
    return [ttnn.to_torch(shard) for shard in ttnn.get_device_tensors(tensor)]


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 2_000_000}], indirect=True)
@pytest.mark.parametrize("weight_dtype", ["bf16", "bf8"])
@pytest.mark.parametrize("rows", [1, 2, 5, 10, 32])
def test_shared_down_is_the_two_programs(mesh_device, rows, weight_dtype):
    dtype = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b}[weight_dtype]
    replicate = replicate_tensor_2d_mesh_mapper(mesh_device)
    generator = torch.Generator().manual_seed(20261213 + rows)
    gate_t = torch.randn(se.HIDDEN, se.INTERMEDIATE, generator=generator) * 0.02
    up_t = torch.randn(se.HIDDEN, se.INTERMEDIATE, generator=generator) * 0.02
    scalar_t = torch.randn(se.HIDDEN, 1, generator=generator) * 0.02
    down_t = torch.randn(se.INTERMEDIATE, se.HIDDEN, generator=generator) * 0.02

    def upload(value, k, n):
        return ttnn.from_torch(
            value.to(torch.bfloat16).reshape(1, 1, k, n).contiguous(),
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=dram_sharded_weight_memory_config(mesh_device, k, n),
            mesh_mapper=replicate,
        )

    cat = upload(se.concat_shared_weights(gate_t, up_t, scalar_t)[:, : se.CAT_WIDTH], se.HIDDEN, se.CAT_WIDTH)
    down = upload(down_t[: se.LOCAL_INTERMEDIATE], se.LOCAL_INTERMEDIATE, se.HIDDEN)
    shared = se.gate_configs(mesh_device)
    dense = moe_dense.configs(mesh_device, dtype)
    moe_dense.plan_for(mesh_device)
    kwargs = {
        "gate_up_scalar_program_config": shared["gate_up_scalar_program_config"],
        "down_program_config": shared["down_program_config"],
        "intermediate_memory_config": shared["intermediate_memory_config"],
        "compute_kernel_config": dense["compute_kernel_config"],
    }

    def hidden_of(seed):
        values = torch.randn((1, 1, rows, se.HIDDEN), generator=torch.Generator().manual_seed(seed))
        dram = ttnn.from_torch(
            values.to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate,
        )
        sharded = ttnn.to_memory_config(dram, shared["hidden_act_memory_config"])
        ttnn.deallocate(dram)
        return sharded

    def two_programs(hidden):
        return se.shared_expert(hidden, cat, down, **kwargs)

    def one_program(hidden):
        return se.shared_expert(hidden, cat, down, **kwargs, partial_memory_config=dense["partial_memory_config"])

    hidden = hidden_of(1)
    expected = [_shards(t) for t in two_programs(hidden)]
    got = one_program(hidden)
    reference_partial = two_programs(hidden)[0]
    assert got[0].memory_config() == reference_partial.memory_config()
    for tensor, want in zip(got, expected):
        for device, (a, b) in enumerate(zip(_shards(tensor), want)):
            assert torch.equal(a, b), f"rows {rows} {weight_dtype}: device {device} off the two programs"
    for tensor in (*got, reference_partial):
        ttnn.deallocate(tensor)

    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    try:
        traced = one_program(hidden)
    finally:
        ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    try:
        for seed in (2, 3):
            fresh = hidden_of(seed)
            ttnn.copy(fresh, hidden)
            ttnn.deallocate(fresh)
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
            reference = two_programs(hidden)
            for tensor, want in zip(traced, reference):
                for a, b in zip(_shards(tensor), _shards(want)):
                    assert torch.equal(a, b), f"rows {rows} {weight_dtype}: traced replay off the two programs"
                ttnn.deallocate(want)
    finally:
        ttnn.release_trace(mesh_device, trace_id)
