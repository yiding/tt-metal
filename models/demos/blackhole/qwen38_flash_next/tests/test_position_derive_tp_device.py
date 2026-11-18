# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The fused position derive (``ttnn/fused/position_derive``) on the process's mesh (``MESH_SHAPE``) against its op
chain: the fifteen position-derived tensors at positions over block boundaries and with a rotary shift, compared on
their logical extent (the tiles' padding differs by design; consumers read column 0 / the one logical row), equal on
every device, with trace reuse. TP-free (replicated position tensors): the same at every width.
"""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import position_derive as pd

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh")

CONTEXT = 4096
BLOCKS = CONTEXT // 4


def _scalar(mesh, value: int):
    return ttnn.from_torch(
        torch.tensor([[[[value]]]], dtype=torch.int64).to(torch.uint32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _local(tensor) -> list[torch.Tensor]:
    return [
        ttnn.to_torch(shard).to(torch.int64) if tensor.dtype in (ttnn.uint32, ttnn.int32) else ttnn.to_torch(shard)
        for shard in ttnn.get_device_tensors(tensor)
    ]


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 2_000_000}], indirect=True)
def test_position_derive_against_chain(mesh_device):
    generator = torch.Generator().manual_seed(7900)
    tables = [
        ttnn.from_torch(
            torch.randn((1, 1, CONTEXT, pd.ROPE_DIM), generator=generator).to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        for _ in range(2)
    ]
    for position, shift in ((0, 0), (3, 0), (4, 0), (517, 0), (1023, 5), (2050, 2047), (4095, 0)):
        p, s = _scalar(mesh_device, position), _scalar(mesh_device, shift)
        want = pd.position_derive_composed(p, *tables, blocks=BLOCKS, rope_shift=s)
        got = pd.position_derive(p, *tables, blocks=BLOCKS, rope_shift=s)
        for name in pd.OUTPUT_ARGS:
            for device, (g, w) in enumerate(zip(_local(got[name]), _local(want[name]))):
                assert g.shape == w.shape and torch.equal(g, w), f"P={position} S={shift}: {name} on device {device}"
        for outs in (got, want):
            for tensor in {id(t): t for t in outs.values()}.values():
                ttnn.deallocate(tensor)
        ttnn.deallocate(p)
        ttnn.deallocate(s)
    # trace reuse: the host rewrites the position between replays
    p, s = _scalar(mesh_device, 9), _scalar(mesh_device, 0)
    pd.position_derive(p, *tables, blocks=BLOCKS, rope_shift=s)  # warm (outputs leak with the test's mesh)
    trace = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    try:
        traced = pd.position_derive(p, *tables, blocks=BLOCKS, rope_shift=s)
    finally:
        ttnn.end_trace_capture(mesh_device, trace, cq_id=0)
    try:
        for position in (10, 11, 12, 300):
            host = ttnn.from_torch(
                torch.tensor([[[[position]]]], dtype=torch.int64).to(torch.uint32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            )
            ttnn.copy_host_to_device_tensor(host, p)
            ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=True)
            want = pd.position_derive_composed(p, *tables, blocks=BLOCKS, rope_shift=s)
            for name in pd.OUTPUT_ARGS:
                for g, w in zip(_local(traced[name]), _local(want[name])):
                    assert torch.equal(g, w), f"traced P={position}: {name}"
    finally:
        ttnn.release_trace(mesh_device, trace)
