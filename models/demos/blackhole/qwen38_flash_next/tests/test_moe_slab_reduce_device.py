# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``moe_slab_reduce`` (W34: the prefill slab's routed weighted reduce as one program) against its composed chain
(``Qwen38TTNNMoE._weighted_reduce_slab_blocks``: per 512-row block a slice, tilize, ``deepseek_moe_fast_reduce_nc_fused``
and the concat), bitwise on every device shard of the process's mesh (``MESH_SHAPE``), with the model's owner mapping
on ``LOCAL_COMBINE_AXIS`` and the model's owner rows. The combine pages' unowned slots hold stale values (negative ones
included, so the chain's ``0 x stale`` products are -0.0), and one seed plants exact zeros in owned rows.

``QWEN38_MOE_SLAB_REDUCE_TIMING=1`` also logs the traced device time of both forms.

Run (hardware, under /data/tools/tt-hw):
    QWEN38_TP=2 QWEN38_FUSED_DEVICE_TEST=1 pytest models/demos/blackhole/qwen38_flash_next/tests/test_moe_slab_reduce_device.py
"""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import moe_slab_reduce as msr
from models.demos.blackhole.qwen38_flash_next.ttnn.fused.registry import tp_admitted
from models.demos.blackhole.qwen38_flash_next.ttnn.moe import LOCAL_COMBINE_AXIS, _expert_owner_mapping

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1",
    reason="a device test: set QWEN38_FUSED_DEVICE_TEST=1 on a held 1 x QWEN38_TP mesh",
)

# A 1x1 mesh runs no collective: no fabric.
SLAB_DEVICE_PARAMS = (
    {**DEVICE_PARAMS, "fabric_config": None, "reliability_mode": None, "fabric_tensix_config": None}
    if TP_SIZE == 1
    else DEVICE_PARAMS
)
SLAB_DEVICE_PARAMS = {**SLAB_DEVICE_PARAMS, "trace_region_size": 8_000_000}
TOP_K, HIDDEN, EXPERTS = msr.TOP_K, msr.HIDDEN, msr.EXPERTS


def _replicated(mesh, host, dtype, layout=ttnn.ROW_MAJOR_LAYOUT):
    return ttnn.from_torch(
        host.contiguous(),
        dtype=dtype,
        layout=layout,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _shards(tensor):
    return [ttnn.to_torch(shard) for shard in ttnn.get_device_tensors(tensor)]


def _traced_us(mesh, run, replays: int = 20) -> float:
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        output = run()
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
    started = time.perf_counter()
    for _ in range(replays):
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh)
    elapsed = (time.perf_counter() - started) * 1e6 / replays
    ttnn.release_trace(mesh, trace)
    ttnn.deallocate(output)
    return elapsed


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [SLAB_DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("rows", [2048, 1024, 512])
def test_moe_slab_reduce(mesh_device, rows, seed):
    if TP_SIZE not in tp_admitted(msr.NAME):
        pytest.skip(f"moe_slab_reduce is not admitted at TP{TP_SIZE}")
    generator = torch.Generator().manual_seed(9100 + rows + seed)
    indices = torch.stack([torch.randperm(EXPERTS, generator=generator)[:TOP_K] for _ in range(rows)])
    scores = torch.softmax(torch.randn(rows, TOP_K, generator=generator), -1).bfloat16()
    # one set of pages for every device: each device owns other slots, the rest is stale (finite) data
    pages = torch.randn(TOP_K, rows, HIDDEN, generator=generator).bfloat16()
    stale = torch.rand(TOP_K, rows, HIDDEN, generator=generator) < 0.5
    pages = torch.where(stale, -pages.abs(), pages)
    if seed == 1:
        pages[:, : rows // 4, :64] = 0.0
    mapping = _expert_owner_mapping()  # [TP, 512]: each device's row, as the model uploads it
    owner = ttnn.from_torch(
        msr.owner_rows(MESH_SHAPE[1]),
        device=mesh_device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        dtype=ttnn.uint16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 0)),
    )
    tensors = {
        "pages": _replicated(mesh_device, pages, ttnn.bfloat16),
        "scores": _replicated(mesh_device, scores.reshape(1, 1, rows, TOP_K), ttnn.bfloat16),
        "indices": _replicated(mesh_device, indices.to(torch.int16).reshape(1, 1, rows, TOP_K), ttnn.uint16),
        "mapping": _replicated(mesh_device, mapping.to(torch.int16), ttnn.uint16),
    }
    args = (tensors["pages"], tensors["scores"], tensors["indices"])
    try:
        fused_out = msr.moe_slab_reduce(*args, owner=owner)
        chain_out = msr.moe_slab_reduce_composed(*args, mapping=tensors["mapping"], cluster_axis=LOCAL_COMBINE_AXIS)
        for device, (a, b) in enumerate(zip(_shards(fused_out), _shards(chain_out), strict=True)):
            assert a.shape == b.shape == (1, 1, rows, HIDDEN)
            equal = torch.equal(a.view(torch.int16), b.view(torch.int16))
            owned = (indices // (EXPERTS // TP_SIZE) == device).T  # [k, rows]
            want = (pages.float() * torch.where(owned, scores.T.float(), 0.0).unsqueeze(-1)).sum(0)
            error = (a.float().reshape(rows, HIDDEN) - want).abs().max().item()
            logger.info(
                f"TP{TP_SIZE} moe_slab_reduce rows {rows} seed {seed} device {device}: bitwise {equal}, "
                f"max |d| vs fp32 {error:.3e}"
            )
            assert equal, f"device {device}: max |d| {(a.float() - b.float()).abs().max().item():.3e}"
            assert error < 0.05
        ttnn.deallocate(fused_out)
        ttnn.deallocate(chain_out)
        if os.environ.get("QWEN38_MOE_SLAB_REDUCE_TIMING") == "1":
            chain_us = _traced_us(
                mesh_device,
                lambda: msr.moe_slab_reduce_composed(
                    *args, mapping=tensors["mapping"], cluster_axis=LOCAL_COMBINE_AXIS
                ),
            )
            fused_us = _traced_us(mesh_device, lambda: msr.moe_slab_reduce(*args, owner=owner))
            logger.info(
                f"TP{TP_SIZE} moe_slab_reduce rows {rows}: traced chain {chain_us:.1f} us, fused {fused_us:.1f} us"
            )
    finally:
        for tensor in (*tensors.values(), owner):
            ttnn.deallocate(tensor)
