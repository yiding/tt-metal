# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The gated-residual rows programs on prefill-slab row counts (W26) against the composed chains, bitwise on every
device shard, on the process's mesh (``MESH_SHAPE``).

- ``test_gr_write_rows``: ``gr_write``'s rows form (``GR_WRITE_ROWS``: whole tile rows) against ``gr_write_composed``
  (the ``write_rows`` chain: permute, multiply, add) at 128 / 512 / 2048 rows, and the one-tile-row form at 5 / 32.

``QWEN38_GR_TIMING=1`` also logs the traced device time of both forms.

Run (hardware, under /data/tools/tt-hw):
    QWEN38_TP=2 QWEN38_FUSED_DEVICE_TEST=1 pytest models/demos/blackhole/qwen38_flash_next/tests/test_gr_slab_device.py
"""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_write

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
BRANCHES = gr_write.BRANCHES
LOCAL_HIDDEN = gr_write.LOCAL_HIDDEN


def _sharded(mesh, host, dim):
    return ttnn.from_torch(
        host.to(torch.bfloat16).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH_SHAPE, dims=(None, dim)),
    )


def _replicated(mesh, host):
    return ttnn.from_torch(
        host.to(torch.bfloat16).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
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
@pytest.mark.parametrize("rows", [2048, 512, 128, 32, 5])
def test_gr_write_rows(mesh_device, rows):
    generator = torch.Generator().manual_seed(4200 + rows)
    hidden = LOCAL_HIDDEN * TP_SIZE
    residual_host = torch.randn((1, BRANCHES, rows, hidden), generator=generator) * 4
    block_host = torch.randn((1, 1, rows, hidden), generator=generator)
    injection_host = torch.sigmoid(torch.randn((1, 1, rows, BRANCHES), generator=generator)) * 2
    residual = _sharded(mesh_device, residual_host, 3)
    block = _sharded(mesh_device, block_host, 3)
    injection = _replicated(mesh_device, injection_host)
    try:
        fused_out = gr_write.gr_write(block, residual, injection)
        chain_out = gr_write.gr_write_composed(block, residual, injection)
        for index, (a, b) in enumerate(zip(_shards(fused_out), _shards(chain_out))):
            assert a.shape == b.shape == (1, BRANCHES, rows, LOCAL_HIDDEN)
            equal = torch.equal(a.view(torch.int16), b.view(torch.int16))
            logger.info(f"TP{TP_SIZE} gr_write rows {rows} device {index}: bitwise {equal}")
            assert equal, f"device {index}: max |d| {(a.float() - b.float()).abs().max().item():.3e}"
        ttnn.deallocate(fused_out)
        ttnn.deallocate(chain_out)
        if os.environ.get("QWEN38_GR_TIMING") == "1":
            chain_us = _traced_us(mesh_device, lambda: gr_write.gr_write_composed(block, residual, injection))
            fused_us = _traced_us(mesh_device, lambda: gr_write.gr_write(block, residual, injection))
            logger.info(f"TP{TP_SIZE} gr_write rows {rows}: traced chain {chain_us:.1f} us, fused {fused_us:.1f} us")
    finally:
        for tensor in (residual, block, injection):
            ttnn.deallocate(tensor)

