# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The gated-residual rows programs on prefill-slab row counts (W26) against the composed chains, bitwise on every
device shard, on the process's mesh (``MESH_SHAPE``).

- ``test_gr_write_rows``: ``gr_write``'s rows form (``GR_WRITE_ROWS``: whole tile rows) against ``gr_write_composed``
  (the ``write_rows`` chain: permute, multiply, add) at 128 / 512 / 2048 rows, and the one-tile-row form at 5 / 32.
- ``test_gr_slab_read``: ``Qwen38TTNNGatedResidual.read_rows`` on a slab (512 / 2048 rows; layer-0 attention and MLP
  weights) with ``gr_slab`` (``ttnn/fused/gr_slab``: the norm and gate programs) against the same module on the chain:
  block rows and injection bitwise on every shard, and the oracle's PCC on the fused block rows.

``QWEN38_GR_TIMING=1`` also logs the device time of both forms (traced for gr_write, synchronized wall time for the
slab read).

Run (hardware, under /data/tools/tt-hw):
    QWEN38_TP=2 QWEN38_FUSED_DEVICE_TEST=1 pytest models/demos/blackhole/qwen38_flash_next/tests/test_gr_slab_device.py
"""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    HIDDEN_SIZE,
    RESIDUAL_BRANCHES,
    assert_shards_equal,
    pcc,
)
from models.demos.blackhole.qwen38_flash_next.tt.gr import Qwen38GatedResidual, Qwen38GatedResidualWeights
from models.demos.blackhole.qwen38_flash_next.ttnn import fused
from models.demos.blackhole.qwen38_flash_next.ttnn.builder import _Qwen38LazyTTCCL
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_write
from models.demos.blackhole.qwen38_flash_next.ttnn.fused.registry import tp_admitted
from models.demos.blackhole.qwen38_flash_next.ttnn.gr import Qwen38TTNNGatedResidual, Qwen38TTNNGatedResidualWeights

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


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [SLAB_DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("block", ["attn", "mlp"])
def test_gr_slab_read(tp_harness, block):
    if TP_SIZE not in tp_admitted(fused.gr_slab.NAME):
        pytest.skip(f"gr_slab is not admitted at TP{TP_SIZE}")
    harness = tp_harness
    mesh = harness.mesh_device
    weights = Qwen38TTNNGatedResidualWeights.from_checkpoint(
        harness.checkpoint,
        harness.placement,
        mesh,
        harness.contract,
        harness.component_cache_root,
        layer_index=0,
        block=block,
        tt_metal_sha=harness.tt_metal_sha,
    )
    module = Qwen38TTNNGatedResidual(
        mesh, harness.contract, weights, tt_ccl=_Qwen38LazyTTCCL(mesh), collective_topology=harness.topology
    )
    reference = Qwen38GatedResidual(
        Qwen38GatedResidualWeights.from_checkpoint(harness.checkpoint, harness.placement, layer_index=0, block=block)
    )

    def read(slab_read, residual):
        module._slab_read = slab_read
        block_rows, state = module.read_rows(residual)
        return block_rows, state.injection

    for rows in (2048, 512):
        generator = torch.Generator().manual_seed(7400 + rows + TP_SIZE)
        residual_host = torch.randn((rows, RESIDUAL_BRANCHES * HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
        residual = harness.upload_sharded(
            residual_host.reshape(rows, RESIDUAL_BRANCHES, HIDDEN_SIZE)
            .permute(1, 0, 2)
            .reshape(1, RESIDUAL_BRANCHES, rows, HIDDEN_SIZE)
        )
        owned = [residual]
        try:
            chain_block, chain_injection = read(None, residual)
            owned += [chain_block, chain_injection]
            fused_block, fused_injection = read(fused.gr_slab, residual)
            owned += [fused_block, fused_injection]
            assert_shards_equal(fused_block, chain_block, f"GR {block} slab {rows} block rows")
            assert_shards_equal(fused_injection, chain_injection, f"GR {block} slab {rows} injection")
            logger.info(f"TP{TP_SIZE} GR {block} slab read {rows}: block rows and injection bitwise the chain")

            sample = slice(0, 64)
            expected_input, _expected_state = reference.read(residual_host[sample])
            got_input = harness.download_sharded(fused_block).reshape(rows, HIDDEN_SIZE)[sample]
            score = pcc(got_input.reshape(-1), expected_input.reshape(-1))
            logger.info(f"TP{TP_SIZE} GR {block} slab read {rows}: oracle PCC (rows 0..63) {score:.6f}")
            assert score >= 0.999

            if os.environ.get("QWEN38_GR_TIMING") == "1":
                for name, slab_read in (("chain", None), ("fused", fused.gr_slab)):
                    times = []
                    for _ in range(6):
                        ttnn.synchronize_device(mesh)
                        started = time.perf_counter()
                        outputs = read(slab_read, residual)
                        ttnn.synchronize_device(mesh)
                        times.append(time.perf_counter() - started)
                        for tensor in outputs:
                            ttnn.deallocate(tensor)
                    logger.info(
                        f"TP{TP_SIZE} GR {block} slab read {rows} {name}: {1e3 * sum(times[1:]) / 5:.3f} ms (wall)"
                    )
        finally:
            for tensor in owned:
                ttnn.deallocate(tensor)
    module._slab_read = fused.gr_slab if fused.enabled(fused.gr_slab.NAME) else None
