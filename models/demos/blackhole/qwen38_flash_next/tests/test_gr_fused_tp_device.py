# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The fused gated-residual read (``ttnn/fused/gr_read``) on the process's mesh (``MESH_SHAPE``: 1x4 at TP4, 1x2 at
TP2) against the module's composed chain (bitwise, every device shard) and the ``tt/gr.py`` oracle (PCC), on the real
layer-0 attention and MLP weights, with trace reuse. The fused programs are called directly, whatever the registry
admits, so this is the proof an admission rests on.

``QWEN38_GR_TIMING=1`` also prints the traced device time of the composed and the fused read.

Run (hardware, under /data/tools/tt-hw):
    QWEN38_TP=2 QWEN38_FUSED_DEVICE_TEST=1 QWEN38_CHECKPOINT=/data/models/Qwen3.8-Flash-Next \\
        pytest models/demos/blackhole/qwen38_flash_next/tests/test_gr_fused_tp_device.py -s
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
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE, TensorPlacement
from models.demos.blackhole.qwen38_flash_next.ttnn.gr import Qwen38TTNNGatedResidual, Qwen38TTNNGatedResidualWeights

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1",
    reason="a device test: set QWEN38_FUSED_DEVICE_TEST=1 on a held 1 x QWEN38_TP mesh",
)

GR_PCC = 0.999


def _module(harness, block: str):
    weights = Qwen38TTNNGatedResidualWeights.from_checkpoint(
        harness.checkpoint,
        harness.placement,
        harness.mesh_device,
        harness.contract,
        harness.component_cache_root,
        layer_index=0,
        block=block,
        tt_metal_sha=harness.tt_metal_sha,
    )
    module = Qwen38TTNNGatedResidual(
        harness.mesh_device,
        harness.contract,
        weights,
        tt_ccl=_Qwen38LazyTTCCL(harness.mesh_device) if TP_SIZE > 1 else None,
        collective_topology=harness.topology,
    )
    reference = Qwen38GatedResidual(
        Qwen38GatedResidualWeights.from_checkpoint(harness.checkpoint, harness.placement, layer_index=0, block=block)
    )
    return module, reference


def _traced_us(mesh, run, replays: int = 50) -> float:
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        outputs = run()
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
    started = time.perf_counter()
    for _ in range(replays):
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh)
    elapsed = (time.perf_counter() - started) * 1e6 / replays
    ttnn.release_trace(mesh, trace)
    for tensor in outputs:
        ttnn.deallocate(tensor)
    return elapsed


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 4_000_000}], indirect=True)
@pytest.mark.parametrize("block", ["attn", "mlp"])
def test_gr_read_fused_against_chain(tp_harness, block):
    harness = tp_harness
    mesh = harness.mesh_device
    module, reference = _module(harness, block)
    entry = fused.kernel(fused.gr_read.NAME)
    assert entry.tolerance == fused.BITWISE

    def composed(residual):
        return Qwen38TTNNGatedResidual.read(module, residual)

    def fused_read(residual):
        return fused.gr_read.gr_read_fused(module, residual)

    cached = None
    for seed in (7310, 7311):
        generator = torch.Generator().manual_seed(seed + TP_SIZE)
        residual = torch.randn((1, 1, RESIDUAL_BRANCHES * HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
        device_residual = harness.upload_sharded(residual.reshape(1, RESIDUAL_BRANCHES, 1, HIDDEN_SIZE))
        owned = [device_residual]
        try:
            want_block, want_state = composed(device_residual)
            owned += [want_block, want_state.injection]
            got_block, got_state = fused_read(device_residual)
            owned += [got_block, got_state.injection]
            harness.contract.validate_tensor(got_block, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
            harness.contract.validate_tensor(got_state.injection, placement=TensorPlacement.REPLICATED)
            assert_shards_equal(got_block, want_block, f"GR {block} block input, seed {seed}")
            assert_shards_equal(got_state.injection, want_state.injection, f"GR {block} injection, seed {seed}")

            expected_input, expected_state = reference.read(residual)
            got_input = harness.download_sharded(got_block).reshape(1, 1, HIDDEN_SIZE)
            input_score = pcc(got_input, expected_input)
            injection_score = pcc(
                harness.download_replicated(got_state.injection).flatten(), expected_state.injection.flatten()
            )
            logger.info(f"TP{TP_SIZE} fused GR {block} read: PCC {input_score:.6f}, injection {injection_score:.6f}")
            assert min(input_score, injection_score) >= GR_PCC

            count = mesh.num_program_cache_entries()
            assert cached is None or count == cached, f"program cache {count}, first seed {cached}"
            cached = count

            # trace reuse: captured once, replayed, still the chain's values
            trace = ttnn.begin_trace_capture(mesh, cq_id=0)
            try:
                traced_block, traced_state = fused_read(device_residual)
            finally:
                ttnn.end_trace_capture(mesh, trace, cq_id=0)
            owned += [traced_block, traced_state.injection]
            try:
                for _ in range(3):
                    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                    assert_shards_equal(traced_block, want_block, f"GR {block} traced block input")
                    assert_shards_equal(traced_state.injection, want_state.injection, f"GR {block} traced injection")
            finally:
                ttnn.release_trace(mesh, trace)

            if os.environ.get("QWEN38_GR_TIMING") == "1" and seed == 7310:

                def run(read):
                    block_input, state = read(device_residual)
                    return [block_input, state.injection]

                composed_us = _traced_us(mesh, lambda: run(composed))
                fused_us = _traced_us(mesh, lambda: run(fused_read))
                logger.info(
                    f"TP{TP_SIZE} GR {block} read traced: composed {composed_us:.1f} us, fused {fused_us:.1f} us"
                )
        finally:
            for tensor in owned:
                ttnn.deallocate(tensor)
