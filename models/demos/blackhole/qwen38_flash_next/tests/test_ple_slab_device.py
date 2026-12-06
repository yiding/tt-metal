# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The fused PLE slab injection (``ttnn/fused/ple_slab``, W33) against the per-128-row-block chain it replaces
(``ple_slab.inject_slab_composed``: ``_inject_ple_slab`` before W33), bitwise on every device shard: the injected
slab rows (pad rows included) and the history the pass commits, on two passes in a row (the second reads the first's
history), at 2048 / 512 rows and on padded slabs (real rows 1344 / 1408 of 2048, 480 of 512).

``QWEN38_PLE_SLAB_TIMING=1`` also logs the synchronized wall time of both forms.

Run (hardware, under /data/tools/tt-hw):
    QWEN38_TP=2 QWEN38_FUSED_DEVICE_TEST=1 QWEN38_CHECKPOINT=/data/models/Qwen3.8-Flash-Next \\
        pytest models/demos/blackhole/qwen38_flash_next/tests/test_ple_slab_device.py -s
"""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.config import DIMS
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    HIDDEN_SIZE,
    RESIDUAL_BRANCHES,
    assert_shards_equal,
)
from models.demos.blackhole.qwen38_flash_next.tt.ple import Qwen38HostPLEEmbedding
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import LONG_CHUNK_ROWS, MESH_SHAPE, TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import ple_slab
from models.demos.blackhole.qwen38_flash_next.ttnn.fused.registry import tp_admitted
from models.demos.blackhole.qwen38_flash_next.ttnn.gdn import build_rows_padding
from models.demos.blackhole.qwen38_flash_next.ttnn.ple import Qwen38TTNNPLE, Qwen38TTNNPLEWeights

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1",
    reason="a device test: set QWEN38_FUSED_DEVICE_TEST=1 on a held 1 x QWEN38_TP mesh",
)

SLAB_DEVICE_PARAMS = (
    {**DEVICE_PARAMS, "fabric_config": None, "reliability_mode": None, "fabric_tensix_config": None}
    if TP_SIZE == 1
    else DEVICE_PARAMS
)
EMBEDDING_WIDTH = DIMS.ple_embedding_width  # 2560 at the first model


def _embedding_rows(mesh, host):
    return ttnn.from_torch(
        host.to(torch.bfloat16).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH_SHAPE, dims=(None, 3)),
    )


@pytest.mark.timeout(2400)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [SLAB_DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("rows, real", [(2048, None), (512, None), (2048, 1344), (2048, 1408), (512, 480)])
def test_ple_slab_bitwise(tp_harness, rows, real):
    if TP_SIZE not in tp_admitted(ple_slab.NAME):
        pytest.skip(f"ple_slab is not admitted at TP{TP_SIZE}")
    harness = tp_harness
    mesh = harness.mesh_device
    host = Qwen38HostPLEEmbedding(harness.checkpoint)
    weights = Qwen38TTNNPLEWeights.from_checkpoint(
        harness.checkpoint, mesh, harness.contract, harness.component_cache_root, tt_metal_sha=harness.tt_metal_sha
    )
    module = Qwen38TTNNPLE(mesh, harness.contract, host, weights, collective_topology=harness.topology)
    generator = torch.Generator().manual_seed(7700 + rows + (real or 0) + TP_SIZE)
    history_host = torch.randn((1, 9, RESIDUAL_BRANCHES, HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
    states = {}
    for name in ("chain", "fused"):
        states[name] = module.allocate_rows_state(LONG_CHUNK_ROWS)
        seeded = harness.upload_sharded(history_host)
        ttnn.copy(seeded, states[name].history)
        ttnn.deallocate(seeded)
    padding = None if real is None else build_rows_padding(mesh, real, rows)
    owned = []
    try:
        for step in range(2):
            residual_host = (4 * torch.randn((1, RESIDUAL_BRANCHES, rows, HIDDEN_SIZE), generator=generator)).to(
                torch.bfloat16
            )
            embedding_host = torch.randn((1, 1, rows, EMBEDDING_WIDTH), generator=generator).to(torch.bfloat16)
            embedding = _embedding_rows(mesh, embedding_host)
            owned.append(embedding)
            outputs = {}
            for name, inject in (("chain", ple_slab.inject_slab_composed), ("fused", ple_slab.inject_slab)):
                residual = harness.upload_sharded(residual_host)
                outputs[name] = inject(module, residual, embedding, states[name], padding)
                owned.append(outputs[name])
            label = f"TP{TP_SIZE} PLE slab {rows} real {real} step {step}"
            assert_shards_equal(outputs["fused"], outputs["chain"], f"{label}: injected rows")
            assert_shards_equal(states["fused"].history, states["chain"].history, f"{label}: history")
            logger.info(f"{label}: injected rows and history bitwise the chain")

        if os.environ.get("QWEN38_PLE_SLAB_TIMING") == "1":
            residual_host = torch.randn((1, RESIDUAL_BRANCHES, rows, HIDDEN_SIZE), generator=generator)
            for name, inject in (("chain", ple_slab.inject_slab_composed), ("fused", ple_slab.inject_slab)):
                times = []
                for _ in range(6):
                    residual = harness.upload_sharded(residual_host)
                    ttnn.synchronize_device(mesh)
                    started = time.perf_counter()
                    out = inject(module, residual, owned[0], states[name], padding)
                    ttnn.synchronize_device(mesh)
                    times.append(time.perf_counter() - started)
                    ttnn.deallocate(out)
                logger.info(f"TP{TP_SIZE} PLE slab {rows} real {real} {name}: {1e3 * sum(times[1:]) / 5:.2f} ms (wall)")
    finally:
        for tensor in owned:
            ttnn.deallocate(tensor)
        for state in states.values():
            state.deallocate()
        if padding is not None:
            padding.deallocate()


@pytest.mark.timeout(2400)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [SLAB_DEVICE_PARAMS], indirect=True)
def test_ple_slab_padded_reals_share_programs(tp_harness):
    """The streamed chain forbids program cache misses after its warm-up, which runs one padded slab per form (real =
    rows - 128).  Every other real (any multiple of 32) must reuse those programs: warm the fused injection at one
    real, forbid misses, run others, each bitwise the chain (run with misses allowed)."""

    if TP_SIZE not in tp_admitted(ple_slab.NAME):
        pytest.skip(f"ple_slab is not admitted at TP{TP_SIZE}")
    harness = tp_harness
    mesh = harness.mesh_device
    set_misses = getattr(mesh, "set_program_cache_misses_allowed", None)
    if not callable(set_misses):
        pytest.skip("this ttnn has no set_program_cache_misses_allowed")
    host = Qwen38HostPLEEmbedding(harness.checkpoint)
    weights = Qwen38TTNNPLEWeights.from_checkpoint(
        harness.checkpoint, mesh, harness.contract, harness.component_cache_root, tt_metal_sha=harness.tt_metal_sha
    )
    module = Qwen38TTNNPLE(mesh, harness.contract, host, weights, collective_topology=harness.topology)
    rows, warm_real, reals = 2048, 1920, (1344, 96, 2016, 32)
    generator = torch.Generator().manual_seed(7900 + TP_SIZE)
    history_host = torch.randn((1, 9, RESIDUAL_BRANCHES, HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
    residual_host = (4 * torch.randn((1, RESIDUAL_BRANCHES, rows, HIDDEN_SIZE), generator=generator)).to(torch.bfloat16)
    embedding = _embedding_rows(mesh, torch.randn((1, 1, rows, EMBEDDING_WIDTH), generator=generator))

    def run(inject, real):
        state = module.allocate_rows_state(LONG_CHUNK_ROWS)
        seeded = harness.upload_sharded(history_host)
        ttnn.copy(seeded, state.history)
        ttnn.deallocate(seeded)
        padding = build_rows_padding(mesh, real, rows)
        out = inject(module, harness.upload_sharded(residual_host), embedding, state, padding)
        padding.deallocate()
        return out, state

    try:
        out, state = run(ple_slab.inject_slab, warm_real)
        ttnn.deallocate(out)
        state.deallocate()
        chains = {real: run(ple_slab.inject_slab_composed, real) for real in reals}
        # the paddings, inputs and states are host uploads (no programs); the fused injection must not compile
        set_misses(False)
        try:
            fused = {real: run(ple_slab.inject_slab, real) for real in reals}
        finally:
            set_misses(True)
        for real in reals:
            label = f"TP{TP_SIZE} PLE slab {rows} real {real} after a warm at {warm_real} (misses forbidden)"
            assert_shards_equal(fused[real][0], chains[real][0], f"{label}: injected rows")
            assert_shards_equal(fused[real][1].history, chains[real][1].history, f"{label}: history")
            logger.info(f"{label}: no program cache miss, bitwise the chain")
            for out, state in (fused[real], chains[real]):
                ttnn.deallocate(out)
                state.deallocate()
    finally:
        ttnn.deallocate(embedding)
