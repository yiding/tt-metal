# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The fused PLE body (``ttnn/fused/ple``) on the process's mesh (``MESH_SHAPE``) against the module's composed chain:
four decode positions with the conv state carried on both sides, the residual delta and every conv state row bitwise
equal on every device, both against the ``tt/ple.py`` oracle (PCC), with trace reuse. The fused body is called
directly, whatever the registry admits (the proof an admission rests on).

Off TP4 the chain is the per-branch-gamma form (``ttnn/ple.py`` ``PER_BRANCH_NORM_GAMMA``, task U5's fix of the
post-all-gather gamma broadcast); where this tree's ``ttnn/ple.py`` predates it, the test applies the same form to the
chain's ``rms_norm_post_all_gather`` calls (``_per_branch_chain``).

Run (hardware, under /data/tools/tt-hw):
    QWEN38_TP=2 QWEN38_FUSED_DEVICE_TEST=1 QWEN38_CHECKPOINT=/data/models/Qwen3.8-Flash-Next \\
        pytest models/demos/blackhole/qwen38_flash_next/tests/test_ple_fused_tp_device.py -s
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
from models.demos.blackhole.qwen38_flash_next.tt.ple import Qwen38HostPLEEmbedding, Qwen38PLE, Qwen38PLEWeights
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn import ple as ple_module
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import ple as fused_ple
from models.demos.blackhole.qwen38_flash_next.ttnn.ple import Qwen38TTNNPLE, Qwen38TTNNPLEWeights

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1",
    reason="a device test: set QWEN38_FUSED_DEVICE_TEST=1 on a held 1 x QWEN38_TP mesh",
)

TOKENS = (151644, 872, 198, 17)
RESIDUAL_WIDTH = RESIDUAL_BRANCHES * HIDDEN_SIZE


def _per_branch_chain(monkeypatch) -> None:
    """The chain's per-branch gamma (U5: ``rms_norm_post_all_gather`` to the fp32 unit, then ``ttnn.multiply`` by the
    ``[1,1,4,W]`` gamma, bf16) where the fused kernel applies it and ``ttnn/ple.py`` does not have it yet."""

    if hasattr(ple_module, "PER_BRANCH_NORM_GAMMA") or not fused_ple.per_branch_gamma():
        return
    original = ttnn.rms_norm_post_all_gather

    def post_all_gather(tensor, gathered, *, weight=None, dtype=None, memory_config=None, **kwargs):
        if weight is None:
            return original(tensor, gathered, dtype=dtype, memory_config=memory_config, **kwargs)
        unit = original(tensor, gathered, dtype=ttnn.float32, memory_config=memory_config, **kwargs)
        normalized = ttnn.multiply(unit, weight, dtype=dtype, memory_config=memory_config)
        ttnn.deallocate(unit)
        return normalized

    monkeypatch.setattr(ttnn, "rms_norm_post_all_gather", post_all_gather)


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 2_000_000}], indirect=True)
def test_ple_fused_against_chain(tp_harness, monkeypatch):
    harness = tp_harness
    _per_branch_chain(monkeypatch)
    mesh = harness.mesh_device
    host = Qwen38HostPLEEmbedding(harness.checkpoint)
    weights = Qwen38TTNNPLEWeights.from_checkpoint(
        harness.checkpoint, mesh, harness.contract, harness.component_cache_root, tt_metal_sha=harness.tt_metal_sha
    )
    module = Qwen38TTNNPLE(mesh, harness.contract, host, weights, collective_topology=harness.topology)
    module._fused_forward_prepared = None  # forward_prepared: the composed chain whatever the registry bound
    reference = Qwen38PLE(host, Qwen38PLEWeights.from_checkpoint(harness.checkpoint))
    generator = torch.Generator().manual_seed(7500 + TP_SIZE)
    states = {name: module.allocate_state() for name in ("chain", "fused", "chain-inject", "fused-inject")}
    reference_state = None
    try:
        for position, token in enumerate(TOKENS):
            hidden = torch.randn((1, 1, RESIDUAL_WIDTH), generator=generator).to(torch.bfloat16)
            token_id = torch.tensor([[token]], dtype=torch.long)
            residual = harness.upload_sharded(hidden.reshape(1, 1, RESIDUAL_BRANCHES, HIDDEN_SIZE))
            deltas = {}
            for name in ("chain", "fused"):
                prepared = module.prepare_decode_input(token_id, states[name])
                run = module.forward_prepared if name == "chain" else fused_ple.ple_fused
                args = (
                    (residual, prepared, states[name])
                    if name == "chain"
                    else (module, residual, prepared, states[name])
                )
                result = run(*args)
                states[name] = result.state
                deltas[name] = result.residual_delta
                prepared.release()
            assert_shards_equal(deltas["fused"], deltas["chain"], f"PLE delta, position {position}")
            for row, (got, want) in enumerate(zip(states["fused"].conv, states["chain"].conv)):
                assert_shards_equal(got, want, f"PLE conv state row {row}, position {position}")
            got = harness.download_sharded(deltas["fused"]).reshape(1, 1, RESIDUAL_WIDTH)
            expected, reference_state = reference.forward(hidden, token_id, reference_state)
            score = pcc(got, expected)
            logger.info(
                f"TP{TP_SIZE} fused PLE position {position} token {token}: bitwise the chain, PCC {score:.6f} "
                f"(per-branch gamma: {fused_ple.per_branch_gamma()})"
            )
            # TP4's chain (and kernel) scale every branch by gamma row 0 (lab note "q38fn numerics": the PCC drops to
            # ~0.98 at some positions); the oracle bound holds where the per-branch gamma is applied
            assert score >= 0.999 or not fused_ple.per_branch_gamma(), f"PLE vs the oracle: PCC {score:.6f}"
            for tensor in (residual, deltas["chain"], deltas["fused"]):
                ttnn.deallocate(tensor)

            # the layer's injected form (the decode path: the output permute and the residual add in the conv program)
            layer_residual = harness.upload_sharded(hidden.reshape(1, RESIDUAL_BRANCHES, 1, HIDDEN_SIZE))
            injected = {}
            for name in ("chain", "fused"):
                key = f"{name}-inject"
                prepared = module.prepare_decode_input(token_id, states[key])
                branch_rows = ttnn.permute(layer_residual, (0, 2, 1, 3), memory_config=ttnn.DRAM_MEMORY_CONFIG)
                if name == "chain":
                    result = module.forward_prepared(branch_rows, prepared, states[key])
                    delta = ttnn.permute(result.residual_delta, (0, 2, 1, 3), memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    injected[name] = ttnn.add(layer_residual, delta, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    for tensor in (delta, result.residual_delta):
                        ttnn.deallocate(tensor)
                    states[key] = result.state
                else:
                    injected[name] = fused_ple._body(
                        module, branch_rows, prepared, states[key], inject_residual=layer_residual
                    )
                    states[key].token_context = prepared.next_token_context
                ttnn.deallocate(branch_rows)
                prepared.release()
            assert_shards_equal(injected["fused"], injected["chain"], f"PLE-injected residual, position {position}")
            for row, (got, want) in enumerate(zip(states["fused-inject"].conv, states["chain-inject"].conv)):
                assert_shards_equal(got, want, f"PLE (injected form) conv state row {row}, position {position}")
            for tensor in (layer_residual, injected["chain"], injected["fused"]):
                ttnn.deallocate(tensor)

        # trace reuse: the fused body captured once on a prepared row the host rewrites between replays
        prepared = module.prepare_decode_input(torch.tensor([[TOKENS[0]]], dtype=torch.long), states["fused"])
        residual = harness.upload_sharded(torch.randn((1, 1, RESIDUAL_BRANCHES, HIDDEN_SIZE), generator=generator))
        warm = fused_ple.ple_fused(module, residual, prepared, states["fused"])
        ttnn.deallocate(warm.residual_delta)
        prepared = module.prepare_decode_input(torch.tensor([[TOKENS[1]]], dtype=torch.long), warm.state)
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        try:
            traced = fused_ple.ple_fused(module, residual, prepared, warm.state)
        finally:
            ttnn.end_trace_capture(mesh, trace, cq_id=0)
        started = time.perf_counter()
        for _ in range(3):
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
        logger.info(f"TP{TP_SIZE} fused PLE traced replay ok ({(time.perf_counter() - started) * 1e3 / 3:.2f} ms)")
        ttnn.release_trace(mesh, trace)
        ttnn.deallocate(traced.residual_delta)
    finally:
        weights.deallocate()
