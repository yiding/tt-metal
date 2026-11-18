# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The fused PLE body (``ttnn/fused/ple``) on the process's mesh (``MESH_SHAPE``) against the module's composed chain:
four decode positions with the conv state carried on both sides, the residual delta and every conv state row bitwise
equal on every device, both against the ``tt/ple.py`` oracle (PCC), with trace reuse. The fused body is called
directly, whatever the registry admits (the proof an admission rests on).

The chain is the per-branch-gamma form (``ttnn/ple.py`` ``PER_BRANCH_NORM_GAMMA``, task U5's fix of the
post-all-gather gamma broadcast; at every TP width, TP4 too by the user's decision) and so is the fused body
(``fused/ple.per_branch_gamma`` reads the same flag). The delta is also compared with the broadcast model (branch 0's
gamma in all three group norms): the broadcast form matches that one to ~0.4 % and the oracle only to 15-39 %.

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
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import ple as fused_ple
from models.demos.blackhole.qwen38_flash_next.ttnn.ple import Qwen38TTNNPLE, Qwen38TTNNPLEWeights

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1",
    reason="a device test: set QWEN38_FUSED_DEVICE_TEST=1 on a held 1 x QWEN38_TP mesh",
)

TOKENS = (151644, 872, 198, 17)
RESIDUAL_WIDTH = RESIDUAL_BRANCHES * HIDDEN_SIZE


def _relative(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float((actual.float() - expected.float()).norm() / expected.float().norm())


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 2_000_000}], indirect=True)
def test_ple_fused_against_chain(tp_harness):
    harness = tp_harness
    mesh = harness.mesh_device
    host = Qwen38HostPLEEmbedding(harness.checkpoint)
    weights = Qwen38TTNNPLEWeights.from_checkpoint(
        harness.checkpoint, mesh, harness.contract, harness.component_cache_root, tt_metal_sha=harness.tt_metal_sha
    )
    module = Qwen38TTNNPLE(mesh, harness.contract, host, weights, collective_topology=harness.topology)
    module._fused_forward_prepared = None  # forward_prepared: the composed chain whatever the registry bound
    reference = Qwen38PLE(host, Qwen38PLEWeights.from_checkpoint(harness.checkpoint))
    # the broadcast model: branch 0's gamma row in all three group norms (what rms_norm_post_all_gather's weight= does)
    branch0 = Qwen38PLE(host, Qwen38PLEWeights.from_checkpoint(harness.checkpoint))
    for name in ("norm_key", "norm_query", "norm_conv"):
        gamma = getattr(branch0.weights, name).reshape(RESIDUAL_BRANCHES, HIDDEN_SIZE)
        object.__setattr__(branch0.weights, name, gamma[:1].expand(RESIDUAL_BRANCHES, -1).reshape(-1).clone())
    generator = torch.Generator().manual_seed(7500 + TP_SIZE)
    states = {name: module.allocate_state() for name in ("chain", "fused", "chain-inject", "fused-inject")}
    reference_state = branch0_state = None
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
            broadcast, branch0_state = branch0.forward(hidden, token_id, branch0_state)
            score = pcc(got, expected)
            error, broadcast_error = _relative(got, expected), _relative(got, broadcast)
            logger.info(
                f"TP{TP_SIZE} fused PLE position {position} token {token}: bitwise the chain, PCC {score:.6f}, delta "
                f"rel. error vs the per-branch model {error:.4f}, vs the branch-0 model {broadcast_error:.4f} "
                f"(per-branch gamma: {fused_ple.per_branch_gamma()})"
            )
            # the broadcast form (every branch scaled by gamma row 0) is 15-39 % off the oracle's delta (TP4, sim)
            assert score >= 0.999 and error < 0.02, f"PLE vs the oracle: PCC {score:.6f}, delta {error:.4f}"
            assert broadcast_error > 2 * error, f"PLE delta closer to the broadcast model ({broadcast_error:.4f})"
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


LANE_TOKENS = ((151644, 872, 198), (9707, 11, 17))  # lane u's token at each step


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_ple_lanes_fused_against_chain(tp_harness):
    """The lane form (``forward_prepared_lanes``: one token per lane, B row-blocks) on the fused programs: bitwise its
    composed chain over three steps with the per-lane conv slots and contexts carried, and each lane's delta within 2 %
    of the oracle (per-branch gamma). Its gathers go through ``TPCollectives`` (TP1: no collective)."""

    harness = tp_harness
    lanes = len(LANE_TOKENS)
    host = Qwen38HostPLEEmbedding(harness.checkpoint)
    weights = Qwen38TTNNPLEWeights.from_checkpoint(
        harness.checkpoint,
        harness.mesh_device,
        harness.contract,
        harness.component_cache_root,
        tt_metal_sha=harness.tt_metal_sha,
    )
    module = Qwen38TTNNPLE(harness.mesh_device, harness.contract, host, weights, collective_topology=harness.topology)
    module._fused_forward_prepared_lanes = None  # forward_prepared_lanes: the composed chain
    reference = Qwen38PLE(host, Qwen38PLEWeights.from_checkpoint(harness.checkpoint))
    states = {name: module.allocate_lanes_state(lanes) for name in ("chain", "fused")}
    reference_states = [None] * lanes
    generator = torch.Generator().manual_seed(7600 + TP_SIZE)
    try:
        for step in range(len(LANE_TOKENS[0])):
            hidden = torch.randn((lanes, RESIDUAL_WIDTH), generator=generator).to(torch.bfloat16)
            tokens = [LANE_TOKENS[lane][step] for lane in range(lanes)]
            deltas = {}
            for name in ("chain", "fused"):
                residual = harness.upload_sharded(hidden.reshape(1, lanes, RESIDUAL_BRANCHES, HIDDEN_SIZE))
                prepared = module.prepare_lanes_input(tokens, states[name])
                run = fused_ple.ple_lanes_composed if name == "chain" else fused_ple.ple_lanes_fused
                deltas[name] = run(module, residual, prepared, states[name])
                prepared.release()
                ttnn.deallocate(residual)
            assert_shards_equal(deltas["fused"], deltas["chain"], f"PLE lanes delta, step {step}")
            got = harness.download_sharded(deltas["fused"]).reshape(lanes, RESIDUAL_WIDTH)
            errors = []
            for lane in range(lanes):
                token_id = torch.tensor([[tokens[lane]]], dtype=torch.long)
                expected, reference_states[lane] = reference.forward(
                    hidden[lane].reshape(1, 1, RESIDUAL_WIDTH), token_id, reference_states[lane]
                )
                errors.append(_relative(got[lane], expected.reshape(-1)))
            logger.info(
                f"TP{TP_SIZE} fused PLE lanes step {step}: bitwise the chain, delta rel. error vs the oracle "
                f"{', '.join(f'{e:.4f}' for e in errors)}"
            )
            assert max(errors) < 0.02, f"PLE lanes vs the oracle: {errors}"
            for tensor in deltas.values():
                ttnn.deallocate(tensor)
    finally:
        weights.deallocate()
