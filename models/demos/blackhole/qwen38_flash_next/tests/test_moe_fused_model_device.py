# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The fused MoE kernels (``router_tail``, ``shared_expert``, ``moe_post``, ``moe_dense``) on the active model's
serving expert backend (``tp_harness.build_layer``: the all-resident owner at a model off the reference dims, the
hybrid owner's resident slots at the first model's TP1 / TP2) against the MoE's composed chains.

``test_moe_fused_against_chain`` (in ``test_moe_fused_tp_device``) runs on the first model's BF4 group cache and its
CPU oracle; this one builds the layer through the builder the serving chain uses, so it runs at any model: one MoE
layer's weights (with the fused shared expert's concatenated weight), two ``Qwen38TTNNMoE`` instances on them, one with
exactly the case's kernels admitted (``registry.TP_ADMITTED`` and ``moe.FUSED_MOE_TP_SIZES`` patched: this is the proof
an admission rests on) and one with every fused MoE kernel off. The layer outputs must be bitwise equal on every
device, eagerly and on a traced replay. Rows 1 (decode), 5 (the MTP verify) and 32 (the 32-row chunk).

Run (hardware, under /data/tools/tt-hw):
    QWEN38_MODEL=<key> QWEN38_TP=2 QWEN38_FUSED_DEVICE_TEST=1 QWEN38_CHECKPOINT=... QWEN38_CACHE_ROOT=... \\
        pytest models/demos/blackhole/qwen38_flash_next/tests/test_moe_fused_model_device.py
"""

from __future__ import annotations

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, HIDDEN_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn import moe as moe_module
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import registry
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import router_tail as fused_router_tail

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1",
    reason="a device test: set QWEN38_FUSED_DEVICE_TEST=1 on a held 1 x QWEN38_TP mesh",
)

MOE_KERNELS = ("router_tail", "shared_expert", "moe_post", "moe_dense")
# Cumulative, as test_moe_fused_tp_device's cases (each kernel's admission rests on the ones before it).
CASES = {
    "chain": (),  # control: a second composed build must reproduce the reference (the chain is deterministic)
    "router": ("router_tail",),
    "shared": ("router_tail", "shared_expert"),
    "post": ("router_tail", "shared_expert", "moe_post"),
    "dense": ("router_tail", "shared_expert", "moe_post", "moe_dense"),
}
LAYER_INDEX = int(os.environ.get("QWEN38_MOE_TEST_LAYER", "0"))


def _admit(patch, kernels) -> None:
    for name in MOE_KERNELS:
        patch.setitem(registry.TP_ADMITTED, name, frozenset({TP_SIZE}))
        patch.setitem(moe_module.FUSED_MOE_TP_SIZES, name, (TP_SIZE,))
    off = [name for name in MOE_KERNELS if name not in kernels]
    if off:
        patch.setenv("QWEN38_FUSED_OFF", ",".join(off))
    else:
        patch.delenv("QWEN38_FUSED_OFF", raising=False)


def _build(layer, builder, rows, monkeypatch, kernels):
    with monkeypatch.context() as patch:
        _admit(patch, kernels)
        moe = moe_module.Qwen38TTNNMoE(
            builder.mesh_device,
            builder.mesh_contract,
            layer.mlp.weights,
            tt_ccl=builder.tt_ccl,
            collective_topology=builder.collective_topology,
            rows=rows,
            synchronization_policy=moe_module.Qwen38TTNNMoESyncPolicy.RESIDENT_ASYNC,
        )
    flags = (moe._route_tail is moe_module.fused.kernel("router_tail").fused, moe.shared_expert_fused)
    flags += (moe.moe_post_fused, moe.moe_dense_fused)
    return moe, dict(zip(MOE_KERNELS, flags))


def _shards(tensor):
    return [ttnn.to_torch(shard) for shard in ttnn.get_device_tensors(tensor)]


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 4_000_000}], indirect=True)
@pytest.mark.parametrize("rows", [1, 5, 32])
@pytest.mark.parametrize("router_logits", ["bf16", "fp32"])
def test_moe_fused_model_against_chain(tp_harness, monkeypatch, rows, router_logits):
    """``router_logits`` fp32: ``fused/router_tail.FP32_LOGITS`` on for both builds (the router linears' fp32 output,
    every top-k on it: the composed drain and chain against the fused tail on the fp32 shard and moe_dense)."""

    monkeypatch.setattr(fused_router_tail, "FP32_LOGITS", router_logits == "fp32")
    with monkeypatch.context() as patch:
        _admit(patch, MOE_KERNELS)  # the weights load with the concatenated shared weight
        builder, layer = tp_harness.build_layer(LAYER_INDEX)
    assert layer.mlp.weights.shared_gate_up_scalar is not None
    generator = torch.Generator().manual_seed(7100 + rows)
    hidden_host = torch.randn((1, 1, rows, HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
    hidden = tp_harness.upload_sharded(hidden_host)
    with builder.expert_streamer.layer(LAYER_INDEX) as (packed_w0_w1, packed_w2):
        composed, composed_flags = _build(layer, builder, rows, monkeypatch, ())
        assert not any(composed_flags.values()), composed_flags
        assert composed.router_fp32_logits is (router_logits == "fp32")
        want = composed.forward(hidden, packed_w0_w1, packed_w2)
        ttnn.synchronize_device(builder.mesh_device)
        reference = _shards(want.hidden_sharded)
        again = composed.forward(hidden, packed_w0_w1, packed_w2)  # control: the same instance reproduces itself
        ttnn.synchronize_device(builder.mesh_device)
        for device, (g, w) in enumerate(zip(_shards(again.hidden_sharded), reference)):
            per_row = (g != w).reshape(-1, g.shape[-1]).sum(-1).tolist()
            assert not any(per_row), f"chain repeat rows {rows}: device {device} off the first forward (per row {per_row})"
        ttnn.deallocate(again.hidden_sharded)
        for case, kernels in CASES.items():
            fused_moe, flags = _build(layer, builder, rows, monkeypatch, kernels)
            for name in MOE_KERNELS:
                if name == "moe_dense":
                    continue  # its placement may refuse a die (then the four programs serve, with a warning)
                assert flags[name] == (name in kernels), (case, flags)
            with monkeypatch.context() as patch:  # the kernels' own call-time guards read the MoE's admission
                _admit(patch, kernels)
                got = fused_moe.forward(hidden, packed_w0_w1, packed_w2)
                ttnn.synchronize_device(builder.mesh_device)
                for device, (g, w) in enumerate(zip(_shards(got.hidden_sharded), reference)):
                    differ = int((g != w).sum())
                    per_row = (g != w).reshape(-1, g.shape[-1]).sum(-1).tolist()
                    scale = float(w.float().abs().max())
                    worst = float((g.float() - w.float()).abs().max())
                    assert differ == 0, (
                        f"{case} rows {rows}: device {device} has {differ} elements off the chain (per row {per_row}; "
                        f"max |diff| {worst:.4g} of max |chain| {scale:.4g})"
                    )
                ttnn.deallocate(got.hidden_sharded)
                trace = ttnn.begin_trace_capture(builder.mesh_device, cq_id=0)
                try:
                    traced = fused_moe.forward(hidden, packed_w0_w1, packed_w2)
                finally:
                    ttnn.end_trace_capture(builder.mesh_device, trace, cq_id=0)
                try:
                    for _ in range(2):
                        ttnn.execute_trace(builder.mesh_device, trace, cq_id=0, blocking=True)
                        for g, w in zip(_shards(traced.hidden_sharded), reference):
                            assert torch.equal(g, w), f"{case} rows {rows}: traced replay off the chain"
                finally:
                    ttnn.release_trace(builder.mesh_device, trace)
                    ttnn.deallocate(traced.hidden_sharded)
            logger.info(f"TP{TP_SIZE} MoE fused {case} ({flags}) rows {rows} {router_logits} router logits: bitwise the chain, eager and traced")
            fused_moe.release_owned_buffers()
        ttnn.deallocate(want.hidden_sharded)
        composed.release_owned_buffers()
    ttnn.deallocate(hidden)
