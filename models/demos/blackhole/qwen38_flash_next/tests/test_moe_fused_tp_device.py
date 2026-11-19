# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The fused MoE kernels (``router_tail``, ``shared_expert``, ``moe_post``, ``moe_dense``) on the process's mesh
(``MESH_SHAPE``) against the MoE's composed chains: one MoE layer built twice on the same weights, once with the
kernels admitted at this width (``registry.TP_ADMITTED`` and ``moe.FUSED_MOE_TP_SIZES`` patched to admit the case's
kernels, whatever the production tables say: this is the proof an admission rests on) and once with every fused MoE
kernel off; the layer outputs must be bitwise equal on every device, and both match the BF4 CPU oracle (PCC).

Variants: resident (the layer's group slots; ``moe_compute`` group calls into one combine buffer) and host-routed
(the CPU-offloaded layers' form: router + shared expert on the device, the routed sum from the torch fallback).
Rows 1 (decode) and 32 (the 32-row chunk). ``QWEN38_MOE_FUSED_TIMING=1`` also logs the traced device time of both
builds' forward.

Run (hardware, under /data/tools/tt-hw; the oracles come from test_moe_ep_device's cache):
    QWEN38_TP=2 QWEN38_FUSED_DEVICE_TEST=1 QWEN38_CHECKPOINT=/data/models/Qwen3.8-Flash-Next \\
    QWEN38_CACHE_ROOT=/data/models/qwen38-cache pytest .../tests/test_moe_fused_tp_device.py -s
"""

from __future__ import annotations

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.test_moe_ep_device import (
    _seeds,
    device_test,
    env,  # noqa: F401 (the module-scoped mesh fixture)
    oracle_case,
    pcc,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import moe as moe_module
from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import load_layer_groups, moe_layer_number
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import registry
from models.demos.blackhole.qwen38_flash_next.ttnn.moe import Qwen38HostRoutedExperts

MOE_KERNELS = ("router_tail", "shared_expert", "moe_post", "moe_dense")
# Cumulative, so each case's traced time against the previous one is that kernel's own gain (router alone: the
# baseline the shared expert's admission is measured against).
CASES = {
    "router": ("router_tail",),
    "shared": ("router_tail", "shared_expert"),
    "post": ("router_tail", "shared_expert", "moe_post"),
    "dense": ("router_tail", "shared_expert", "moe_post", "moe_dense"),
}


def _build(env, layer, rows, monkeypatch, kernels):
    """The layer's MoE with exactly ``kernels`` of the fused MoE kernels admitted at this width."""

    with monkeypatch.context() as patch:
        for name in MOE_KERNELS:  # admitted at this width; the case's others switched off
            patch.setitem(registry.TP_ADMITTED, name, frozenset({4, TP_SIZE}))
            patch.setitem(moe_module.FUSED_MOE_TP_SIZES, name, (4, TP_SIZE))
        patch.setenv("QWEN38_FUSED_OFF", ",".join(name for name in MOE_KERNELS if name not in kernels))
        # the model's resident decode policy (no host fences: the build is traced below)
        moe = moe_module.Qwen38TTNNMoE(
            env.mesh,
            env.contract,
            env.layer_weights(layer),
            tt_ccl=env.tt_ccl,
            rows=rows,
            synchronization_policy=moe_module.Qwen38TTNNMoESyncPolicy.RESIDENT_ASYNC,
        )
    flags = (moe._route_tail is moe_module.fused.kernel("router_tail").fused, moe.shared_expert_fused)
    flags += (moe.moe_post_fused, moe.moe_dense_fused)
    return moe, dict(zip(MOE_KERNELS, flags))


def _weights_with_fused_shared(env, layer, monkeypatch):
    """The layer's weights with the concatenated shared weight uploaded (the fused shared expert's operand)."""

    if layer not in env.weights:
        with monkeypatch.context() as patch:
            patch.setitem(registry.TP_ADMITTED, "shared_expert", frozenset({4, TP_SIZE}))
            patch.setitem(moe_module.FUSED_MOE_TP_SIZES, "shared_expert", (4, TP_SIZE))
            patch.delenv("QWEN38_FUSED_OFF", raising=False)
            env.layer_weights(layer)
    assert env.weights[layer].shared_gate_up_scalar is not None


def _traced_us(mesh, run, replays: int = 20) -> float:
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        result = run()
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
    started = time.perf_counter()
    for _ in range(replays):
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh)
    elapsed = (time.perf_counter() - started) * 1e6 / replays
    ttnn.release_trace(mesh, trace)
    ttnn.deallocate(result.hidden_sharded)
    return elapsed


def _shards(tensor):
    return [ttnn.to_torch(shard) for shard in ttnn.get_device_tensors(tensor)]


@device_test
@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("variant", ["resident", "host"])
@pytest.mark.parametrize("rows", [1, 32])
def test_moe_fused_against_chain(env, monkeypatch, rows, variant, case):  # noqa: F811
    kernels = CASES[case]
    ((layer, seed),) = _seeds("resident" if variant == "resident" else "host", rows)
    oracle = oracle_case(layer, rows, seed)
    _weights_with_fused_shared(env, layer, monkeypatch)
    fused_moe, flags = _build(env, layer, rows, monkeypatch, kernels)
    composed_moe, composed_flags = _build(env, layer, rows, monkeypatch, ())
    for name in kernels:  # the kernels' own call-time guards read the MoE's admission
        monkeypatch.setitem(moe_module.FUSED_MOE_TP_SIZES, name, (4, TP_SIZE))
    assert not any(composed_flags.values()), composed_flags
    for name in MOE_KERNELS:
        if name == "moe_dense":
            continue  # its placement may refuse a die (then the four programs serve, with a warning)
        assert flags[name] == (name in kernels), flags
    slots = load_layer_groups(env.cache, env.mesh, env.contract, "backbone", layer) if variant == "resident" else None
    owned = []
    try:
        hidden = env.upload(oracle["hidden"])
        owned.append(hidden)

        def experts():
            if slots is not None:
                return slots
            return (Qwen38HostRoutedExperts(moe_layer_number("backbone", layer), env.fallback.routed),)

        results = {}
        for name, moe in (("composed", composed_moe), ("fused", fused_moe)):
            result = moe.forward(hidden, *experts())
            ttnn.synchronize_device(env.mesh)
            results[name] = result.hidden_sharded
            owned.append(result.hidden_sharded)
        for device, (got, want) in enumerate(zip(_shards(results["fused"]), _shards(results["composed"]))):
            differ = int((got != want).sum())
            assert differ == 0, f"{case} {variant} rows {rows}: device {device} has {differ} elements off the chain"
        score = pcc(env.download(results["fused"]), oracle["expected"])
        logger.info(f"TP{TP_SIZE} MoE fused {case} ({flags}) {variant} rows {rows}: bitwise the chain, PCC {score:.6f}")
        assert score >= 0.98

        if variant == "resident":
            # trace reuse: the fused build captured once and replayed, still the chain's values
            trace = ttnn.begin_trace_capture(env.mesh, cq_id=0)
            try:
                traced = fused_moe.forward(hidden, *experts())
            finally:
                ttnn.end_trace_capture(env.mesh, trace, cq_id=0)
            owned.append(traced.hidden_sharded)
            try:
                for _ in range(2):
                    ttnn.execute_trace(env.mesh, trace, cq_id=0, blocking=True)
                    for got, want in zip(_shards(traced.hidden_sharded), _shards(results["composed"])):
                        assert torch.equal(got, want), f"{case} rows {rows}: traced replay off the chain"
            finally:
                ttnn.release_trace(env.mesh, trace)
            if os.environ.get("QWEN38_MOE_FUSED_TIMING") == "1":
                composed_us = _traced_us(env.mesh, lambda: composed_moe.forward(hidden, *experts()))
                fused_us = _traced_us(env.mesh, lambda: fused_moe.forward(hidden, *experts()))
                logger.info(
                    f"TP{TP_SIZE} MoE {case} rows {rows} traced layer: composed {composed_us:.1f} us, "
                    f"fused {fused_us:.1f} us"
                )
    finally:
        for tensor in owned:
            ttnn.deallocate(tensor)
        fused_moe.release_owned_buffers()
        composed_moe.release_owned_buffers()
        if slots is not None:
            for tensor in slots[0] + slots[1]:
                ttnn.deallocate(tensor)
