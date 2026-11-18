# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""One MoE layer at the process TP (``QWEN38_TP``: 1 on a 1x1 mesh, 2 on the 1x2 400G mesh, 4 on a 1x4 line) against
the CPU oracle ``tt/moe.py`` with BF4-rounded expert weights, for each routed-expert variant:

* ``resident``: the layer's ``4 / TP`` group slots loaded from the topology-free BF4 group cache;
* ``streamed``: two caller-owned slot sets, two layers uploaded into them and alternated through one cached program
  (then a re-upload of the second layer into the first slot set);
* ``host``: the host-routed form (``Qwen38HostRoutedExperts``) with the torch fallback decoding the cache bytes.

Rows: decode (1), the 32-row chunk and the 128-row chunk (``QWEN38_MOE_TEST_ROWS``, default ``1,32,128``).

Run (hardware):  /data/tools/tt-hw -n T4 env QWEN38_TP=2 QWEN38_FUSED_DEVICE_TEST=1 \\
                 QWEN38_CHECKPOINT=/data/models/Qwen3.8-Flash-Next QWEN38_CACHE_ROOT=/data/models/qwen38-cache \\
                 pytest models/demos/blackhole/qwen38_flash_next/tests/test_moe_ep_device.py -s
Run (simulator): add TT_METAL_SIMULATOR=/data/config/libttsim_bh.so (TP1) or libttsim_bh_x2.so (TP2) and
                 QWEN38_MOE_TEST_ROWS=1 (a 128-row chunk is minutes per variant there).
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.checkpoint import Qwen38Checkpoint
from models.demos.blackhole.qwen38_flash_next.tt.moe import Qwen38MoE, Qwen38MoEWeights
from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import (
    BF4GroupCacheIdentity,
    Qwen38BF4GroupCache,
    Qwen38BF4TorchRoutedExperts,
    allocate_group_slots,
    live_ring_size,
    load_layer_groups,
    moe_layer_number,
    upload_layer_into_slots,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (
    FABRIC_CONFIG,
    MESH_SHAPE,
    TP_SIZE,
    Qwen38MeshContract,
    TensorPlacement,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.moe import (
    HIDDEN_SIZE,
    Qwen38HostRoutedExperts,
    Qwen38TTNNMoE,
    Qwen38TTNNMoEWeights,
    allocate_local_combine_output,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1",
    reason="a device test: set QWEN38_FUSED_DEVICE_TEST=1 with the mesh (or the simulator) held",
)

LAYER_INDEX = int(os.environ.get("QWEN38_MOE_TEST_LAYER", "0"))
ROWS = tuple(int(value) for value in os.environ.get("QWEN38_MOE_TEST_ROWS", "1,32,128").split(","))
PCC_FLOOR = 0.98  # pcc_thresholds.json test_moe_tp (the BF16-weight oracle); the BF4 oracle is tighter in practice
RESULTS: list[str] = []


def pcc(actual: torch.Tensor, expected: torch.Tensor) -> float:
    actual, expected = actual.float().flatten(), expected.float().flatten()
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    return float(torch.corrcoef(torch.stack((actual, expected)))[0, 1])


class _Env:
    def __init__(self, mesh, tmp: Path) -> None:
        self.mesh = mesh
        self.checkpoint = Qwen38Checkpoint(
            os.environ.get("QWEN38_CHECKPOINT") or os.environ.get("MODEL_WEIGHTS_DIR") or "/data/models/Qwen3.8-Flash-Next"
        )
        self.contract = Qwen38MeshContract(tuple(int(device) for device in mesh.get_device_ids()))
        cache_root = Path(os.environ.get("QWEN38_CACHE_ROOT", "/data/models/qwen38-cache")) / "caches"
        self.cache = Qwen38BF4GroupCache(cache_root, BF4GroupCacheIdentity.for_ring(live_ring_size(mesh)))
        self.small_cache = tmp
        self.tt_ccl = None
        if TP_SIZE > 1:
            from models.ttt_compat.tt.ccl import TT_CCL

            self.tt_ccl = TT_CCL(mesh)
        self.weights = {}
        self.oracles = {}
        self.fallback = Qwen38BF4TorchRoutedExperts(self.cache)

    def layer_weights(self, layer: int) -> Qwen38TTNNMoEWeights:
        if layer not in self.weights:
            if self.cache.record("backbone", layer) is None:
                pytest.skip(f"the BF4 group cache {self.cache.root} has no backbone layer {layer}")
            self.weights[layer] = Qwen38TTNNMoEWeights.from_checkpoint(
                self.checkpoint,
                None,
                self.mesh,
                self.contract,
                self.small_cache,
                layer_index=layer,
                tt_metal_sha="0" * 40,
            )
        return self.weights[layer]

    def oracle(self, layer: int) -> Qwen38MoE:
        if layer not in self.oracles:
            self.oracles[layer] = Qwen38MoE(Qwen38MoEWeights(self.checkpoint, None, layer_index=layer), bf4_experts=True)
        return self.oracles[layer]

    def moe(self, layer: int, rows: int, combine=None) -> Qwen38TTNNMoE:
        return Qwen38TTNNMoE(
            self.mesh,
            self.contract,
            self.layer_weights(layer),
            tt_ccl=self.tt_ccl,
            rows=rows,
            local_combine_output=combine,
        )

    def upload(self, hidden: torch.Tensor):
        tensor = ttnn.from_torch(
            hidden.reshape(1, 1, -1, HIDDEN_SIZE).to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=MESH_SHAPE, dims=(None, 3)),
        )
        self.contract.validate_tensor(tensor, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        return tensor

    def download(self, tensor) -> torch.Tensor:
        shards = [ttnn.to_torch(shard).float() for shard in ttnn.get_device_tensors(tensor)]
        return torch.cat(shards, dim=3).reshape(-1, HIDDEN_SIZE)


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    if TP_SIZE > 1:
        ttnn.set_fabric_config(
            FABRIC_CONFIG["config"], FABRIC_CONFIG["reliability_mode"], None, FABRIC_CONFIG["fabric_tensix_config"]
        )
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(*MESH_SHAPE), l1_small_size=24576, num_command_queues=2, trace_region_size=0
    )
    try:
        yield _Env(mesh, tmp_path_factory.mktemp("moe-small"))
    finally:
        ttnn.close_mesh_device(mesh)
        if TP_SIZE > 1:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
        if RESULTS:
            logger.info("MoE EP device results:\n" + "\n".join(RESULTS))


def _hidden(rows: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn((rows, HIDDEN_SIZE), generator=generator).to(torch.bfloat16)


def _check(env: _Env, layer: int, rows: int, variant: str, hidden: torch.Tensor, result, seconds: float) -> None:
    got = env.download(result.hidden_sharded)
    expected, routing = env.oracle(layer)(hidden)
    indices = ttnn.to_torch(ttnn.get_device_tensors(result.routing.indices)[0]).to(torch.int64).reshape(rows, -1)
    overlap = min(
        len(set(indices[row].tolist()) & set(routing.indices[row].tolist())) for row in range(rows)
    )  # the worst row's top-10 agreement (a bf16 near-tie may swap one expert)
    score = pcc(got, expected)
    line = (
        f"TP{TP_SIZE} layer {layer} rows {rows:>3} {variant:>9}: PCC {score:.6f}, min top-10 overlap {overlap}/10, "
        f"{seconds:.2f} s"
    )
    RESULTS.append(line)
    logger.info(line)
    for tensor in (result.hidden_sharded, result.routing.scores, result.routing.indices):
        ttnn.deallocate(tensor)
    assert overlap >= 9, line
    assert score >= PCC_FLOOR, line


@pytest.mark.parametrize("rows", ROWS)
def test_moe_ep_resident(env, rows):
    slots = load_layer_groups(env.cache, env.mesh, env.contract, "backbone", LAYER_INDEX)
    moe = env.moe(LAYER_INDEX, rows)
    hidden = _hidden(rows, 4000 + rows)
    device_hidden = env.upload(hidden)
    try:
        started = time.monotonic()
        result = moe.forward(device_hidden, *slots, return_routing=True)
        ttnn.synchronize_device(env.mesh)
        _check(env, LAYER_INDEX, rows, "resident", hidden, result, time.monotonic() - started)
    finally:
        ttnn.deallocate(device_hidden)
        moe.release_owned_buffers()
        for tensor in slots[0] + slots[1]:
            ttnn.deallocate(tensor)


@pytest.mark.parametrize("rows", ROWS)
def test_moe_ep_streamed(env, rows):
    """Two caller-owned slot sets with the resident spec, two layers' experts alternated through one cached program
    (the prefill double buffer's pattern), then the second layer re-uploaded into the first set (a stale-content check:
    the slot must now compute the second layer)."""

    layers = (LAYER_INDEX, LAYER_INDEX + 1)
    slot_sets = (allocate_group_slots(env.mesh, env.contract), allocate_group_slots(env.mesh, env.contract))
    combine = allocate_local_combine_output(env.mesh, env.contract, rows if rows <= 32 else 128)
    instances = {layer: env.moe(layer, rows, combine) for layer in layers}
    try:
        for layer, slots in zip(layers, slot_sets):
            upload_layer_into_slots(env.cache, "backbone", layer, slots, cq_id=0)
        for step, (layer, slots) in enumerate(((layers[0], 0), (layers[1], 1), (layers[1], 0))):
            if step == 2:
                upload_layer_into_slots(env.cache, "backbone", layer, slot_sets[slots], cq_id=0)
            hidden = _hidden(rows, 5000 + 10 * rows + step)
            device_hidden = env.upload(hidden)
            started = time.monotonic()
            result = instances[layer].forward(device_hidden, *slot_sets[slots], return_routing=True)
            ttnn.synchronize_device(env.mesh)
            ttnn.deallocate(device_hidden)
            _check(env, layer, rows, f"stream{'AB'[slots]}", hidden, result, time.monotonic() - started)
    finally:
        for moe in instances.values():
            moe.release_owned_buffers()
        ttnn.deallocate(combine)
        for slots in slot_sets:
            for tensor in slots[0] + slots[1]:
                ttnn.deallocate(tensor)


@pytest.mark.parametrize("rows", ROWS)
def test_moe_ep_host_routed(env, rows):
    moe = env.moe(LAYER_INDEX, rows)
    hidden = _hidden(rows, 6000 + rows)
    device_hidden = env.upload(hidden)
    calls = []

    def routed(layer, hidden_rows, indices, scores, out=None):
        calls.append((layer, tuple(hidden_rows.shape), tuple(indices.shape)))
        return env.fallback.routed(layer, hidden_rows, indices, scores, out=out)

    try:
        started = time.monotonic()
        experts = Qwen38HostRoutedExperts(moe_layer_number("backbone", LAYER_INDEX), routed)
        result = moe.forward(device_hidden, experts, return_routing=True)
        ttnn.synchronize_device(env.mesh)
        _check(env, LAYER_INDEX, rows, "host", hidden, result, time.monotonic() - started)
        assert calls == [(LAYER_INDEX, (rows, HIDDEN_SIZE), (rows, 10))], calls
    finally:
        ttnn.deallocate(device_hidden)
        moe.release_owned_buffers()
