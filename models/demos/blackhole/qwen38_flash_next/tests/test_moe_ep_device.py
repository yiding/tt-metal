# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""One MoE layer at the process TP (``QWEN38_TP``: 1 on a 1x1 mesh, 2 on the 1x2 400G mesh, 4 on a 1x4 line) against
the CPU oracle ``tt/moe.py`` with BF4-rounded expert weights, for each routed-expert variant:

* ``resident``: the layer's weight slots loaded from the topology's BF4 cache (``bf4.routed_expert_cache``: the
  128-expert group cache at TP4, the 256-expert pair cache at TP1 / TP2 unless ``QWEN38_MOE_EXPERTS_PER_CALL=128``);
* ``streamed``: two caller-owned slot sets of that width, two layers uploaded into them and alternated through one
  cached program (then a re-upload of the second layer into the first slot set);
* ``host``: the host-routed form (``Qwen38HostRoutedExperts``) with the torch fallback decoding the cache bytes;
* ``wide`` (TP1 / TP2; U14, U16): 256-expert weight slots uploaded straight from the pair cache against the 128-expert
  group slots from the group cache, bitwise, resident and re-uploaded (two layers through one slot set).

Rows: decode (1), the 32-row chunk and the 128-row chunk (``QWEN38_MOE_TEST_ROWS``, default ``1,32,128``).

Run (hardware):  /data/tools/tt-hw -n T4 env QWEN38_TP=2 QWEN38_FUSED_DEVICE_TEST=1 \\
                 QWEN38_CHECKPOINT=/data/models/Qwen3.8-Flash-Next QWEN38_CACHE_ROOT=/data/models/qwen38-cache \\
                 pytest models/demos/blackhole/qwen38_flash_next/tests/test_moe_ep_device.py -s
Run (simulator): add TT_METAL_SIMULATOR=/data/config/libttsim_bh.so (TP1) or libttsim_bh_x2.so (TP2) and
                 QWEN38_MOE_TEST_ROWS=1 (a 128-row chunk is minutes per variant there).

The CPU oracle is slow (minutes for 128 rows), so its results are cached under ``QWEN38_MOE_ORACLE_DIR`` (default
``<cache root>/test-oracles``, TP-independent): compute them first without the hardware lock with
``QWEN38_MOE_ORACLE_ONLY=1 pytest ...::test_moe_ep_prepare_oracles``.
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
from models.demos.blackhole.qwen38_flash_next.ttnn import bf4_pack
from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import (
    BF4GroupCacheIdentity,
    Qwen38BF4GroupCache,
    Qwen38BF4TorchRoutedExperts,
    allocate_expert_slots,
    live_ring_size,
    load_layer_groups,
    moe_layer_number,
    routed_expert_cache,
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

ORACLE_ONLY = os.environ.get("QWEN38_MOE_ORACLE_ONLY") == "1"
device_test = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1" or ORACLE_ONLY,
    reason="a device test: set QWEN38_FUSED_DEVICE_TEST=1 with the mesh (or the simulator) held",
)

LAYER_INDEX = int(os.environ.get("QWEN38_MOE_TEST_LAYER", "0"))
ROWS = tuple(int(value) for value in os.environ.get("QWEN38_MOE_TEST_ROWS", "1,32,128").split(","))
CACHE_ROOT = Path(os.environ.get("QWEN38_CACHE_ROOT", "/data/models/qwen38-cache"))
ORACLE_DIR = Path(os.environ.get("QWEN38_MOE_ORACLE_DIR", CACHE_ROOT / "test-oracles"))


def _seeds(variant: str, rows: int) -> tuple[tuple[int, int], ...]:
    """The (layer, seed) cases of one variant at ``rows``."""

    if variant == "resident":
        return ((LAYER_INDEX, 4000 + rows),)
    if variant == "streamed":
        return tuple((LAYER_INDEX + (step > 0), 5000 + 10 * rows + step) for step in range(3))
    return ((LAYER_INDEX, 6000 + rows),)


_ORACLES: dict = {}


def _checkpoint() -> Qwen38Checkpoint:
    return Qwen38Checkpoint(
        os.environ.get("QWEN38_CHECKPOINT") or os.environ.get("MODEL_WEIGHTS_DIR") or "/data/models/Qwen3.8-Flash-Next"
    )


def oracle_case(layer: int, rows: int, seed: int) -> dict:
    """The input rows, the BF4 oracle's output and its top-10 for one case (computed once, cached on disk)."""

    path = ORACLE_DIR / f"moe-L{layer:02d}-R{rows}-S{seed}.pt"
    if path.exists():
        return torch.load(path)
    if layer not in _ORACLES:
        _ORACLES[layer] = Qwen38MoE(
            Qwen38MoEWeights(_checkpoint(), None, layer_index=layer, tp_size=1), bf4_experts=True
        )
    hidden = _hidden(rows, seed)
    expected, routing = _ORACLES[layer](hidden)
    case = {"hidden": hidden, "expected": expected.float(), "indices": routing.indices}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(case, path)
    return case


@pytest.mark.skipif(not ORACLE_ONLY, reason="set QWEN38_MOE_ORACLE_ONLY=1 to precompute the oracles (no device)")
@pytest.mark.parametrize("rows", ROWS)
def test_moe_ep_prepare_oracles(rows):
    for variant in ("resident", "streamed", "host"):
        for layer, seed in _seeds(variant, rows):
            case = oracle_case(layer, rows, seed)
            assert tuple(case["expected"].shape) == (rows, HIDDEN_SIZE)


PCC_FLOOR = 0.98  # pcc_thresholds.json test_moe_tp (the BF16-weight oracle); the BF4 oracle is tighter in practice
RESULTS: list[str] = []


def pcc(actual: torch.Tensor, expected: torch.Tensor) -> float:
    actual, expected = actual.float().flatten(), expected.float().flatten()
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    return float(torch.corrcoef(torch.stack((actual, expected)))[0, 1])


class _Env:
    def __init__(self, mesh, tmp: Path) -> None:
        self.mesh = mesh
        self.checkpoint = _checkpoint()
        self.contract = Qwen38MeshContract(tuple(int(device) for device in mesh.get_device_ids()))
        ring = live_ring_size(mesh)
        # the topology's cache (pairs at TP1 / TP2 by default) and the 128-expert group cache (the reference layout)
        self.cache = routed_expert_cache(CACHE_ROOT / "caches", TP_SIZE, ring)
        self.group_cache = Qwen38BF4GroupCache(CACHE_ROOT / "caches", BF4GroupCacheIdentity.for_ring(ring))
        logger.info(f"TP{TP_SIZE}: BF4 {self.cache.layout} cache {self.cache.root}")
        self.small_cache = tmp
        self.tt_ccl = None
        if TP_SIZE > 1:
            from models.ttt_compat.tt.ccl import TT_CCL

            self.tt_ccl = TT_CCL(mesh)
        self.weights = {}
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


def _check(env: _Env, layer: int, rows: int, variant: str, case: dict, result, seconds: float) -> None:
    got = env.download(result.hidden_sharded)
    expected = case["expected"]
    indices = ttnn.to_torch(ttnn.get_device_tensors(result.routing.indices)[0]).to(torch.int64).reshape(rows, -1)
    overlap = min(
        len(set(indices[row].tolist()) & set(case["indices"][row].tolist())) for row in range(rows)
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


@device_test
@pytest.mark.parametrize("rows", ROWS)
def test_moe_ep_resident(env, rows):
    ((layer, seed),) = _seeds("resident", rows)
    case = oracle_case(layer, rows, seed)
    slots = load_layer_groups(env.cache, env.mesh, env.contract, "backbone", layer)
    moe = env.moe(layer, rows)
    device_hidden = env.upload(case["hidden"])
    try:
        started = time.monotonic()
        result = moe.forward(device_hidden, *slots, return_routing=True)
        ttnn.synchronize_device(env.mesh)
        _check(env, layer, rows, "resident", case, result, time.monotonic() - started)
    finally:
        ttnn.deallocate(device_hidden)
        moe.release_owned_buffers()
        for tensor in slots[0] + slots[1]:
            ttnn.deallocate(tensor)


@device_test
@pytest.mark.parametrize("rows", ROWS)
def test_moe_ep_streamed(env, rows):
    """Two caller-owned slot sets with the resident spec, two layers' experts alternated through one cached program
    (the prefill double buffer's pattern), then the second layer re-uploaded into the first set (a stale-content check:
    the slot must now compute the second layer)."""

    cases = [(layer, oracle_case(layer, rows, seed)) for layer, seed in _seeds("streamed", rows)]
    layers = (LAYER_INDEX, LAYER_INDEX + 1)
    width = env.cache.shard_experts
    slot_sets = tuple(allocate_expert_slots(env.mesh, env.contract, experts=width) for _ in range(2))
    combine = allocate_local_combine_output(env.mesh, env.contract, rows if rows <= 32 else 128)
    instances = {layer: env.moe(layer, rows, combine) for layer in layers}
    try:
        for layer, slots in zip(layers, slot_sets):
            upload_layer_into_slots(env.cache, "backbone", layer, slots, cq_id=0)
        for step, slots in enumerate((0, 1, 0)):
            layer, case = cases[step]
            if step == 2:
                upload_layer_into_slots(env.cache, "backbone", layer, slot_sets[slots], cq_id=0)
            device_hidden = env.upload(case["hidden"])
            started = time.monotonic()
            result = instances[layer].forward(device_hidden, *slot_sets[slots], return_routing=True)
            ttnn.synchronize_device(env.mesh)
            ttnn.deallocate(device_hidden)
            _check(env, layer, rows, f"stream{'AB'[slots]}", case, result, time.monotonic() - started)
    finally:
        for moe in instances.values():
            moe.release_owned_buffers()
        ttnn.deallocate(combine)
        for slots in slot_sets:
            for tensor in slots[0] + slots[1]:
                ttnn.deallocate(tensor)


@device_test
@pytest.mark.skipif(TP_SIZE == 4, reason="TP4 holds one 128-expert group per card")
@pytest.mark.parametrize("rows", ROWS)
def test_moe_ep_wide_slots_match_group_slots(env, rows):
    """U14 / U16: one layer's MoE with 256-expert weight slots (``512 / TP / 256`` moe_compute calls) uploaded straight
    from the pair cache is bitwise the same layer with 128-expert group slots (``4 / TP`` calls) from the group cache,
    for two layers uploaded in turn into one wide slot set (the streamed prefill's re-upload), and within the BF4
    oracle's PCC floor."""

    if env.cache.layout != "pairs":
        pytest.skip(f"the topology cache is the {env.cache.layout} layout (QWEN38_MOE_EXPERTS_PER_CALL)")
    layers = (LAYER_INDEX, LAYER_INDEX + 1)
    wide = allocate_expert_slots(env.mesh, env.contract, experts=256)
    combine = allocate_local_combine_output(env.mesh, env.contract, rows if rows <= 32 else 128)
    instances = {layer: env.moe(layer, rows, combine) for layer in layers}
    try:
        for step, layer in enumerate(layers + (LAYER_INDEX,)):
            case = oracle_case(layer, rows, 5000 + 10 * rows + 1 if step == 1 else 4000 + rows)
            groups = load_layer_groups(env.group_cache, env.mesh, env.contract, "backbone", layer)
            started = time.monotonic()
            upload_layer_into_slots(env.cache, "backbone", layer, wide, cq_id=0)
            ttnn.synchronize_device(env.mesh)
            upload_seconds = time.monotonic() - started
            outputs = {}
            for name, slots in (("groups", groups), ("wide", wide)):
                device_hidden = env.upload(case["hidden"])
                result = instances[layer].forward(device_hidden, *slots, return_routing=True)
                ttnn.synchronize_device(env.mesh)
                ttnn.deallocate(device_hidden)
                outputs[name] = env.download(result.hidden_sharded)
                if name == "wide":
                    _check(env, layer, rows, "wide", case, result, upload_seconds)
                else:
                    for tensor in (result.hidden_sharded, result.routing.scores, result.routing.indices):
                        ttnn.deallocate(tensor)
            for tensor in groups[0] + groups[1]:
                ttnn.deallocate(tensor)
            differing = int((outputs["wide"] != outputs["groups"]).sum())
            line = f"TP{TP_SIZE} layer {layer} rows {rows:>3} wide vs groups: {differing} differing elements"
            RESULTS.append(line)
            logger.info(line)
            assert torch.equal(outputs["wide"], outputs["groups"]), line
    finally:
        for moe in instances.values():
            moe.release_owned_buffers()
        ttnn.deallocate(combine)
        for tensor in wide[0] + wide[1]:
            ttnn.deallocate(tensor)


@device_test
@pytest.mark.parametrize("rows", ROWS)
def test_moe_ep_host_routed(env, rows):
    ((layer, seed),) = _seeds("host", rows)
    case = oracle_case(layer, rows, seed)
    moe = env.moe(layer, rows)
    device_hidden = env.upload(case["hidden"])
    calls = []

    def routed(layer, hidden_rows, indices, scores, out=None):
        calls.append((layer, tuple(hidden_rows.shape), tuple(indices.shape)))
        return env.fallback.routed(layer, hidden_rows, indices, scores, out=out)

    try:
        started = time.monotonic()
        experts = Qwen38HostRoutedExperts(moe_layer_number("backbone", layer), routed)
        result = moe.forward(device_hidden, experts, return_routing=True)
        ttnn.synchronize_device(env.mesh)
        _check(env, layer, rows, "host", case, result, time.monotonic() - started)
        assert calls == [(layer, (rows, HIDDEN_SIZE), (rows, 10))], calls
    finally:
        ttnn.deallocate(device_hidden)
        moe.release_owned_buffers()


@pytest.mark.skipif(os.environ.get("QWEN38_MOE_TIMING") != "1", reason="set QWEN38_MOE_TIMING=1 for the timings")
@device_test
def test_moe_ep_timing(env):
    """Opt-in timings (logged, not asserted): one layer's upload into group slots (the prefill streamer's write),
    and one MoE layer's eager forward per variant at decode rows, with a host-routed callable that returns zeros so
    only the device work, the readback and the write-back are timed."""

    iterations = int(os.environ.get("QWEN38_MOE_TIMING_ITERATIONS", "20"))
    slots = allocate_expert_slots(env.mesh, env.contract, experts=env.cache.shard_experts)
    lines = []
    try:
        per_card = sum(bf4_pack.group_shard_bytes(ring_size=env.cache.identity.ring_size).values()) * (4 // TP_SIZE)
        for layer in (LAYER_INDEX, LAYER_INDEX + 1, LAYER_INDEX + 2, LAYER_INDEX + 1):
            env.cache.host_shards("backbone", layer)  # the mmap and host tensors exist before the clock starts
            ttnn.synchronize_device(env.mesh)
            started = time.monotonic()
            upload_layer_into_slots(env.cache, "backbone", layer, slots)
            ttnn.synchronize_device(env.mesh)
            seconds = time.monotonic() - started
            lines.append(
                f"upload layer {layer} ({env.cache.layout}): {per_card / 1e6:.0f} MB/card in {seconds * 1e3:.1f} ms"
            )
            lines[-1] += f" = {per_card / seconds / 1e9:.1f} GB/s per card"

        def zeros(layer, hidden, indices, scores, out=None):
            return torch.zeros(hidden.shape[0], HIDDEN_SIZE)

        for rows in tuple(int(v) for v in os.environ.get("QWEN38_MOE_TIMING_ROWS", "1,32").split(",")):
            case = {"hidden": _hidden(rows, 7000 + rows)}
            moe = env.moe(LAYER_INDEX + 1, rows)
            device_hidden = env.upload(case["hidden"])
            try:
                for variant, packed in (
                    ("resident", slots),
                    ("host", (Qwen38HostRoutedExperts(LAYER_INDEX + 1, zeros), None)),
                ):
                    for _warm in range(2):
                        ttnn.deallocate(moe.forward(device_hidden, *packed).hidden_sharded)
                    ttnn.synchronize_device(env.mesh)
                    started = time.monotonic()
                    for _ in range(iterations):
                        ttnn.deallocate(moe.forward(device_hidden, *packed).hidden_sharded)
                        ttnn.synchronize_device(env.mesh)
                    synced = (time.monotonic() - started) / iterations
                    started = time.monotonic()
                    for _ in range(iterations):
                        ttnn.deallocate(moe.forward(device_hidden, *packed).hidden_sharded)
                    ttnn.synchronize_device(env.mesh)
                    pipelined = (time.monotonic() - started) / iterations
                    lines.append(
                        f"forward rows {rows} {variant}: {synced * 1e3:.2f} ms synchronized, "
                        f"{pipelined * 1e3:.2f} ms enqueued back to back"
                    )
            finally:
                ttnn.deallocate(device_hidden)
                moe.release_owned_buffers()
    finally:
        for tensor in slots[0] + slots[1]:
            ttnn.deallocate(tensor)
    RESULTS.extend(f"TP{TP_SIZE} timing: {line}" for line in lines)
    for line in lines:
        logger.info(f"TP{TP_SIZE} timing: {line}")
