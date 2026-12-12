# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""M5 C2 expert cache device programs (``fused/expert_cache``) and the upload path (``ttnn/expert_cache``).

- ``remap``: bitwise vs torch, rows 1/5/10/32 in the drain-core L1 shard and 128 in DRAM; rows with several uncached
  experts (all on the never-local sentinel), all-miss and all-hit rows, a just-invalidated expert; a table rewritten
  between trace replays is seen by the next replay.
- ``slot_copy``: random bytes staged into chosen slots per card, the rest of the slot untouched, bitwise.
- ``ExpertStager``: experts uploaded one by one into permuted slots equal the C1 builder's slot bytes.

Run:  QWEN38_FUSED_DEVICE_TEST=1 QWEN38_TP=2 pytest models/demos/blackhole/qwen38_flash_next/tests/test_expert_cache_device.py
"""

import os

import numpy as np
import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    assert_tensors_equal,
    download_replica,
    upload,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import expert_cache as ec
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE, replicate_tensor_2d_mesh_mapper
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import expert_cache as kernels

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held 1 x QWEN38_TP mesh"
)

PARAMS = {
    **DEVICE_PARAMS,
    **({"fabric_config": None, "reliability_mode": None, "fabric_tensix_config": None} if TP_SIZE == 1 else {}),
    "trace_region_size": 2_000_000,
}
DRAIN = ttnn.CoreCoord(1, 1)


def _routing_config(rows: int, where: str):
    if where == "dram":
        return ttnn.DRAM_MEMORY_CONFIG
    core = ttnn.CoreRangeSet({ttnn.CoreRange(DRAIN, DRAIN)})
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(core, [rows, kernels.TOP_K], ttnn.ShardOrientation.ROW_MAJOR),
    )


def _table(rng: np.random.Generator, slots: int) -> tuple[np.ndarray, list[dict[int, int]]]:
    """A [48, 512] table: per layer a random cached set (at most ``slots`` per card) in random slots."""

    per = ec.experts_per_card(TP_SIZE)
    rows, maps = [], []
    for layer in range(ec.MOE_LAYERS):
        slot_of = {}
        for d in range(TP_SIZE):
            count = int(rng.integers(0, slots + 1)) if layer else slots  # layer 0 full
            experts = rng.choice(per, size=count, replace=False) + d * per
            for e, s in zip(experts.tolist(), rng.permutation(slots)[:count].tolist()):
                slot_of[int(e)] = int(s)
        rows.append(ec.table_row(slot_of, TP_SIZE))
        maps.append(slot_of)
    return np.stack(rows), maps


def _upload_table(mesh, table: np.ndarray):
    return upload(mesh, torch.from_numpy(table.astype(np.int32)), ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT)


def _indices(rng: np.random.Generator, rows: int, slot_of: dict[int, int]) -> np.ndarray:
    """Distinct top-10 rows, including an all-hit row, an all-miss row and rows with several misses."""

    cached = sorted(slot_of)
    uncached = sorted(set(range(ec.ROUTED_EXPERTS)) - set(cached))
    out = np.stack([rng.choice(ec.ROUTED_EXPERTS, size=kernels.TOP_K, replace=False) for _ in range(rows)])
    if len(cached) >= kernels.TOP_K:
        out[0] = rng.choice(cached, size=kernels.TOP_K, replace=False)  # all hit
    if rows > 1:
        out[1] = rng.choice(uncached, size=kernels.TOP_K, replace=False)  # all miss: ten sentinels
    if rows > 2 and len(cached) >= 3:
        out[2, :3] = rng.choice(cached, size=3, replace=False)
        rest = rng.choice(sorted(set(uncached)), size=kernels.TOP_K - 3, replace=False)
        out[2, 3:] = rest
    return out.astype(np.int32)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [PARAMS], indirect=True)
@pytest.mark.parametrize("rows,where", [(1, "l1"), (5, "l1"), (10, "l1"), (32, "l1"), (128, "dram"), (10, "dram")])
def test_remap_bitwise(mesh_device, rows, where):
    rng = np.random.default_rng(7 + rows)
    table, maps = _table(rng, 128)
    table_dev = _upload_table(mesh_device, table)
    owned = [table_dev]
    try:
        for layer in (0, 17, 47):
            idx = _indices(rng, rows, maps[layer])
            indices = upload(
                mesh_device,
                torch.from_numpy(idx).reshape(1, rows, kernels.TOP_K),
                ttnn.uint16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=_routing_config(rows, where),
            )
            out = kernels.remap(indices, table_dev, layer)
            owned += [indices, out]
            got = download_replica(out).to(torch.int64).reshape(rows, kernels.TOP_K) & 0xFFFF
            want = kernels.remap_reference(torch.from_numpy(idx), torch.from_numpy(table.astype(np.int64)), layer)
            assert_tensors_equal(got, want, f"remap rows {rows} {where} layer {layer}")
            # the semantics: hits are d*256+slot, misses the home card's sentinel (never local at any K <= 255)
            for r in range(rows):
                for k in range(kernels.TOP_K):
                    e, v = int(idx[r, k]), int(got[r, k])
                    d = ec.home_card(e, TP_SIZE)
                    if e in maps[layer]:
                        assert v == d * 256 + maps[layer][e]
                    else:
                        assert v == ec.sentinel_id(d) and v % 256 == 255
            # the input (the host readback's source) keeps the original ids
            back = download_replica(indices).to(torch.int64).reshape(rows, kernels.TOP_K) & 0xFFFF
            assert torch.equal(back, torch.from_numpy(idx).long())
    finally:
        for t in owned:
            ttnn.deallocate(t)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [PARAMS], indirect=True)
def test_remap_table_rewrite_seen_by_trace_replay(mesh_device):
    """A traced remap reads the table at replay time: invalidate a routed expert, replay, re-admit it in another slot,
    replay."""

    rows, layer = 5, 9
    rng = np.random.default_rng(99)
    table, maps = _table(rng, 64)
    slot_of = dict(maps[layer])
    hit = next(iter(slot_of))
    idx = _indices(rng, rows, slot_of)
    idx[3, 0] = hit
    idx[3, 1:] = [e for e in range(ec.ROUTED_EXPERTS) if e not in idx[3, :1] and e != hit][: kernels.TOP_K - 1]
    table_dev = _upload_table(mesh_device, table)
    indices = upload(
        mesh_device,
        torch.from_numpy(idx).reshape(1, rows, kernels.TOP_K),
        ttnn.uint16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=_routing_config(rows, "l1"),
    )
    out = kernels.remap(indices, table_dev, layer)  # compile + plan outside the capture
    trace = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    kernels.remap(indices, table_dev, layer, out=out)
    ttnn.end_trace_capture(mesh_device, trace, cq_id=0)
    try:
        versions = []
        invalid = dict(slot_of)
        del invalid[hit]
        moved = dict(invalid)
        moved[hit] = max(64, 1 + max(slot_of.values()))  # a fresh slot
        for version in (slot_of, invalid, moved):
            table[layer] = ec.table_row(version, TP_SIZE)
            host = ttnn.from_torch(
                torch.from_numpy(table.astype(np.int32)),
                dtype=ttnn.uint16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
            )
            ttnn.copy_host_to_device_tensor(host, table_dev, cq_id=0)
            ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=True)
            got = download_replica(out).to(torch.int64).reshape(rows, kernels.TOP_K) & 0xFFFF
            want = kernels.remap_reference(torch.from_numpy(idx), torch.from_numpy(table.astype(np.int64)), layer)
            assert_tensors_equal(got, want, "replayed remap")
            versions.append(int(got[3, 0]))
        d = ec.home_card(hit, TP_SIZE)
        assert versions == [d * 256 + slot_of[hit], ec.sentinel_id(d), d * 256 + moved[hit]]
    finally:
        ttnn.release_trace(mesh_device, trace)
        for t in (indices, out, table_dev):
            ttnn.deallocate(t)


def _shard_bytes(tensor) -> list[torch.Tensor]:
    from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import _writable_bytes

    host = ttnn.from_device(tensor)
    return [
        _writable_bytes(np.from_dlpack(host.host_buffer().get_shard(ttnn.MeshCoordinate(0, d)))).clone()
        for d in range(TP_SIZE)
    ]


def _random_slot_tensor(mesh, staged: int, name: str, rng: torch.Generator):
    from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import (
        _stamp_expert_sharded,
        _writable_bytes,
        expert_slot_shapes,
        expert_weight_memory_configs,
        live_ring_size,
    )

    shapes = expert_slot_shapes(ring_size=live_ring_size(mesh), experts=staged)
    config = getattr(expert_weight_memory_configs(mesh, staged), name)
    shards, data = [], []
    for _ in range(TP_SIZE):
        host = ttnn.from_torch(torch.zeros(shapes[name], dtype=torch.bfloat16), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)
        view = _writable_bytes(np.from_dlpack(host.host_buffer().get_shard(ttnn.MeshCoordinate(0, 0))))
        view[:] = torch.randint(0, 256, (view.numel(),), dtype=torch.uint8, generator=rng)
        shards.append(host)
        data.append(view.clone())
    device = ttnn.allocate_tensor_on_device(ttnn.Shape(list(shapes[name])), ttnn.bfloat4_b, ttnn.TILE_LAYOUT, mesh, config)
    _stamp_expert_sharded(device, mesh)
    ttnn.copy_host_to_device_tensor(ttnn.from_host_shards(shards, ttnn.MeshShape(1, TP_SIZE)), device)
    return device, data


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [PARAMS], indirect=True)
@pytest.mark.parametrize("name", ["w0_w1", "w2"])
def test_slot_copy_bitwise(mesh_device, name):
    from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import expert_run_bytes, live_ring_size

    ring = live_ring_size(mesh_device)
    run = expert_run_bytes(ring_size=ring)[name]
    rng = torch.Generator().manual_seed(5)
    staged, width = 4, 24
    staging, staged_bytes = _random_slot_tensor(mesh_device, staged, name, rng)
    second, second_bytes = _random_slot_tensor(mesh_device, staged, name, rng)
    slot, slot_bytes = _random_slot_tensor(mesh_device, width, name, rng)
    sources = (staged_bytes, second_bytes)
    try:
        # two staging tensors (the stager's positions); card 1 copies from both, card 0 from the first only
        pairs = [[(0, 0, 23), (0, 2, 0), (0, 3, 7)], [(0, 1, 5), (1, 1, 6), (1, 3, 0)]][:TP_SIZE]
        kernels.slot_copy([staging, second], slot, pairs)
        got = _shard_bytes(slot)
        for d in range(TP_SIZE):
            want = slot_bytes[d].clone()
            for t, j, s in pairs[d]:
                for b in range(ring):
                    want[(b * width + s) * run : (b * width + s + 1) * run] = sources[t][d][
                        (b * staged + j) * run : (b * staged + j + 1) * run
                    ]
            assert_tensors_equal(got[d], want, f"slot bytes card {d}")
    finally:
        for t in (staging, second, slot):
            ttnn.deallocate(t)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [PARAMS], indirect=True)
@pytest.mark.parametrize("cq_id,copier", [(0, False), (1, False), (0, True), (1, True)])
def test_stager_matches_the_c1_builder(mesh_device, cq_id, copier):
    """Experts uploaded through the stager into permuted slots equal the C1 builder's (id-ordered) slot bytes, slot by
    slot."""

    from models.demos.blackhole.qwen38_flash_next.tests.test_moe_ep_device import CACHE_ROOT
    from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import (
        expert_run_bytes,
        live_ring_size,
        routed_expert_cache,
    )
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import Qwen38MeshContract
    from models.demos.blackhole.qwen38_flash_next.tests.helpers.expert_cache_reference import build_expert_cache_slot

    ring = live_ring_size(mesh_device)
    cache = routed_expert_cache(CACHE_ROOT / "caches", TP_SIZE, ring)
    contract = Qwen38MeshContract(tuple(int(d) for d in mesh_device.get_device_ids()))
    width = 8
    per = ec.experts_per_card(TP_SIZE)
    # two layers uploaded in shared batches (one copy program covers both layers' slot tensors)
    plan = {
        33: [3, 40, 77, 200, 255] + [per + e for e in (1, 2, 130)][: (TP_SIZE - 1) * 8],
        34: [0, 9] + [per + e for e in (5, 250, 255, 100)][: (TP_SIZE - 1) * 8],
    }
    references = {l: build_expert_cache_slot(mesh_device, contract, cache, l, c, width) for l, c in plan.items()}
    stager = ec.ExpertStager(mesh_device, cache, staged=4)
    rng = torch.Generator().manual_seed(1)
    targets = {l: tuple(_random_slot_tensor(mesh_device, width, n, rng)[0] for n in ("w0_w1", "w2")) for l in plan}
    if copier:  # the fixed-program work-list copy (built for the slot spec; serves both layers' slot tensors)
        stager.attach(*targets[33])
    try:
        work = []  # (layer, card, local, expert, slot)
        slots_of = {}
        for l, cached in plan.items():
            for d in range(TP_SIZE):
                mine = [e for e in cached if ec.home_card(e, TP_SIZE) == d]
                order = list(reversed(range(width))) if l == 33 else [2 * i + 1 for i in range(width // 2)]
                for local, e in enumerate(mine):
                    slots_of[(l, d, local)] = order[local]
                    work.append((l, d, local, e, order[local]))
        # batches: at most 4 per card per batch, layers interleaved
        queue = {d: [w for w in work if w[1] == d] for d in range(TP_SIZE)}
        while any(queue.values()):
            batch = []
            for d in range(TP_SIZE):
                batch += queue[d][:4]
                queue[d] = queue[d][4:]
            pairs = stager.stage([(l, e, s) for l, _, _, e, s in batch])
            stager.write(max(len(p) for p in pairs), cq_id=cq_id)
            if cq_id == 1:
                event = ttnn.record_event(mesh_device, cq_id=1)
                ttnn.wait_for_event(0, event)
            stager.copy(targets, pairs)
        for l in plan:
            ref = references[l]
            for k, (name, refw) in enumerate((("w0_w1", ref.w0_w1), ("w2", ref.w2))):
                run = expert_run_bytes(ring_size=ring)[name]
                got, want = _shard_bytes(targets[l][k]), _shard_bytes(refw)
                for d in range(TP_SIZE):
                    mine = [e for e in plan[l] if ec.home_card(e, TP_SIZE) == d]
                    for local, e in enumerate(mine):  # the C1 slot holds card d's cached experts in id order
                        s = slots_of[(l, d, local)]
                        for b in range(ring):
                            g = got[d][(b * width + s) * run : (b * width + s + 1) * run]
                            w = want[d][(b * width + local) * run : (b * width + local + 1) * run]
                            assert torch.equal(g, w), f"layer {l} {name} card {d} expert {e} slot {s} bank {b}"
    finally:
        stager.close()
        for l, ref in references.items():
            for t in (*targets[l], ref.w0_w1, ref.w2, ref.mapping, ref.owner):
                ttnn.deallocate(t)
