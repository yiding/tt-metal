# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The host swap's device side on the 1 x QWEN38_TP mesh (M4 W19, ``tools/qwen38_vllm_swap.py``): blocks of every
paged pool saved to host entries and loaded into other blocks, the chain's fixed-size state saved as a point and
restored after scrambling, and a lane's state exported and restored into the chain with its conv ring moved to the
chain's phase -- every restored tensor bit-identical to the one saved, the other blocks untouched.

The tensors have the chain's per-device shapes, layouts and dtypes (a reduced layer count: three pools, four GDN
layers).  Data movement only, so the file runs on the simulator (``TT_METAL_SIMULATOR=libttsim_bh.so`` / ``_x2`` at
``QWEN38_TP=1`` / 2) or on a held mesh."""

import os
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    assert_tensors_equal,
    download_shards,
    upload,
)
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_swap as swap
from models.demos.blackhole.qwen38_flash_next.ttnn import gdn, ple
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import swap_blocks
from models.demos.blackhole.qwen38_flash_next.ttnn.qsa import KV_ROW_WIDTH

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh")

MESH_PARAMS = (
    DEVICE_PARAMS
    if TP_SIZE > 1
    else {
        k: v for k, v in DEVICE_PARAMS.items() if k not in ("fabric_config", "reliability_mode", "fabric_tensix_config")
    }
)
BS = 2048
BLOCKS = 4  # the null block 0 and three more
POOLS = 3
GDN_LAYERS = 2
QSA_LAYERS = 2
LANES = 2


def _random(shape, dtype, seed):
    generator = torch.Generator().manual_seed(seed)
    values = torch.randn(shape, generator=generator)
    return values.to(torch.float32 if dtype == ttnn.float32 else torch.bfloat16)


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(torch.int16) if tensor.dtype == torch.bfloat16 else tensor.view(torch.int32)


class _Tensors:
    """Random device tensors given by local (per-device) shape and shard dim, rewritable in place."""

    def __init__(self, mesh) -> None:
        self.mesh = mesh
        self.specs = {}
        self.live = {}

    def make(self, label, local_shape, dtype, shard_dim, seed, layout=ttnn.TILE_LAYOUT):
        shape = list(local_shape)
        if shard_dim is not None and TP_SIZE > 1:
            shape[shard_dim] *= TP_SIZE
        self.specs[label] = (tuple(shape), dtype, shard_dim, layout)
        tensor = upload(self.mesh, _random(shape, dtype, seed), dtype, shard_dim=shard_dim, layout=layout)
        self.live[label] = tensor
        return tensor

    def scramble(self, seed, labels=None):
        for index, label in enumerate(labels or list(self.specs)):
            shape, dtype, shard_dim, layout = self.specs[label]
            source = upload(self.mesh, _random(shape, dtype, seed + index), dtype, shard_dim=shard_dim, layout=layout)
            ttnn.copy(source, self.live[label])
            ttnn.deallocate(source)

    def download(self, labels=None):
        return {label: [_bits(s) for s in download_shards(self.live[label])] for label in labels or self.live}


def _chain_state(t: _Tensors, prefix: str, lanes: int | None, seed: int):
    """One family set: generic (``lanes`` None, the chain's 1-lane shapes) or ``lanes`` lanes."""

    n = 1 if lanes is None else lanes
    recurrent = tuple(
        t.make(f"{prefix} recurrent {l}", (n, gdn.VALUE_HEADS_PER_DEVICE, gdn.HEAD_DIM, gdn.HEAD_DIM), ttnn.float32, 1,
               seed + l)
        for l in range(GDN_LAYERS)
    )
    conv = tuple(
        t.make(f"{prefix} conv {l}.{k}", (1, 1, n, gdn.QKV_WIDTH_PER_DEVICE), ttnn.bfloat16, 3, seed + 100 + 4 * l + k)
        for l in range(GDN_LAYERS)
        for k in range(swap.CONV_SLOTS)
    )
    staging = tuple(
        t.make(f"{prefix} staging {q}", (1, n, 32, KV_ROW_WIDTH), ttnn.bfloat16, 3, seed + 200 + q)
        for q in range(QSA_LAYERS)
    )
    ring = tuple(
        t.make(f"{prefix} ring {q}", (1, n, 32, 128), ttnn.bfloat16, None, seed + 300 + q) for q in range(QSA_LAYERS)
    )
    ple_conv = tuple(
        t.make(f"{prefix} ple {k}", (1, n, ple.RESIDUAL_BRANCHES, ple.LOCAL_HIDDEN_SIZE), ttnn.bfloat16, 3,
               seed + 400 + k)
        for k in range(ple.CONV_STATE_LENGTH)
    )
    return SimpleNamespace(recurrent=recurrent, conv=conv, staging=staging, ring=ring, ple=ple_conv)


def _device(mesh, t: _Tensors):
    pools = []
    for p in range(POOLS):
        kv = t.make(f"pool {p} kv", (1, 1, BLOCKS * BS, KV_ROW_WIDTH), ttnn.bfloat16, 3, 50 + p, ttnn.ROW_MAJOR_LAYOUT)
        index = t.make(f"pool {p} index", (BLOCKS, 1, BS // 4, 128), ttnn.bfloat16, None, 60 + p)
        pools.append(swap_blocks.BlockPair(kv, index))
    chain = _chain_state(t, "chain", None, 1000)
    lanes = _chain_state(t, "lanes", LANES, 2000)
    gdn_states = tuple(SimpleNamespace(conv_phase=0) for _ in range(GDN_LAYERS))
    device = swap.Qwen38SwapDevice.build(
        mesh,
        BS,
        pools,
        fp32=chain.recurrent,
        bf16=(*chain.staging, *chain.ring, *chain.ple),
        conv=chain.conv,
        gdn_states=gdn_states,
        ple=SimpleNamespace(token_context=None),
        lane_ext=SimpleNamespace(lane_layout=lanes),
    )
    return device, chain, lanes


def _block_rows(shards, block):
    return [s[0, 0, block * BS : (block + 1) * BS] for s in shards]


def _block_tiles(shards, block):
    return [s[block] for s in shards]


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [MESH_PARAMS], indirect=True)
def test_swap_round_trips_bit_identical(mesh_device) -> None:
    t = _Tensors(mesh_device)
    device, chain, lanes = _device(mesh_device, t)
    device.warm()
    pool_labels = [label for label in t.specs if label.startswith("pool ")]
    before = t.download(pool_labels)

    # blocks: 1 and 2 to host entries 7 and 8 (two blocks through one staging pair), then loaded into 3 and 1
    device.save_blocks([(7, 1), (8, 2)])
    assert device.wait() == [] and device.queued() == [7, 8]  # queued until a pump
    assert device.pump() == 1 and device.queued() == [8]  # one a step
    assert device.pump(idle=True) == 1
    assert sorted(device.wait()) == [("block", 7), ("block", 8)]
    t.scramble(seed=900, labels=pool_labels)
    scrambled = t.download(pool_labels)
    device.load_blocks([(7, 3), (8, 1)])
    ttnn.synchronize_device(mesh_device)
    after = t.download(pool_labels)
    for p in range(POOLS):
        kv, index = f"pool {p} kv", f"pool {p} index"
        for dst, src in ((3, 1), (1, 2)):
            for d, (got, want) in enumerate(zip(_block_rows(after[kv], dst), _block_rows(before[kv], src))):
                assert_tensors_equal(got, want, f"pool {p} kv block {dst} <- saved {src}, device {d}")
            for d, (got, want) in enumerate(zip(_block_tiles(after[index], dst), _block_tiles(before[index], src))):
                assert_tensors_equal(got, want, f"pool {p} index block {dst} <- saved {src}, device {d}")
        for block in (0, 2):  # untouched by the loads: as scrambled
            for d, (got, want) in enumerate(zip(_block_rows(after[kv], block), _block_rows(scrambled[kv], block))):
                assert_tensors_equal(got, want, f"pool {p} kv block {block} untouched, device {d}")
            for d, (got, want) in enumerate(zip(_block_tiles(after[index], block), _block_tiles(scrambled[index], block))):
                assert_tensors_equal(got, want, f"pool {p} index block {block} untouched, device {d}")

    # the chain's state at position 4 * k + 3 (phase 3): saved, scrambled, restored
    chain_labels = [label for label in t.specs if label.startswith("chain ")]
    saved = t.download(chain_labels)
    position = 4 * 5 + 3
    point = swap.Qwen38SwapPoint(11, position, 0, "extends", "forced-tail", (5, 6))
    device.save_state(point, device.chain_jobs(position % 4, to_image=True))
    assert device.wait() == [("state", 11)]
    t.scramble(seed=1500, labels=chain_labels)
    assert device.restore_state(11) == point
    ttnn.synchronize_device(mesh_device)
    restored = t.download(chain_labels)
    for label in chain_labels:
        for d, (got, want) in enumerate(zip(restored[label], saved[label])):
            if " conv " in label:
                got, want = got[0, 0, 0], want[0, 0, 0]  # row 0 is the state; the tile's padding rows are not
            assert_tensors_equal(got, want, f"restored {label}, device {d}")

    # lane 1 (ring residue 2) exported, restored into the chain at position 4 * k + 1: the ring moved to phase 1
    lane, ring, position = 1, 2, 4 * 7 + 1
    lane_saved = t.download([label for label in t.specs if label.startswith("lanes ")])
    point = swap.Qwen38SwapPoint(12, position, 0, "extends", "forced-tail", (1, 2), "req")
    device.save_state(point, device.lane_jobs(lane, ring))
    device.wait()
    t.scramble(seed=2500, labels=chain_labels)
    device.restore_state(12)
    ttnn.synchronize_device(mesh_device)
    got = t.download(chain_labels)
    for l in range(GDN_LAYERS):
        for d, (g, w) in enumerate(zip(got[f"chain recurrent {l}"], lane_saved[f"lanes recurrent {l}"])):
            assert_tensors_equal(g[0], w[lane], f"lane recurrent {l}, device {d}")
        for k in range(swap.CONV_SLOTS):
            chain_slot = (position % 4 + k) % 4
            lane_slot = (ring + k) % 4
            for d, (g, w) in enumerate(zip(got[f"chain conv {l}.{chain_slot}"], lane_saved[f"lanes conv {l}.{lane_slot}"])):
                assert_tensors_equal(g[0, 0, 0], w[0, 0, lane], f"lane conv {l} slot {lane_slot} -> {chain_slot}, device {d}")
    for family in ("staging", "ring"):
        for q in range(QSA_LAYERS):
            for d, (g, w) in enumerate(zip(got[f"chain {family} {q}"], lane_saved[f"lanes {family} {q}"])):
                assert_tensors_equal(g[0, 0], w[0, lane], f"lane {family} {q}, device {d}")
    for k in range(ple.CONV_STATE_LENGTH):
        for d, (g, w) in enumerate(zip(got[f"chain ple {k}"], lane_saved[f"lanes ple {k}"])):
            assert_tensors_equal(g[0, 0], w[0, lane], f"lane ple {k}, device {d}")

    # host entries are reused after a free
    device.free([7], states=False)
    device.save_blocks([(9, 2)])
    device.pump(reused=[2])  # handed out again: copied now
    device.wait()
    assert device.has_blocks([8, 9]) and not device.has_blocks([7])


def _mtp_bundle(t: _Tensors, prefix: str, seed: int):
    """An MTP chain's or lane's bundle as ``state_families`` reads it: the alignment layer's staging tile and ring."""

    attention = SimpleNamespace(
        kv_staging=t.make(f"{prefix} alignment staging", (1, 1, 32, KV_ROW_WIDTH), ttnn.bfloat16, 3, seed),
        raw_key_ring=t.make(f"{prefix} alignment ring", (1, 1, 32, 128), ttnn.bfloat16, None, seed + 1),
    )
    return SimpleNamespace(alignment=SimpleNamespace(generic_state=SimpleNamespace(attention=attention)))


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [MESH_PARAMS], indirect=True)
def test_swap_mtp_lane_round_trips_bit_identical(mesh_device) -> None:
    """An MTP chain's families (the alignment layer's staging tile and ring after the backbone's): an MTP lane (its own
    1-lane generic state and alignment layer, ``mtp_lane_jobs``) saved at position 4 * k + 2 and restored into the
    scrambled chain at the same position: every chain tensor bit-identical to the lane's."""

    t = _Tensors(mesh_device)
    kv = t.make("pool kv", (1, 1, BLOCKS * BS, KV_ROW_WIDTH), ttnn.bfloat16, 3, 70, ttnn.ROW_MAJOR_LAYOUT)
    index = t.make("pool index", (BLOCKS, 1, BS // 4, 128), ttnn.bfloat16, None, 71)
    model = SimpleNamespace(generic_lane_layout=lambda state: state)
    chain = _chain_state(t, "chain", None, 3000)
    chain_mtp = _mtp_bundle(t, "chain", 3500)
    lane = SimpleNamespace(index=1, state=_chain_state(t, "lane", None, 4000), mtp=_mtp_bundle(t, "lane", 4500))
    fp32, bf16, conv = swap.state_families(model, chain, chain_mtp)
    device = swap.Qwen38SwapDevice.build(
        mesh_device,
        BS,
        [swap_blocks.BlockPair(kv, index)],
        fp32=fp32,
        bf16=bf16,
        conv=conv,
        gdn_states=tuple(SimpleNamespace(conv_phase=0) for _ in range(GDN_LAYERS)),
        ple=SimpleNamespace(token_context=None),
        lane_ext=SimpleNamespace(model=model),
    )
    device.warm()
    chain_labels = [label for label in t.specs if label.startswith("chain ")]
    lane_saved = t.download([label for label in t.specs if label.startswith("lane ")])
    position = 4 * 9 + 2
    point = swap.Qwen38SwapPoint(3, position, 0, "extends", "forced-tail", (4, 5), "req")
    device.save_state(point, device.mtp_lane_jobs(lane, position % 4))
    assert device.wait() == [("state", 3)]
    t.scramble(seed=5000, labels=chain_labels)
    assert device.restore_state(3) == point
    ttnn.synchronize_device(mesh_device)
    got = t.download(chain_labels)
    for label in chain_labels:
        theirs = "lane " + label[len("chain ") :]
        for d, (g, w) in enumerate(zip(got[label], lane_saved[theirs])):
            if " conv " in label:
                g, w = g[0, 0, 0], w[0, 0, 0]  # row 0 is the state; the tile's padding rows are not
            assert_tensors_equal(g, w, f"restored {label} <- {theirs}, device {d}")
    assert any("alignment" in label for label in chain_labels)


BENCH_POOLS = 13  # the backbone's 12 QSA layers and the MTP layer
BENCH_BLOCKS = 128  # a 262k-token conversation at 2048-token blocks


@pytest.mark.skipif(os.environ.get("QWEN38_SWAP_BENCH") != "1", reason="the swap bench (QWEN38_SWAP_BENCH=1)")
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [MESH_PARAMS], indirect=True)
def test_swap_block_throughput(mesh_device) -> None:
    """Saves and loads of a 262k conversation's blocks (13 pools of the chain's per-device block form): seconds per
    direction, the first pass (host entries allocated) and the second (reused), and the round trip bit-identical."""

    import time

    pools = []
    for p in range(BENCH_POOLS):
        kv = ttnn.from_torch(
            torch.zeros(1, 1, (BENCH_BLOCKS + 1) * BS, KV_ROW_WIDTH * TP_SIZE, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=3) if TP_SIZE > 1 else None,
        )
        index = ttnn.from_torch(
            torch.zeros(BENCH_BLOCKS + 1, 1, BS // 4, 128, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device) if TP_SIZE > 1 else None,
        )
        pools.append(swap_blocks.BlockPair(kv, index))
    # a recognizable pattern in the first and last block of pool 0 (the rest are zeros)
    marker = ttnn.from_torch(
        torch.randn(1, 1, BS, KV_ROW_WIDTH * TP_SIZE).to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=3) if TP_SIZE > 1 else None,
    )
    staging_like = swap_blocks.BlockPair(marker, ttnn.from_torch(
        torch.randn(1, 1, BS // 4, 128).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device) if TP_SIZE > 1 else None))
    swap_blocks.transfer_blocks(
        [swap_blocks.BlockJob(staging_like, 0, pools[0], 1), swap_blocks.BlockJob(staging_like, 0, pools[0], BENCH_BLOCKS)],
        page_size=BS,
    )
    t = _Tensors(mesh_device)
    chain = _chain_state(t, "chain", None, 1000)
    device = swap.Qwen38SwapDevice.build(
        mesh_device,
        BS,
        pools,
        fp32=chain.recurrent,
        bf16=(*chain.staging, *chain.ring, *chain.ple),
        conv=chain.conv,
        gdn_states=tuple(SimpleNamespace(conv_phase=0) for _ in range(GDN_LAYERS)),
        ple=SimpleNamespace(token_context=None),
        lane_ext=None,
    )
    device.warm()
    ttnn.synchronize_device(mesh_device)
    want = [download_shards(pools[0].kv)[d][0, 0, BS : 2 * BS].clone() for d in range(TP_SIZE)]
    blocks = list(range(1, BENCH_BLOCKS + 1))
    report = {}
    for attempt in ("first", "reused"):
        started = time.perf_counter()
        device.save_blocks([(1000 + b, b) for b in blocks])
        device.pump(idle=True)
        enqueued = time.perf_counter()
        device.wait()
        report[f"save_{attempt}_s"] = (time.perf_counter() - started, enqueued - started)
    started = time.perf_counter()
    device.load_blocks([(1000 + b, BENCH_BLOCKS + 1 - b) for b in blocks])  # reversed
    ttnn.synchronize_device(mesh_device)
    report["load_s"] = time.perf_counter() - started
    # the parts: the gathers alone, the host copies alone (staging only)
    started = time.perf_counter()
    for b in blocks:
        swap_blocks.transfer_blocks(
            [swap_blocks.BlockJob(pool, b, device.staging, layer) for layer, pool in enumerate(pools)], page_size=BS
        )
    ttnn.synchronize_device(mesh_device)
    report["gathers_s"] = time.perf_counter() - started
    hosts = device.spare_blocks or [device._host_pair()]
    host = hosts[0]
    started = time.perf_counter()
    for b in blocks:
        ttnn.copy_device_to_host_tensor(device.staging.kv, host[0], blocking=False, cq_id=0)
        ttnn.copy_device_to_host_tensor(device.staging.index, host[1], blocking=False, cq_id=0)
    enqueued = time.perf_counter()
    ttnn.synchronize_device(mesh_device)
    report["d2h_s"] = (time.perf_counter() - started, enqueued - started)
    started = time.perf_counter()
    for b in blocks:
        ttnn.copy_host_to_device_tensor(host[0], device.staging.kv, cq_id=0)
        ttnn.copy_host_to_device_tensor(host[1], device.staging.index, cq_id=0)
    ttnn.synchronize_device(mesh_device)
    report["h2d_s"] = time.perf_counter() - started
    print(f"swap bench TP{TP_SIZE} {BENCH_POOLS} pools x {BENCH_BLOCKS} blocks: {report} "
          f"({device.block_bytes_per_device() / 1e6:.1f} MB a block per device)")
    got = download_shards(pools[0].kv)
    for d in range(TP_SIZE):  # saved block 1 landed in block 128
        assert_tensors_equal(got[d][0, 0, BENCH_BLOCKS * BS : (BENCH_BLOCKS + 1) * BS], want[d], f"device {d}")
