# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Test-only reference for the dynamic expert cache's upload path: the M5 C1 static-slot builder (formerly
``ttnn.hybrid.build_expert_cache_slot``, the C1 prototype's upload; the prototype itself is gone). It writes each
card's cached experts into one weight slot in id order straight from the pair cache, which is what
``test_expert_cache_device.test_stager_matches_the_c1_builder`` checks the stager's slot bytes against."""

import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import live_ring_size, moe_layer_key
from models.demos.blackhole.qwen38_flash_next.ttnn.moe import Qwen38ExpertCacheSlot, expert_cache_mapping


def build_expert_cache_slot(mesh_device, mesh_contract, cache, layer: int, cached, width: int):
    """One weight slot per card holding ``cached`` experts of flat MoE layer ``layer`` (each card the cached
    experts of its own home half, in id order, the rest of the slot zero), uploaded from the pair cache, and the
    mapping that marks only those experts local."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import (
        _host_tensor_bytes,
        _readonly_bytes,
        _stamp_expert_sharded,
        expert_byte_runs,
        expert_run_bytes,
        expert_slot_shapes,
        expert_weight_memory_configs,
    )
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TensorPlacement
    from models.demos.blackhole.qwen38_flash_next.ttnn.moe import replicate_tensor_2d_mesh_mapper

    tp_size = int(mesh_device.shape[1])
    ring = live_ring_size(mesh_device)
    runs = expert_run_bytes(ring_size=ring)
    namespace, index = moe_layer_key(layer)
    record = cache.verify_layer(namespace, index)
    shapes = expert_slot_shapes(ring_size=ring, experts=width)
    configs = expert_weight_memory_configs(mesh_device, width)
    per_device = 512 // tp_size
    if any(sum(1 for e in cached if e // per_device == d) > width for d in range(tp_size)):
        raise ValueError(f"layer {layer}: more cached experts on one card than the slot width {width}")
    tensors = {}
    for name, config in (("w0_w1", configs.w0_w1), ("w2", configs.w2)):
        source = _readonly_bytes(cache._mmap(namespace, index, name))
        offset = int(record.files[name]["data_offset"])
        run = runs[name]
        hosts = []
        for device in range(tp_size):
            experts = [e for e in cached if e // per_device == device]
            host = ttnn.from_torch(
                torch.zeros(shapes[name], dtype=torch.bfloat16), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT
            )
            target = _host_tensor_bytes(host)
            if target.numel() != ring * width * run:
                raise RuntimeError(f"cache slot host tensor is {target.numel()} bytes, expected {ring * width * run}")
            for local, expert in enumerate(experts):
                spans = expert_byte_runs(
                    expert, ring_size=ring, data_offset=offset, name=name, shard_experts=cache.shard_experts
                )
                for bank, (start, size) in enumerate(spans):
                    at = (bank * width + local) * run
                    target[at : at + size] = source[start : start + size]
            hosts.append(host)
        device_tensor = ttnn.allocate_tensor_on_device(
            ttnn.Shape(list(shapes[name])), ttnn.bfloat4_b, ttnn.TILE_LAYOUT, mesh_device, config
        )
        _stamp_expert_sharded(device_tensor, mesh_device)
        ttnn.copy_host_to_device_tensor(ttnn.from_host_shards(hosts, ttnn.MeshShape(1, tp_size)), device_tensor)
        _stamp_expert_sharded(device_tensor, mesh_device)
        mesh_contract.validate_tensor(device_tensor, placement=TensorPlacement.EXPERT_SHARDED, shard_dim=2)
        tensors[name] = device_tensor
    mapping = ttnn.from_torch(
        expert_cache_mapping(cached, tp_size),
        device=mesh_device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        dtype=ttnn.uint16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
    )
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
    from models.demos.blackhole.qwen38_flash_next.ttnn.moe import expert_cache_owner_rows

    owner = ttnn.from_torch(
        expert_cache_owner_rows(cached, tp_size),
        device=mesh_device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        dtype=ttnn.uint16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 0)),
    )
    mesh_contract.validate_tensor(owner, placement=TensorPlacement.EXPERT_SHARDED, shard_dim=0)
    return Qwen38ExpertCacheSlot(
        layer=layer,
        experts=width,
        w0_w1=tensors["w0_w1"],
        w2=tensors["w2"],
        mapping=mapping,
        cached=tuple(cached),
        owner=owner,
    )
