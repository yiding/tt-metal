# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The fused host-routed readback (``fused/host_routed_pack``) versus the chain it replaces, bit for bit.

The gathered hidden in the model's five-core width-sharded L1 layout (and DRAM interleaved), the routing rows in the
drain core's height-sharded L1 layout; the hidden carries bf16 denormals, signed zeros, infinities and a NaN, the
indices values below 128 (what a bf16 view would flush).

Run:  QWEN38_FUSED_DEVICE_TEST=1 QWEN38_TP=2 pytest models/demos/blackhole/qwen38_flash_next/tests/test_host_routed_pack_device.py
"""

import os
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    assert_tensors_equal,
    download_replica,
    upload,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import fused
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE, replicate_tensor_2d_mesh_mapper
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import dram_sharded_matmul_configs
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import host_routed_pack as hrp
from models.demos.blackhole.qwen38_flash_next.ttnn.moe import (
    HOST_ROUTED_READBACK_WIDTH,
    Qwen38TTNNMoE,
    unpack_host_routed_readback,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held 1 x QWEN38_TP mesh"
)

PACK_DEVICE_PARAMS = {
    **DEVICE_PARAMS,
    **({"fabric_config": None, "reliability_mode": None, "fabric_tensix_config": None} if TP_SIZE == 1 else {}),
}
# bf16 bit patterns the chain must carry: denormals, signed zeros, infinities, a NaN, the extreme normals
SPECIAL_BITS = (0x0001, 0x8001, 0x007F, 0x807F, 0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0x0080, 0x7F7F, 0xFF7F)


def _hidden_bits(rows: int, rng: torch.Generator) -> torch.Tensor:
    hidden = (torch.randn(rows, hrp.HIDDEN, generator=rng) * 2.0).to(torch.bfloat16).view(torch.int16)
    for row in range(rows):
        for k, bits in enumerate(SPECIAL_BITS):
            hidden[row, (row * 97 + k * 211) % hrp.HIDDEN] = torch.tensor(bits, dtype=torch.int32).to(torch.int16)
    return hidden


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [PACK_DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("rows", [1, 2, 5, 32])
@pytest.mark.parametrize("hidden_memory", ["width_sharded_l1", "dram"])
def test_host_routed_pack_equals_the_chain(mesh_device, rows, hidden_memory):
    entry = fused.kernel(hrp.NAME)
    assert entry.tolerance == fused.BITWISE
    rng = torch.Generator().manual_seed(4032 + rows)
    hidden_bits = _hidden_bits(rows, rng)
    scores_host = torch.rand(rows, hrp.TOP_K, generator=rng).to(torch.bfloat16)
    scores_host[0, -1] = torch.tensor(0x0001, dtype=torch.int16).view(torch.bfloat16)  # a denormal score
    indices_host = torch.randint(0, 512, (rows, hrp.TOP_K), generator=rng, dtype=torch.int32)
    indices_host[0, :3] = torch.tensor([0, 1, 127], dtype=torch.int32)

    if hidden_memory == "dram":
        hidden_config = ttnn.DRAM_MEMORY_CONFIG
    else:
        hidden_config, _ = dram_sharded_matmul_configs(mesh_device, hrp.HIDDEN, 512, num_cores=5)
    drain = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(1, 1), ttnn.CoreCoord(1, 1))})
    routing_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(drain, [rows, hrp.TOP_K], ttnn.ShardOrientation.ROW_MAJOR),
    )
    owned = [
        # tilized on the host: a device tilize would flush the denormals before the chain sees them
        ttnn.to_device(
            ttnn.from_torch(
                hidden_bits.view(torch.bfloat16).reshape(1, 1, rows, hrp.HIDDEN),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=(
                    None if mesh_device.get_num_devices() == 1 else replicate_tensor_2d_mesh_mapper(mesh_device)
                ),
            ),
            mesh_device,
            memory_config=hidden_config,
        ),
        upload(
            mesh_device,
            scores_host.reshape(1, rows, hrp.TOP_K),
            ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=routing_config,
        ),
        upload(
            mesh_device,
            indices_host.reshape(1, rows, hrp.TOP_K),
            ttnn.uint16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=routing_config,
        ),
        upload(
            mesh_device,
            torch.zeros(1, 1, rows, 32 - 2 * hrp.TOP_K, dtype=torch.int32),
            ttnn.uint16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        ),
    ]
    full_hidden, scores, indices, pad = owned
    routing = SimpleNamespace(scores=scores, indices=indices, tiles=None)
    moe = SimpleNamespace(rows=rows, host_routed_pad=pad, prepare_host_routed=lambda: None)
    try:
        chain = Qwen38TTNNMoE._host_routed_readback_composed(moe, full_hidden, routing)
        owned.append(chain)
        assert entry.admits(moe, full_hidden, routing), "host_routed_pack does not admit the model's layouts"
        packed = entry.fused(moe, full_hidden, routing)
        owned.append(packed)
        assert tuple(packed.shape) == (1, 1, rows, HOST_ROUTED_READBACK_WIDTH) and packed.dtype == ttnn.uint16
        chain_host = download_replica(chain).to(torch.int32) & 0xFFFF
        packed_host = download_replica(packed).to(torch.int32) & 0xFFFF
        assert_tensors_equal(packed_host, chain_host, f"packed readback vs the chain, rows {rows}, {hidden_memory}")
        hidden, read_indices, read_scores = unpack_host_routed_readback(packed_host, rows)
        assert torch.equal(read_indices, indices_host.to(torch.int64))
        # the chain's own bits: report (not require) a flush of the hidden's or the scores' denormals
        flushed = int((hidden.view(torch.int16) != hidden_bits).sum()) + int(
            (read_scores.view(torch.int16) != scores_host.view(torch.int16)).sum()
        )
        print(f"host_routed_pack rows {rows} {hidden_memory}: {flushed} element(s) differ from the uploaded bits")
    finally:
        for tensor in owned:
            ttnn.deallocate(tensor)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [PACK_DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("rows", [1, 2, 5, 10, 32])
def test_host_routed_pack_for_cache_equals_the_three_programs(mesh_device, rows):
    """OM2: ``pack_for_cache`` (the readback that also writes the remapped indices and keeps its untilized hidden)
    against the readback program, ``to_layout`` and ``fused.expert_cache.remap``, bit for bit."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import expert_cache as kernels

    rng = torch.Generator().manual_seed(5032 + rows)
    hidden_bits = _hidden_bits(rows, rng)
    scores_host = torch.rand(rows, hrp.TOP_K, generator=rng).to(torch.bfloat16)
    indices_host = torch.randint(0, 512, (rows, hrp.TOP_K), generator=rng, dtype=torch.int32)
    table_host = torch.randint(0, 65536, (48, 512), generator=rng, dtype=torch.int32)
    layer = 37
    hidden_config, _ = dram_sharded_matmul_configs(mesh_device, hrp.HIDDEN, 512, num_cores=5)
    drain = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(1, 1), ttnn.CoreCoord(1, 1))})
    routing_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(drain, [rows, hrp.TOP_K], ttnn.ShardOrientation.ROW_MAJOR),
    )
    owned = [
        ttnn.to_device(
            ttnn.from_torch(
                hidden_bits.view(torch.bfloat16).reshape(1, 1, rows, hrp.HIDDEN),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=(
                    None if mesh_device.get_num_devices() == 1 else replicate_tensor_2d_mesh_mapper(mesh_device)
                ),
            ),
            mesh_device,
            memory_config=hidden_config,
        ),
        upload(mesh_device, scores_host.reshape(1, rows, hrp.TOP_K), ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
               memory_config=routing_config),
        upload(mesh_device, indices_host.reshape(1, rows, hrp.TOP_K), ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT,
               memory_config=routing_config),
        upload(mesh_device, table_host, ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT),
    ]
    full_hidden, scores, indices, table = owned
    routing = SimpleNamespace(scores=scores, indices=indices, tiles=None)
    moe = SimpleNamespace(rows=rows, prepare_host_routed=lambda: None)
    entry = fused.kernel(hrp.NAME)
    try:
        packed_ref = entry.fused(moe, full_hidden, routing)
        owned.append(packed_ref)
        rows_ref = ttnn.to_layout(full_hidden, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        owned.append(rows_ref)
        remapped_ref = kernels.remap(indices, table, layer)
        owned.append(remapped_ref)
        packed, hidden_rm, remapped = hrp.pack_for_cache(moe, full_hidden, routing, table, layer)
        owned.extend((packed, hidden_rm, remapped))
        assert remapped.memory_config() == indices.memory_config()

        def bits(tensor):
            return download_replica(tensor).to(torch.int32) & 0xFFFF

        assert_tensors_equal(bits(packed), bits(packed_ref), f"pack_for_cache readback, rows {rows}")
        assert_tensors_equal(
            download_replica(hidden_rm).view(torch.int16), download_replica(rows_ref).view(torch.int16),
            f"pack_for_cache hidden rows, rows {rows}",
        )
        assert_tensors_equal(bits(remapped), bits(remapped_ref), f"pack_for_cache remapped indices, rows {rows}")
        expected = table_host[layer][indices_host.long() & 511].reshape(bits(remapped).shape)
        assert torch.equal(bits(remapped), expected)
    finally:
        for tensor in owned:
            ttnn.deallocate(tensor)
