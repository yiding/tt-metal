# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The slab in-projection's column blocks (``gdn._slab_linear``, TP1 / TP2) sliced straight from the resident
DRAM-width-sharded weight (W33) against the blocks of its interleaved copy (the chain before W33), bitwise, in the
projection's dtypes and both bank layouts (one and two readers per bank); then the whole ``_slab_linear`` on a
2048-row activation against the same block linears on the interleaved copy's blocks.

Run (hardware, under /data/tools/tt-hw):
    QWEN38_TP=2 QWEN38_FUSED_DEVICE_TEST=1 pytest models/demos/blackhole/qwen38_flash_next/tests/test_gdn_slab_linear_device.py
"""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    assert_tensors_equal,
    download_shards,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import gdn
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import dram_sharded_weight_memory_config
from models.demos.blackhole.qwen38_flash_next.ttnn.prefill_dense import Qwen38TTNNPrefillDense

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh")

MESH_PARAMS = (
    DEVICE_PARAMS
    if TP_SIZE > 1
    else {
        k: v for k, v in DEVICE_PARAMS.items() if k not in ("fabric_config", "reliability_mode", "fabric_tensix_config")
    }
)
K = gdn.HIDDEN_SIZE
N = gdn.PROJECTION_WIDTH_PER_DEVICE


def _bits(tensor):
    return [shard.contiguous().view(torch.int16) for shard in download_shards(tensor)]


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [MESH_PARAMS], indirect=True)
@pytest.mark.parametrize("dtype", [ttnn.bfloat8_b, ttnn.bfloat16])
@pytest.mark.parametrize("readers", [1, 2])
def test_slab_linear_blocks_from_the_sharded_weight(mesh_device, dtype, readers):
    blocks = gdn.slab_linear_column_blocks(N)
    if len(blocks) == 1:
        pytest.skip(f"TP{TP_SIZE}'s in-projection is one block")
    generator = torch.Generator().manual_seed(4100 + readers)
    host = torch.randn((1, 1, K, TP_SIZE * N), generator=generator).to(torch.bfloat16)
    weight = ttnn.from_torch(
        host,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=dram_sharded_weight_memory_config(mesh_device, K, N, num_workers_per_dram_bank=readers),
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 3)),
    )
    dram = ttnn.DRAM_MEMORY_CONFIG
    interleaved = ttnn.to_memory_config(weight, dram)
    for start, end in blocks:
        chain = ttnn.slice(interleaved, (0, 0, 0, start), (1, 1, K, end), memory_config=dram)
        direct = ttnn.slice(weight, (0, 0, 0, start), (1, 1, K, end), memory_config=dram)
        for device, (a, b) in enumerate(zip(_bits(direct), _bits(chain))):
            assert_tensors_equal(a, b, f"TP{TP_SIZE} {dtype} readers {readers} block {start}:{end} device {device}")
        ttnn.deallocate(chain)
        ttnn.deallocate(direct)

    if dtype == ttnn.bfloat8_b and readers == 1:
        rows = 2048
        activation = ttnn.from_torch(
            torch.randn((1, 1, rows, K), generator=generator).to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=dram,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        dense = Qwen38TTNNPrefillDense(mesh_device)
        config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        got = gdn._slab_linear(dense, activation, weight, rows, K, N, compute_kernel_config=config)
        parts = []
        for start, end in blocks:
            block = ttnn.slice(interleaved, (0, 0, 0, start), (1, 1, K, end), memory_config=dram)
            parts.append(
                ttnn.linear(
                    activation,
                    block,
                    memory_config=dram,
                    program_config=dense.program_config(rows, K, end - start),
                    compute_kernel_config=config,
                )
            )
            ttnn.deallocate(block)
        want = ttnn.concat(parts, dim=3, memory_config=dram)
        for device, (a, b) in enumerate(zip(_bits(got), _bits(want))):
            assert_tensors_equal(a, b, f"TP{TP_SIZE} slab linear device {device}")
        for tensor in (got, want, *parts, activation):
            ttnn.deallocate(tensor)
    ttnn.deallocate(interleaved)
    ttnn.deallocate(weight)
