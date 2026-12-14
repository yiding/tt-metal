# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The GR down+inject linear on the interleaved weight (``gr.DOWN_INJECT_INTERLEAVED``: the slab's 2D-multicast config,
``prefill_dense.program_config``) against the DRAM-sharded decode program on the width-sharded weight (main's chain
form), bitwise, at the process model's dims (``QWEN38_MODEL``; the TP2 local shapes K = 4 H / 2, N = PARTIAL_WIDTH):

- 1..32 rows (one tile row): the sharded program on the activation in its L1 width-sharded layout against one
  interleaved call on the slab config (rows 32) and one on the row-tile config the chain runs there
  (``gr.down_inject_row_tile_program_config``: 1D, one column tile a core, K blocks up to 40 tiles);
- 33..128 rows: the sharded program per 32-row tile (main's 128-row chunk form: row tiles sliced and moved into the
  activation shard, the fp32 partials concatenated) against one interleaved call over every row (config rows =
  the padded rows).

Both arms accumulate each output tile's K tiles in order in the fp32 dest at HiFi4 with fp32 partial reloads and no
packer L1 accumulation: the products and their order are the same, so the fp32 outputs are compared with torch.equal.

Run (simulator or hardware under /data/tools/tt-hw):
    QWEN38_TP=2 QWEN38_FUSED_DEVICE_TEST=1 pytest models/demos/blackhole/qwen38_flash_next/tests/test_gr_down_inject_interleaved_device.py
"""

import math
import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS
from models.demos.blackhole.qwen38_flash_next.ttnn import decode_matmul, gr, grids
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.prefill_dense import Qwen38TTNNPrefillDense

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1",
    reason="a device test: set QWEN38_FUSED_DEVICE_TEST=1 on a held 1 x QWEN38_TP mesh",
)

ROWS = (1, 2, 5, 10, 16, 20, 31, 32, 33, 64, 100, 128)
TILE = ttnn.TILE_SIZE


def _upload(mesh, host, dtype, memory_config):
    return ttnn.from_torch(
        host.contiguous(),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=memory_config,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _shards(tensor):
    return [ttnn.to_torch(shard) for shard in ttnn.get_device_tensors(tensor)]


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_down_inject_interleaved_config_bitwise_the_dram_sharded_program(mesh_device):
    # the TP2 local shapes whatever the process's TP (the interleaved form is TP2's)
    k, n = gr.RESIDUAL_BRANCHES * gr.HIDDEN_SIZE // 2, gr.PARTIAL_WIDTH
    compute = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    act_config, sharded_config = decode_matmul.dram_sharded_matmul_configs(
        mesh_device, k, n, num_cores=grids.FLAT_STORAGE_CORES
    )
    dense = Qwen38TTNNPrefillDense(mesh_device)
    generator = torch.Generator().manual_seed(9300)
    host_weight = (torch.randn(1, 1, k, n, generator=generator) * k**-0.5).to(torch.bfloat16)
    host_weight[..., gr.RESIDUAL_RANK + gr.RESIDUAL_BRANCHES :] = 0  # the prep's zero columns
    sharded_weight = _upload(
        mesh_device, host_weight, ttnn.bfloat16, decode_matmul.dram_sharded_weight_memory_config(mesh_device, k, n)
    )
    interleaved_weight = _upload(mesh_device, host_weight, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG)
    dram = ttnn.DRAM_MEMORY_CONFIG
    try:
        for rows in ROWS:
            host = torch.randn(1, 1, rows, k, generator=generator).to(torch.bfloat16)
            activation = _upload(mesh_device, host, ttnn.bfloat16, dram)
            owned = [activation]
            try:
                # main: one tile row per DRAM-sharded call
                parts = []
                for start in range(0, rows, TILE):
                    stop = min(start + TILE, rows)
                    whole = start == 0 and stop == rows  # a full-range slice hands back the tensor itself
                    tile = activation if whole else ttnn.slice(activation, (0, 0, start, 0), (1, 1, stop, k), memory_config=dram)
                    sharded_act = ttnn.to_memory_config(tile, act_config)
                    if not whole:
                        ttnn.deallocate(tile)
                    out_ws = ttnn.linear(
                        sharded_act,
                        sharded_weight,
                        memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                        program_config=sharded_config,
                        dtype=ttnn.float32,
                        compute_kernel_config=compute,
                    )
                    ttnn.deallocate(sharded_act)
                    parts.append(ttnn.to_memory_config(out_ws, dram))
                    ttnn.deallocate(out_ws)
                owned += parts
                want = [torch.cat(chunks, dim=2) for chunks in zip(*(_shards(part) for part in parts))]
                # the interleaved weight: one call over every row (one tile row: the slab and the row-tile configs)
                tile_rows = math.ceil(rows / TILE) * TILE
                configs = {"slab": dense.program_config(tile_rows, k, n)}
                if tile_rows == TILE:
                    configs["row_tile"] = gr.down_inject_row_tile_program_config(mesh_device, k, n)
                for label, config in configs.items():
                    got_tensor = ttnn.linear(
                        activation,
                        interleaved_weight,
                        memory_config=dram,
                        program_config=config,
                        dtype=ttnn.float32,
                        compute_kernel_config=compute,
                    )
                    owned.append(got_tensor)
                    got = _shards(got_tensor)
                    for device, (a, b) in enumerate(zip(got, want, strict=True)):
                        assert a.shape == b.shape == (1, 1, rows, n), (a.shape, b.shape)
                        assert a.dtype == b.dtype == torch.float32
                        assert torch.equal(a, b), (
                            f"{label} rows {rows} device {device}: {int((a != b).sum())} of {a.numel()} differ, "
                            f"max |diff| {float((a - b).abs().max())}"
                        )
                        assert torch.count_nonzero(a[..., : gr.RESIDUAL_RANK]) > 0  # not vacuous
            finally:
                for tensor in owned:
                    ttnn.deallocate(tensor)
    finally:
        ttnn.deallocate(sharded_weight)
        ttnn.deallocate(interleaved_weight)
