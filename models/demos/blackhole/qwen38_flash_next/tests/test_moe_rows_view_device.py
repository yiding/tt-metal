# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The verify / draft / batch MoE on views of the 32-row block (``mtp_v2._moe_rows_view`` / ``_block_rows_view``)
against the slice / pad form they replace, on the serving MoE of one layer (``tp_harness.build_layer``).

The block holds R live rows and zero rows [R, 32) (the padding-row invariant of the hinted passes). The old form slices
the R rows into a zeroed R-row buffer, runs the MoE, and pads its output's rows [R, 32) to zero in place; the new form
runs the MoE on a view of the block's first R rows and takes its output as a 32-row view. Both are read with their tile
padding (all 32 rows): the new form's must be byte-identical to the old form's on every device (the live rows and the
zero padding rows), eagerly and on traced replays, and the input block's padding rows must still be zero after the MoE.
The device's DRAM is dirtied (large values written and freed) before the new form's MoE is built and before its trace
is captured, so a padding row the MoE does not write cannot pass as zero by chance.

Rows: 1 (the B=1 draft row), 2 / 4 (the batch draft rows), 5 (the B=1 verify, k = 4), 10 / 20 (the batch verify at
2 / 4 lanes).

Run (hardware, under /data/tools/tt-hw; or the simulator):
    QWEN38_MODEL=<key> QWEN38_TP=2 QWEN38_FUSED_DEVICE_TEST=1 QWEN38_CHECKPOINT=... QWEN38_CACHE_ROOT=... \\
        pytest models/demos/blackhole/qwen38_flash_next/tests/test_moe_rows_view_device.py
"""

from __future__ import annotations

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, HIDDEN_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn import moe as moe_module
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import CHUNK_ROWS, MESH_SHAPE, TP_SIZE

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1",
    reason="a device test: set QWEN38_FUSED_DEVICE_TEST=1 on a held 1 x QWEN38_TP mesh",
)

LAYER_INDEX = int(os.environ.get("QWEN38_MOE_TEST_LAYER", "0"))
ROWS = tuple(int(r) for r in os.environ.get("QWEN38_MOE_VIEW_ROWS", "1,2,4,5,10,20").split(","))
REPLAYS = 3


def _padded(tensor) -> list[torch.Tensor]:
    """Every device's shard with its tile padding (all 32 rows of the tile)."""

    return [shard.cpu().to_torch_with_padded_shape() for shard in ttnn.get_device_tensors(tensor)]


def _dirty(mesh, megabytes: int = 256) -> None:
    """Fill and free a large DRAM buffer on every device: memory allocated next holds nonzero stale values."""

    width = 2048
    rows = megabytes * 1024 * 1024 // (2 * width)
    stale = ttnn.full(
        (1, 1, rows, width),
        fill_value=1.0e30,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    ttnn.synchronize_device(mesh)
    ttnn.deallocate(stale)


def _moe(layer, builder, rows):
    return moe_module.Qwen38TTNNMoE(
        builder.mesh_device,
        builder.mesh_contract,
        layer.mlp.weights,
        tt_ccl=builder.tt_ccl,
        collective_topology=builder.collective_topology,
        rows=rows,
        synchronization_policy=layer.mlp.synchronization_policy,
        admitted_rows=mtp_v2.SUPPORTED_ROWS if rows in mtp_v2.SUPPORTED_ROWS else (rows,),
    )


def _assert_same(got: list[torch.Tensor], want: list[torch.Tensor], rows: int, label: str) -> None:
    for device, (g, w) in enumerate(zip(got, want)):
        assert g.shape == w.shape and g.shape[-2] == CHUNK_ROWS, (label, tuple(g.shape), tuple(w.shape))
        per_row = (g.view(torch.int16) != w.view(torch.int16)).reshape(-1, g.shape[-1]).sum(-1).tolist()
        assert not any(per_row), f"{label} rows {rows}: device {device} differs from the slice / pad form (per row {per_row})"
        padding = g.reshape(-1, CHUNK_ROWS, g.shape[-1])[:, rows:]
        assert not torch.any(padding.view(torch.int16)), f"{label} rows {rows}: device {device} padding rows not zero"


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 4_000_000}], indirect=True)
@pytest.mark.parametrize("rows", ROWS)
def test_moe_rows_view_matches_slice_and_pad(tp_harness, rows):
    builder, layer = tp_harness.build_layer(LAYER_INDEX)
    mesh = builder.mesh_device
    local = HIDDEN_SIZE // TP_SIZE
    generator = torch.Generator().manual_seed(9100 + rows)
    host = torch.zeros((1, 1, CHUNK_ROWS, HIDDEN_SIZE), dtype=torch.bfloat16)
    host[:, :, :rows] = torch.randn((1, 1, rows, HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
    with builder.expert_streamer.layer(LAYER_INDEX) as (packed_w0_w1, packed_w2):
        block = tp_harness.upload_sharded(host)
        block_bytes = _padded(block)

        # the slice / pad form (main's): its own instance
        reference_moe = _moe(layer, builder, rows)
        landing = mtp_v2._allocate_hidden_sharded_zeros(
            mesh, builder.mesh_contract, (1, 1, rows, local), label="test MoE input slice"
        )
        ttnn.slice(block, (0, 0, 0, 0), (1, 1, rows, local), output_tensor=landing)
        landing.update_tensor_topology(block.tensor_topology())
        old = reference_moe.forward(landing, packed_w0_w1, packed_w2)
        want = _padded(mtp_v2._pad_rows(old.hidden_sharded, rows, label="test MoE output rows"))
        ttnn.deallocate(old.hidden_sharded)
        ttnn.deallocate(landing)
        reference_moe.release_owned_buffers()

        # the view form: built and run over dirtied DRAM
        _dirty(mesh)
        view_moe = _moe(layer, builder, rows)
        _dirty(mesh)
        view_input = mtp_v2._moe_rows_view(block, rows, label="test MoE input rows")
        assert view_input.buffer_address() == block.buffer_address()
        assert tuple(view_input.shape) == (1, 1, rows, local)
        new = view_moe.forward(view_input, packed_w0_w1, packed_w2)
        output = mtp_v2._block_rows_view(new.hidden_sharded, rows, label="test MoE output rows")
        assert output.buffer_address() == new.hidden_sharded.buffer_address()
        assert tuple(output.shape) == (1, 1, CHUNK_ROWS, local)
        _assert_same(_padded(output), want, rows, "eager MoE output")
        _assert_same(_padded(block), block_bytes, rows, "eager MoE input block")
        ttnn.deallocate(new.hidden_sharded)

        _dirty(mesh)
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        try:
            traced = view_moe.forward(
                mtp_v2._moe_rows_view(block, rows, label="test MoE input rows"), packed_w0_w1, packed_w2
            )
            traced_view = mtp_v2._block_rows_view(traced.hidden_sharded, rows, label="test MoE output rows")
        finally:
            ttnn.end_trace_capture(mesh, trace, cq_id=0)
        try:
            for replay in range(REPLAYS):
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                _assert_same(_padded(traced_view), want, rows, f"traced replay {replay} MoE output")
                _assert_same(_padded(block), block_bytes, rows, "traced MoE input block")
        finally:
            ttnn.release_trace(mesh, trace)
            ttnn.deallocate(traced.hidden_sharded)
        view_moe.release_owned_buffers()
        ttnn.deallocate(block)
    logger.info(
        f"TP{TP_SIZE} MoE rows {rows}: the view form is byte-identical to the slice / pad form (32 rows, padding zero), "
        f"eager and {REPLAYS} traced replays"
    )
