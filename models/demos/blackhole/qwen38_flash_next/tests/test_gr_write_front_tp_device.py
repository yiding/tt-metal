# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D4 ``gr_write_front`` (``ttnn/fused/gr_recip_last``: ``write_stats_recip_down_gather`` / ``gr_write_read``): the
previous GR's write and the next GR read's front as one program at TP2, against the two programs it replaces, on the
real layer-0 attention (writer) and MLP (reader) weights over TP2's two-device line. Everything is compared bitwise:

- the program's four outputs (new residual, gathered stats, normalized', gathered partials) against ``gr_write`` then
  ``stats_recip_down_gather`` on the written residual, at 1, 2 and 5 residual rows;
- ``gr_write_read`` (the served pair: the program, then ``low_rank_gate``) against ``write`` then ``read`` (the new
  residual, the block input, the injection);
- trace replay: bitwise the eager call, three times.

``QWEN38_GR_TIMING=1`` also prints the traced device time of the pair both ways (rows 1). TP2 only (the split front).

Run (hardware, under /data/tools/tt-hw):
    QWEN38_TP=2 QWEN38_FUSED_DEVICE_TEST=1 QWEN38_CHECKPOINT=/data/models/Qwen3.8-Flash-Next \\
        pytest models/demos/blackhole/qwen38_flash_next/tests/test_gr_write_front_tp_device.py -s
"""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    HIDDEN_SIZE,
    RESIDUAL_BRANCHES,
    assert_shards_equal,
    replay_trace,
)
from models.demos.blackhole.qwen38_flash_next.tests.test_gr_fused_tp_device import _module, _traced_us
from models.demos.blackhole.qwen38_flash_next.ttnn import fused
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE

pytestmark = [
    pytest.mark.skipif(
        os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1",
        reason="a device test: set QWEN38_FUSED_DEVICE_TEST=1 on a held 1 x QWEN38_TP mesh",
    ),
    pytest.mark.skipif(TP_SIZE != 2, reason="gr_write_front runs on TP2's split front"),
]


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 4_000_000}], indirect=True)
def test_gr_write_front_bitwise_the_two_programs(tp_harness, monkeypatch):
    monkeypatch.setenv("QWEN38_GR_WRITE_FRONT", "1")  # default off (not faster); the test checks the switched-on form
    harness = tp_harness
    mesh = harness.mesh_device
    writer, _ = _module(harness, "attn")
    reader, _ = _module(harness, "mlp")
    fused.gr_fold.line_semaphores(mesh)
    grl = fused.gr_recip_last
    gamma_rows, down_inject = reader.weights.norm_scale_rows, reader.weights.down_inject
    cached = None
    for rows in (1, 2, 5):
        generator = torch.Generator().manual_seed(7500 + rows)
        residual = torch.randn((1, RESIDUAL_BRANCHES, rows, HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
        block = (torch.randn((1, 1, rows, HIDDEN_SIZE), generator=generator) * 0.5).to(torch.bfloat16)
        device_residual = harness.upload_sharded(residual)
        device_block = harness.upload_sharded(block)
        owned = [device_residual, device_block]
        try:
            # the writer's state: a real read of the residual (its injection)
            _, state = writer.read(device_residual)
            owned += [state.injection]
            assert grl.write_read_admits(writer, reader, device_block, state)

            # 1. the program's four outputs against gr_write + the front
            want_residual = fused.gr_write.gr_write(device_block, state.residual, state.injection)
            want = grl.stats_recip_down_gather(want_residual, gamma_rows, down_inject)
            owned += [want_residual, *want]
            new_residual = fused.program.allocate(
                tuple(device_residual.shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
            )
            new_residual.update_tensor_topology(device_residual.tensor_topology())
            got = grl.write_stats_recip_down_gather(
                device_block, state.residual, state.injection, new_residual, gamma_rows, down_inject
            )
            owned += [new_residual, *got]
            assert_shards_equal(new_residual, want_residual, f"rows {rows}: new residual")
            for name, g, w in zip(("gathered stats", "normalized'", "gathered partials"), got, want):
                assert_shards_equal(g, w, f"rows {rows}: {name}")

            # 2. the served pair against write + read
            want_written = writer.write(device_block, state) if rows == 1 else writer.write_rows(device_block, state)
            want_input, want_state = reader.read(want_written) if rows == 1 else reader.read_rows(
                want_written, flat_views=True
            )
            owned += [want_written, want_input, want_state.injection]
            got_written, got_input, got_state = grl.gr_write_read(writer, reader, device_block, state)
            owned += [got_written, got_input, got_state.injection]
            assert got_state.residual is got_written
            assert_shards_equal(got_written, want_written, f"rows {rows}: served residual")
            assert_shards_equal(got_input, want_input, f"rows {rows}: served block input")
            assert_shards_equal(got_state.injection, want_state.injection, f"rows {rows}: served injection")
            cached = mesh.num_program_cache_entries() if rows == 1 else cached

            # 3. trace replay: bitwise the eager call
            def run():
                residual_out, block_input, read_state = grl.gr_write_read(writer, reader, device_block, state)
                return [residual_out, block_input, read_state.injection]

            def check(outputs):
                assert_shards_equal(outputs[0], want_written, f"rows {rows}: traced residual")
                assert_shards_equal(outputs[1], want_input, f"rows {rows}: traced block input")
                assert_shards_equal(outputs[2], want_state.injection, f"rows {rows}: traced injection")

            replay_trace(mesh, run, check, owned)

            if os.environ.get("QWEN38_GR_TIMING") == "1" and rows == 1:

                def two_programs():
                    written = writer.write(device_block, state)
                    block_input, read_state = reader.read(written)
                    return [written, block_input, read_state.injection]

                def one_program():
                    return run()

                two_us = _traced_us(mesh, two_programs)
                one_us = _traced_us(mesh, one_program)
                logger.info(f"TP2 GR write + read traced: two programs {two_us:.1f} us, gr_write_front {one_us:.1f} us")
        finally:
            for tensor in owned:
                ttnn.deallocate(tensor)
    assert cached is not None
