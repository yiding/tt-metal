# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The GR programs' row-limited SFPU ops (``GR_LIVE_ROWS``, ``ttnn/fused/kernels/gr_live_rows.h``) against the same
programs with the define off (the full-tile ops), bitwise on every valid row, over the row counts one tile row holds:

- ``gr_write`` (the update multiply) at 1..32 rows on random operands;
- the fused read (``low_rank_gate``'s low-rank silu / injection sigmoid and the gate cores' sigmoid / product): the
  served read on the layer-0 attention and MLP weights (``gr_read_recip_last`` on a line, ``gr_read_fused`` at TP1).

The define is on for one tile row of <= 16 rows (``fp.live_rows_defines``) and off above (17..32: the full-tile op on
both arms, checked as such). Fused plans are off on both arms (a plan's key does not hold the define).

``fp.live_rows_hint(R)`` (the MTP verify / batch passes: the padded 32-row tile, R live rows): the read and the write on
logical 32 rows with every row filled, hint on against off, bitwise on rows [0, R); the padding rows finite.

Run (simulator or hardware under /data/tools/tt-hw), either model's dims (``QWEN38_MODEL``):
    QWEN38_TP=2 QWEN38_FUSED_DEVICE_TEST=1 pytest models/demos/blackhole/qwen38_flash_next/tests/test_gr_live_rows_device.py
"""

import os
from contextlib import contextmanager

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    HIDDEN_SIZE,
    RESIDUAL_BRANCHES,
    assert_shards_equal,
    download_shards,
)
from models.demos.blackhole.qwen38_flash_next.tests.test_gr_device import upload
from models.demos.blackhole.qwen38_flash_next.tests.test_gr_fused_tp_device import _module
from models.demos.blackhole.qwen38_flash_next.ttnn import fused, gr
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1",
    reason="a device test: set QWEN38_FUSED_DEVICE_TEST=1 on a held 1 x QWEN38_TP mesh",
)

ROWS = (1, 2, 3, 4, 5, 8, 10, 13, 16, 17, 20, 32)


@contextmanager
def _live_rows(on: bool, seen: list):
    """The define on (recording each R handed out) or off (the full-tile ops); fused plans off for the block."""

    original = fp.live_rows_defines
    saved_plans = os.environ.get(fp.PLANS_ENV)
    os.environ[fp.PLANS_ENV] = "off"

    def recorded(tensor):
        defines = original(tensor)
        seen.extend(int(value) for _, value in defines)
        return defines

    fp.live_rows_defines = recorded if on else (lambda tensor: ())
    try:
        yield
    finally:
        fp.live_rows_defines = original
        if saved_plans is None:
            os.environ.pop(fp.PLANS_ENV, None)
        else:
            os.environ[fp.PLANS_ENV] = saved_plans


def _expect_defines(seen, rows):
    if rows <= fp.LIVE_ROWS_MAX:
        assert seen and set(seen) == {rows}, f"rows {rows}: defines handed out {seen}"
    else:
        assert not seen, f"rows {rows}: no define above {fp.LIVE_ROWS_MAX}, got {seen}"


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_gr_write_live_rows_bitwise_the_full_tile_program(mesh_device):
    branches = gr.RESIDUAL_BRANCHES
    for rows in ROWS:
        rng = torch.Generator().manual_seed(8100 + rows)
        residual = upload(mesh_device, torch.randn(1, branches, rows, gr.HIDDEN_SIZE, generator=rng), ttnn.bfloat16, shard_dim=3)
        block = upload(mesh_device, torch.randn(1, 1, rows, gr.HIDDEN_SIZE, generator=rng), ttnn.bfloat16, shard_dim=3)
        injection = upload(mesh_device, 2 * torch.sigmoid(torch.randn(1, 1, rows, branches, generator=rng)), ttnn.bfloat16)
        owned = [residual, block, injection]
        try:
            seen = []
            with _live_rows(True, seen):
                got = fused.gr_write.gr_write(block, residual, injection)
            owned.append(got)
            _expect_defines(seen, rows)
            with _live_rows(False, []):
                want = fused.gr_write.gr_write(block, residual, injection)
            owned.append(want)
            assert_shards_equal(got, want, f"gr_write live rows {rows}")
        finally:
            for tensor in owned:
                ttnn.deallocate(tensor)


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 4_000_000}], indirect=True)
@pytest.mark.parametrize("block", ["attn", "mlp"])
def test_gr_read_live_rows_bitwise_the_full_tile_program(tp_harness, block):
    harness = tp_harness
    module, _ = _module(harness, block)
    if TP_SIZE == 1:

        def read(residual):
            return fused.gr_read.gr_read_fused(module, residual)

    else:
        fused.gr_fold.line_semaphores(harness.mesh_device)

        def read(residual):
            return fused.gr_recip_last.gr_read_recip_last(module, residual)

    for rows in ROWS:
        generator = torch.Generator().manual_seed(8200 + rows + TP_SIZE)
        residual = torch.randn((1, RESIDUAL_BRANCHES, rows, HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
        device_residual = harness.upload_sharded(residual)
        owned = [device_residual]
        try:
            seen = []
            with _live_rows(True, seen):
                got_block, got_state = read(device_residual)
            owned += [got_block, got_state.injection]
            _expect_defines(seen, rows)
            with _live_rows(False, []):
                want_block, want_state = read(device_residual)
            owned += [want_block, want_state.injection]
            assert_shards_equal(got_block, want_block, f"GR {block} block input, live rows {rows}")
            assert_shards_equal(got_state.injection, want_state.injection, f"GR {block} injection, live rows {rows}")
        finally:
            for tensor in owned:
                ttnn.deallocate(tensor)


HINT_ROWS = (1, 5, 10, 16)


def _assert_live_rows_equal(got, want, live: int, label: str) -> None:
    for device, (a, b) in enumerate(zip(download_shards(got), download_shards(want), strict=True)):
        a_live, b_live = a[..., :live, :], b[..., :live, :]
        same = a_live.view(torch.int16) == b_live.view(torch.int16) if a.dtype == torch.bfloat16 else a_live == b_live
        assert bool(same.all()), f"{label}, device {device}: {int((~same).sum())} live elements differ"
        assert bool(torch.isfinite(a.float()).all()), f"{label}, device {device}: non-finite padding rows"


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 4_000_000}], indirect=True)
@pytest.mark.parametrize("block", ["attn", "mlp"])
def test_gr_live_rows_hint_bitwise_on_the_live_rows(tp_harness, block):
    harness = tp_harness
    mesh = harness.mesh_device
    module, _ = _module(harness, block)
    if TP_SIZE == 1:

        def read(residual):
            return fused.gr_read.gr_read_fused(module, residual)

    else:
        fused.gr_fold.line_semaphores(mesh)

        def read(residual):
            return fused.gr_recip_last.gr_read_recip_last(module, residual)

    tile = fp.TILE
    for live in HINT_ROWS:
        generator = torch.Generator().manual_seed(8300 + live + TP_SIZE)
        residual = torch.randn((1, RESIDUAL_BRANCHES, tile, HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
        block_out = torch.randn((1, 1, tile, HIDDEN_SIZE), generator=generator)
        device_residual = harness.upload_sharded(residual)
        device_block_out = upload(mesh, block_out, ttnn.bfloat16, shard_dim=3)
        owned = [device_residual, device_block_out]
        try:
            seen = []
            with _live_rows(True, seen), fp.live_rows_hint(live):
                got_block, got_state = read(device_residual)
                got_write = fused.gr_write.gr_write(device_block_out, device_residual, got_state.injection)
            owned += [got_block, got_state.injection, got_write]
            assert seen and set(seen) == {live}, f"hint {live}: defines handed out {seen}"
            with _live_rows(True, seen := []):
                want_block, want_state = read(device_residual)
                want_write = fused.gr_write.gr_write(device_block_out, device_residual, want_state.injection)
            owned += [want_block, want_state.injection, want_write]
            assert not seen, f"no hint on 32 rows: no define, got {seen}"
            _assert_live_rows_equal(got_block, want_block, live, f"GR {block} block input, hint {live}")
            _assert_live_rows_equal(got_state.injection, want_state.injection, live, f"GR {block} injection, hint {live}")
            _assert_live_rows_equal(got_write, want_write, live, f"GR {block} write, hint {live}")
        finally:
            for tensor in owned:
                ttnn.deallocate(tensor)
