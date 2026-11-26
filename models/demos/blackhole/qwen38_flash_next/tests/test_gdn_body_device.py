# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gdn_body`` (T4: the row-group GDN attention) against the per-pass schedule, bitwise, on one checkpoint layer.

Decode 5 positions (a non-trivial recurrent state and FIR history), then one row group of 2048-row slab passes from
that state twice: the per-pass reference (``gdn_body.row_group_body_per_pass``: ``forward_rows`` + the commit per pass,
T1's GDN attention) and the row-group body (``Qwen38TTNNGDN.forward_row_group``), from the same snapshot. The row
group's output rows, the committed recurrent state and the committed FIR history must be bitwise equal. Row groups of
4096, 8192 and 16384 rows (TP2 default groups), and 8192 / 16384 with a padded last pass (the streamed prefill's last slab: ``real`` real rows).
T4b: the span size (``QWEN38_GDN_SPAN_ROWS``: 4096, 16384, 0 = T4's per-pass body) and the span scan
(``QWEN38_GDN_SCAN``: the default model-dir port with the cast fused, or ``core``: chunk_gdn_fused + post_cast).

Program cache: the row-group warm (``Qwen38TTNNGDN.warm_row_group``) and the per-pass reference compile everything the
row-group body runs (the serving chain forbids misses after its open): the entry count must not move during the
row-group body.

``QWEN38_GDN_BODY_TIMING=1`` also logs the synchronized wall time of both (mean of 3 after a warm one).

Run:  QWEN38_FUSED_DEVICE_TEST=1 QWEN38_TP=2 pytest models/demos/blackhole/qwen38_flash_next/tests/test_gdn_body_device.py
Env:  as test_gdn_tp.py (MODEL_WEIGHTS_DIR / QWEN38_CHECKPOINT; TT_MESH_GRAPH_DESC_PATH on the 400G pair at TP2).
"""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import run_for_blackhole
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import HIDDEN_SIZE
from models.demos.blackhole.qwen38_flash_next.tests.test_gdn_tp import (  # noqa: F401 (fixture)
    GDN_DEVICE_PARAMS,
    PROJECTION_DTYPES,
    gdn_harness,
    pytestmark,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import fused
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MAX_SLAB_ROWS, MESH_SHAPE, TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.gdn import build_rows_padding


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.contiguous().view(torch.int16 if tensor.dtype == torch.bfloat16 else torch.int32)


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(_bits(a), _bits(b))


@run_for_blackhole()
@pytest.mark.timeout(3600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [GDN_DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize(
    "rows,real,span,scan",
    [
        (4096, None, None, None),
        (8192, None, None, None),
        (8192, 1344, None, None),
        (16384, None, None, None),
        (16384, 1344, None, None),
        (16384, 1344, "4096", None),
        (16384, None, "16384", None),
        (8192, 1344, "0", None),
        (8192, None, None, "core"),
        (16384, 1344, None, "core"),
    ],
)
def test_gdn_body_bitwise(gdn_harness, rows, real, span, scan, record_property, monkeypatch):
    # the per-pass reference runs the core op's chunk prims: the span scan must use the core op's state decay for the
    # schedules to be bitwise (the default, sfpu, W49; pinned so a QWEN38_GDN_SCAN_DECAY in the environment does not
    # break the equality)
    monkeypatch.setenv(fused.gdn_scan.DECAY_ENV, "sfpu")
    if span is not None:
        monkeypatch.setenv(fused.gdn_body.SPAN_ROWS_ENV, span)
    if scan is not None:
        monkeypatch.setenv(fused.gdn_body.SCAN_ENV, scan)
    if not fused.enabled(fused.gdn_body.NAME):
        pytest.skip(f"gdn_body does not serve at TP{TP_SIZE} (or is switched off)")
    harness = gdn_harness
    mesh = harness.mesh_device
    weights, module, _reference = harness.build(0, PROJECTION_DTYPES["bf8"])
    generator = torch.Generator().manual_seed(5100 + rows + (real or 0))
    warm_rows = torch.randn((1, 5, HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
    hidden = torch.randn((1, rows, HIDDEN_SIZE), generator=generator).to(torch.bfloat16)

    state = module.allocate_state()
    constants = module.allocate_rows_constants(MAX_SLAB_ROWS)
    rows_state = module.allocate_rows_state(constants)
    count = rows // MAX_SLAB_ROWS
    padding = None if real is None else build_rows_padding(mesh, real, MAX_SLAB_ROWS)
    passes = tuple(
        (rows_state, padding if index == count - 1 else None, index * MAX_SLAB_ROWS) for index in range(count)
    )
    snapshot = state.allocate_snapshot()
    rows_input = history0 = None
    try:
        assert rows_state.slab_buffers is not None, "the slab rows state carries no gdn_slab_rows constants"
        for row in range(warm_rows.shape[1]):
            token = harness.upload_sharded(warm_rows[:, row : row + 1].reshape(1, 1, 1, HIDDEN_SIZE))
            result = module.forward_decode(token, state)
            ttnn.deallocate(token)
            ttnn.deallocate(result.hidden_sharded)
        module.sync_rows_history_from_state(state, rows_state)
        state.capture_into(snapshot)
        history0 = ttnn.clone(rows_state.history, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        rows_input = harness.upload_sharded(hidden.reshape(1, 1, rows, HIDDEN_SIZE))
        assert fused.gdn_body.admits(module, rows_input, state, passes)

        def restore():
            state.restore_from(snapshot)
            ttnn.copy(history0, rows_state.history)

        def run(body):
            restore()
            output = body(module, rows_input, state, passes)
            got = (
                harness.download_sharded(output),
                harness.download_sharded(state.recurrent, dim=1),
                harness.download_sharded(rows_state.history),
            )
            ttnn.deallocate(output)
            return got

        warm = module.warm_row_group(rows_input, passes)
        ttnn.deallocate(warm)
        reference = run(fused.gdn_body.row_group_body_per_pass)
        ttnn.synchronize_device(mesh)
        entries = mesh.num_program_cache_entries()
        actual = run(fused.gdn_body.row_group_body)
        ttnn.synchronize_device(mesh)
        entries_after = mesh.num_program_cache_entries()
        labels = ("output rows", "recurrent state", "FIR history")
        equal = [_bits_equal(a, b) for a, b in zip(actual, reference)]
        for label, same, a, b in zip(labels, equal, actual, reference):
            logger.info(
                f"TP{TP_SIZE} row group {rows} (padded real {real}): {label} bitwise {same} "
                f"(max |d| {(a.float() - b.float()).abs().max().item():.3e})"
            )
            record_property(f"{label.replace(' ', '_')}_bitwise", same)
        logger.info(f"program cache entries {entries} -> {entries_after} over the row-group body")
        assert all(equal)
        assert entries_after == entries, f"the row-group body compiled {entries_after - entries} new programs"

        if os.environ.get("QWEN38_GDN_BODY_TIMING") == "1":
            span_label = f"row-group span {fused.gdn_body.span_rows()} scan {'port' if fused.gdn_body.scan_port() else 'core'}"
            for name, body in (
                ("per-pass", fused.gdn_body.row_group_body_per_pass),
                (span_label, fused.gdn_body.row_group_body),
            ):
                times = []
                for _ in range(4):
                    restore()
                    ttnn.synchronize_device(mesh)
                    started = time.perf_counter()
                    output = body(module, rows_input, state, passes)
                    ttnn.synchronize_device(mesh)
                    times.append(time.perf_counter() - started)
                    ttnn.deallocate(output)
                per_slab = 1e3 * sum(times[1:]) / 3 / count
                logger.info(f"TP{TP_SIZE} row group {rows} {name}: {per_slab:.3f} ms per 2048 rows")
                record_property(f"{name}_ms_per_slab", per_slab)
    finally:
        for tensor in (rows_input, history0):
            if tensor is not None:
                ttnn.deallocate(tensor)
        if padding is not None:
            padding.deallocate()
        snapshot.deallocate()
        rows_state.deallocate()
        constants.deallocate()
        state.deallocate()
        weights.deallocate()
