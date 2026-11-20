# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""TP2's pipelined ``low_rank_gate`` (``ttnn/fused/gr_read``, ``GATE_PIPE``: one-tile low-rank producers on a hub, the
gate cores streaming their up weight per branch over both NoCs and computing each branch as it lands) against the
validated program (``GATE_PIPE = False``), on the real layer-0 attention and MLP weights over TP2's two-device line.

The pipelined program runs the same per-tile LLK sequences (the low-rank stage one tile a core, the gate stage one
branch at a time), so both outputs are compared bitwise:

- on the front's (``gr_recip_last``) outputs, at 1, 5 and 32 residual rows, with the front's intermediates where the
  pipelined gate takes them (L1) and in DRAM (``GATE_L1_INPUTS = 0``);
- the served read (``gr_read_recip_last``) against the same read with the validated program;
- trace replay: bitwise the eager call, three times (the program's semaphores are reset by every launch).

``QWEN38_GR_PROFILE=1`` (with ``TT_METAL_DEVICE_PROFILER=1``) also logs the median per-call kernel duration of both
programs (eager calls on the same inputs, the slower chip).  Only TP2 serves the pipelined program: skipped elsewhere.

Run (hardware, under /data/tools/tt-hw):
    QWEN38_TP=2 QWEN38_FUSED_DEVICE_TEST=1 QWEN38_CHECKPOINT=/data/models/Qwen3.8-Flash-Next \\
        pytest models/demos/blackhole/qwen38_flash_next/tests/test_gr_low_rank_gate_pipe_tp_device.py -s
"""

import os
from contextlib import contextmanager

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    HIDDEN_SIZE,
    RESIDUAL_BRANCHES,
    assert_shards_equal,
)
from models.demos.blackhole.qwen38_flash_next.tests.test_gr_fused_tp_device import _module
from models.demos.blackhole.qwen38_flash_next.ttnn import fused
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE

pytestmark = [
    pytest.mark.skipif(
        os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1",
        reason="a device test: set QWEN38_FUSED_DEVICE_TEST=1 on a held 1 x QWEN38_TP mesh",
    ),
    pytest.mark.skipif(TP_SIZE != 2, reason="the pipelined low_rank_gate is TP2's"),
]

PROFILER_ANALYSIS = "DEVICE KERNEL DURATION [ns]"


@contextmanager
def _gate(**values):
    """Set ``gr_read`` module flags for the block, restoring them after."""

    saved = {name: getattr(fused.gr_read, name) for name in values}
    try:
        for name, value in values.items():
            setattr(fused.gr_read, name, value)
        yield
    finally:
        for name, value in saved.items():
            setattr(fused.gr_read, name, value)


def _median_kernel_us(mesh, run, calls: int = 12) -> float:
    """Median kernel duration (us) of the single program ``run`` launches, over ``calls`` eager calls, the slower chip."""

    ttnn.synchronize_device(mesh)
    ttnn.ReadDeviceProfiler(mesh)
    seen = {
        (int(chip), int(p.program_execution_uid.runtime_id))
        for chip, entries in (ttnn.get_latest_programs_perf_data() or {}).items()
        for p in entries
    }
    for _ in range(calls):
        for tensor in run():
            ttnn.deallocate(tensor)
    ttnn.synchronize_device(mesh)
    ttnn.ReadDeviceProfiler(mesh)
    per_call = [0] * calls
    for chip, entries in (ttnn.get_latest_programs_perf_data() or {}).items():
        rows = sorted(
            (int(r.start_timestamp), int(r.duration))
            for p in entries
            if (r := p.program_analyses_results.get(PROFILER_ANALYSIS)) is not None
            and (int(chip), int(p.program_execution_uid.runtime_id)) not in seen
        )
        assert len(rows) == calls, f"chip {chip}: {len(rows)} programs for {calls} calls"
        per_call = [max(a, d) for a, (_, d) in zip(per_call, rows)]
    return sorted(per_call)[calls // 2] / 1e3


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 4_000_000}], indirect=True)
@pytest.mark.parametrize("block", ["attn", "mlp"])
def test_low_rank_gate_pipe_bitwise_the_validated_program(tp_harness, block):
    harness = tp_harness
    mesh = harness.mesh_device
    module, _ = _module(harness, block)
    g, lrg = fused.gr_recip_last, fused.gr_read
    assert lrg.GATE_PIPE, "TP2 serves the pipelined low_rank_gate"
    fused.gr_fold.line_semaphores(mesh)  # the line's global semaphores, before any trace capture
    weights = module.weights
    _, up_spill = lrg.chain_spills(module)

    for seed, rows in ((7610, 1), (7611, 5), (7612, 32)):
        generator = torch.Generator().manual_seed(seed)
        residual = torch.randn((1, RESIDUAL_BRANCHES, rows, HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
        device_residual = harness.upload_sharded(residual)
        owned = [device_residual]
        try:
            # 1. the program against the validated one, on the front's intermediates in L1 and in DRAM
            for l1_inputs in (lrg.GATE_L1_INPUTS, 0):
                with _gate(GATE_L1_INPUTS=l1_inputs):
                    front = g.stats_recip_down_gather(device_residual, weights.norm_scale_rows, weights.down_inject)
                owned += list(front)
                _, normalized, gathered = front
                got = lrg.low_rank_gate(gathered, normalized, weights.up, up_spill=up_spill)
                owned += list(got)
                with _gate(GATE_PIPE=False):
                    want = lrg.low_rank_gate(gathered, normalized, weights.up, up_spill=up_spill)
                owned += list(want)
                for name, a, b in zip(("block", "injection"), got, want):
                    assert_shards_equal(a, b, f"GR {block} pipelined low_rank_gate {name}, rows {rows}, L1 {l1_inputs}")

            # 2. the served read against the same read with the validated program
            got_block, got_state = g.gr_read_recip_last(module, device_residual)
            owned += [got_block, got_state.injection]
            with _gate(GATE_PIPE=False):
                base_block, base_state = g.gr_read_recip_last(module, device_residual)
            owned += [base_block, base_state.injection]
            assert_shards_equal(got_block, base_block, f"GR {block} read block input, rows {rows}")
            assert_shards_equal(got_state.injection, base_state.injection, f"GR {block} read injection, rows {rows}")

            # 3. trace replay: bitwise the eager call
            trace = ttnn.begin_trace_capture(mesh, cq_id=0)
            try:
                traced_block, traced_state = g.gr_read_recip_last(module, device_residual)
            finally:
                ttnn.end_trace_capture(mesh, trace, cq_id=0)
            owned += [traced_block, traced_state.injection]
            try:
                for _ in range(3):
                    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                    assert_shards_equal(traced_block, got_block, f"GR {block} traced block input, rows {rows}")
                    assert_shards_equal(traced_state.injection, got_state.injection, f"GR {block} traced injection")
            finally:
                ttnn.release_trace(mesh, trace)

            if os.environ.get("QWEN38_GR_PROFILE") == "1" and rows == 1:
                _, normalized, gathered = g.stats_recip_down_gather(
                    device_residual, weights.norm_scale_rows, weights.down_inject
                )
                owned += [normalized, gathered]

                def run():
                    return list(lrg.low_rank_gate(gathered, normalized, weights.up, up_spill=up_spill))

                pipe_us = _median_kernel_us(mesh, run)
                with _gate(GATE_PIPE=False):
                    base_us = _median_kernel_us(mesh, run)
                logger.info(f"TP2 GR {block} low_rank_gate kernel: pipelined {pipe_us:.2f} us, validated {base_us:.2f} us")
        finally:
            for tensor in owned:
                ttnn.deallocate(tensor)
