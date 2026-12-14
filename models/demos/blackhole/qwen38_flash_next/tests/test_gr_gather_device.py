# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""TP2's gathering ``low_rank_gate`` (``ttnn/fused/gr_read``, ``gather=``; registry ``gr_gather``): the GR read's
program also fills the consumer's hidden all-gather of the block over the fabric (``fused/line_gather`` transport on
two cores). Every tile is copied unchanged, so the gathered tensor is compared byte for byte, padding rows included
(``to_torch_with_padded_shape``), against ``ttnn.all_gather`` of the plain program's block, on the layer-0 attention
and MLP weights over the two-device line:

- logical rows 1, 4, 5, 10, 20 and 32, and the hinted forms (32 rows under the live-rows hint R = 5 / 10 / 16, one
  row under hint 1);
- under the hint: the valid-rows form (only the live rows travel, the peer slot's padding written as zeros; the
  residual's rows past R zero, as the model's hinted passes) and the whole-tile form (QWEN38_GR_GATHER_ROWS=0, the
  residual's rows past R random); without it whole tiles in both;
- into each consumer layout: the GDN / QSA eight-core activation shard, the MoE storage shard, DRAM;
- the block and injection bitwise the plain program's;
- traced: several gathering reads in one trace, replayed ``QWEN38_AG_REPLAYS`` times (default 3; the stress run takes
  thousands), the inputs rewritten from a pool between replays, every replay compared with the eager results;
- the request / take wiring (``gather_into`` / ``take_gathered`` / ``rekey_gathered``) on the served read.

``QWEN38_GR_PROFILE=1`` (with ``TT_METAL_DEVICE_PROFILER=1``) logs the per-call device time (first program start to
last program end, the slower chip; 8 calls in a trace, 3 replays, median) of the gathering program vs low_rank_gate +
ttnn.all_gather at rows 1, 5, 10, 20, whole tiles and (R <= 16, under the hint) the valid-rows form.

Run (hardware, under /data/tools/tt-hw):
    QWEN38_TP=2 QWEN38_FUSED_DEVICE_TEST=1 QWEN38_CHECKPOINT=/data/models/Qwen3.8-Flash-Next \\
        pytest models/demos/blackhole/qwen38_flash_next/tests/test_gr_gather_device.py -s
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
    assert_tensors_equal,
)
from models.demos.blackhole.qwen38_flash_next.tests.test_gr_fused_tp_device import _module
from models.demos.blackhole.qwen38_flash_next.ttnn import fused
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import _activation_memory_config
from models.demos.blackhole.qwen38_flash_next.ttnn.grids import MOE_STORAGE_CORES

pytestmark = [
    pytest.mark.skipif(
        os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1",
        reason="a device test: set QWEN38_FUSED_DEVICE_TEST=1 on a held 1 x QWEN38_TP mesh",
    ),
    pytest.mark.skipif(TP_SIZE != 2, reason="the gathering low_rank_gate is TP2's"),
]

PROFILER_ANALYSIS = "DEVICE KERNEL DURATION [ns]"
REPLAYS = int(os.environ.get("QWEN38_AG_REPLAYS") or "3")
# (logical rows, live-rows hint or None)
CASES = ((1, None), (4, None), (5, None), (10, None), (20, None), (32, None), (32, 5), (32, 10), (32, 16), (1, 1))
if os.environ.get("QWEN38_AG_CASES"):  # e.g. "1,32:5" (the simulator's subset)
    CASES = tuple(
        (int(c.split(":")[0]), int(c.split(":")[1]) if ":" in c else None)
        for c in os.environ["QWEN38_AG_CASES"].split(",")
    )
TRACE_READS = 4  # gathering reads back to back in one trace (the semaphores re-arm between programs)


def _layouts():
    return {
        "act8": _activation_memory_config(HIDDEN_SIZE, 8),
        "moe": _activation_memory_config(HIDDEN_SIZE, MOE_STORAGE_CORES),
        "dram": ttnn.DRAM_MEMORY_CONFIG,
    }


def _padded(tensor) -> list[torch.Tensor]:
    """Every device's tensor with its padding rows (the whole tile row)."""

    return [shard.cpu().to_torch_with_padded_shape() for shard in ttnn.get_device_tensors(tensor)]


def _assert_padded_equal(actual, expected, label: str) -> None:
    want = expected if isinstance(expected, list) else _padded(expected)
    got = _padded(actual)
    assert len(got) == len(want) == 2, label
    for device, (a, b) in enumerate(zip(got, want)):
        assert_tensors_equal(a.view(torch.int16) if a.dtype == torch.bfloat16 else a,
                             b.view(torch.int16) if b.dtype == torch.bfloat16 else b, f"{label}, device {device}")


@contextmanager
def _hint(live):
    if live is None:
        yield
    else:
        with fused.program.live_rows_hint(live):
            yield


def _front(module, residual):
    g = fused.gr_recip_last
    weights = module.weights
    gathered_stats, normalized, gathered = g.stats_recip_down_gather(
        residual, weights.norm_scale_rows, weights.down_inject
    )
    ttnn.deallocate(gathered_stats)
    return normalized, gathered


def _residual(harness, seed: int, rows: int, live: int | None = None):
    """Random residual rows; with ``live``, rows past it zero (the verify tile's padding rows, as the model's)."""

    generator = torch.Generator().manual_seed(seed)
    host = torch.randn((1, RESIDUAL_BRANCHES, rows, HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
    if live is not None:
        host[:, :, live:] = 0
    return harness.upload_sharded(host)


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 8_000_000}], indirect=True)
@pytest.mark.parametrize("block", ["attn", "mlp"])
@pytest.mark.parametrize("form", ["rows", "tiles"])
def test_gathering_low_rank_gate_bitwise_all_gather(tp_harness, block, form, monkeypatch):
    """``rows``: the served valid-rows form (under the hint, at most 16 live rows: only those travel; the residual's
    rows past the hint zero, as the model's hinted passes); ``tiles`` (QWEN38_GR_GATHER_ROWS=0): whole tiles, the
    residual's rows past the hint left random (the padding copied as it is)."""

    monkeypatch.setattr(fused.gr_read, "GATHER_ROWS", form == "rows")
    harness = tp_harness
    mesh = harness.mesh_device
    module, _ = _module(harness, block)
    lrg = fused.gr_read
    assert lrg.GATE_PIPE and lrg.gather_enabled(), "TP2 serves the gathering low_rank_gate by default"
    fused.gr_fold.line_semaphores(mesh)  # the line's global semaphores, before any trace capture
    fused.line_gather.semaphores(mesh)
    up = module.weights.up
    _, up_spill = lrg.chain_spills(module)
    layouts = _layouts()

    for index, (rows, live) in enumerate(CASES):
        residual = _residual(harness, 7700 + index, rows, live if form == "rows" else None)
        owned = [residual]
        try:
            with _hint(live):
                normalized, gathered = _front(module, residual)
                owned += [normalized, gathered]
                want_block, want_injection = lrg.low_rank_gate(gathered, normalized, up, up_spill=up_spill)
                owned += [want_block, want_injection]
                for name, memory_config in layouts.items():
                    label = f"GR {block} rows {rows} live {live} {name}"
                    want_full = ttnn.all_gather(want_block, dim=3, cluster_axis=1, memory_config=memory_config)
                    full = fused.program.allocate((1, 1, rows, HIDDEN_SIZE), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                                  memory_config)
                    got_block, got_injection = lrg.low_rank_gate(
                        gathered, normalized, up, up_spill=up_spill, gather=full
                    )
                    owned += [want_full, full, got_block, got_injection]
                    _assert_padded_equal(full, want_full, f"{label} gathered")
                    _assert_padded_equal(got_block, want_block, f"{label} block")
                    _assert_padded_equal(got_injection, want_injection, f"{label} injection")
                    assert full.memory_config() == want_full.memory_config(), label
        finally:
            for tensor in owned:
                ttnn.deallocate(tensor)


@pytest.mark.timeout(7200)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 8_000_000}], indirect=True)
@pytest.mark.parametrize("block", ["attn", "mlp"])
@pytest.mark.parametrize("rows,live", [(1, None), (32, 5), (4, None), (1, 1)])
def test_gathering_low_rank_gate_trace_replays(tp_harness, block, rows, live):
    """TRACE_READS gathering reads in one trace (alternating layouts), replayed REPLAYS times; between replays the
    inputs are rewritten from a pool of four eager inputs and every replay's outputs equal that input's eager ones."""

    harness = tp_harness
    mesh = harness.mesh_device
    module, _ = _module(harness, block)
    lrg = fused.gr_read
    fused.gr_fold.line_semaphores(mesh)
    fused.line_gather.semaphores(mesh)
    up = module.weights.up
    _, up_spill = lrg.chain_spills(module)
    layouts = list(_layouts().values())
    owned = []
    try:
        with _hint(live):
            pool = []  # (normalized, gathered partials) per input, and the eager outputs per read
            for p in range(4):
                residual = _residual(harness, 7800 + p, rows, live)
                normalized, gathered = _front(module, residual)
                ttnn.deallocate(residual)
                owned += [normalized, gathered]
                block_, injection = lrg.low_rank_gate(gathered, normalized, up, up_spill=up_spill)
                expected = []
                for k in range(TRACE_READS):
                    full = ttnn.all_gather(block_, dim=3, cluster_axis=1, memory_config=layouts[k % len(layouts)])
                    expected.append((_padded(block_), _padded(injection), _padded(full)))
                    ttnn.deallocate(full)
                ttnn.deallocate(block_)
                ttnn.deallocate(injection)
                pool.append(((normalized, gathered), expected))
            # the traced inputs: persistent copies the pool is written into
            in_normalized = ttnn.clone(pool[0][0][0], memory_config=pool[0][0][0].memory_config())
            in_gathered = ttnn.clone(pool[0][0][1], memory_config=pool[0][0][1].memory_config())
            owned += [in_normalized, in_gathered]
            fulls = [
                fused.program.allocate((1, 1, rows, HIDDEN_SIZE), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                       layouts[k % len(layouts)])
                for k in range(TRACE_READS)
            ]
            owned += fulls
            # eager warm-up (the plans and fabric connections are built outside the capture)
            for full in fulls:
                for tensor in lrg.low_rank_gate(in_gathered, in_normalized, up, up_spill=up_spill, gather=full):
                    ttnn.deallocate(tensor)
            trace = ttnn.begin_trace_capture(mesh, cq_id=0)
            try:
                outputs = [
                    lrg.low_rank_gate(in_gathered, in_normalized, up, up_spill=up_spill, gather=full)
                    for full in fulls
                ]
            finally:
                ttnn.end_trace_capture(mesh, trace, cq_id=0)
            owned += [t for pair in outputs for t in pair]
        try:
            for replay in range(REPLAYS):
                p = (replay * 7 + replay // 4) % len(pool)
                (normalized, gathered), expected = pool[p]
                ttnn.copy(normalized, in_normalized)
                ttnn.copy(gathered, in_gathered)
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                for k, ((block_, injection), full) in enumerate(zip(outputs, fulls)):
                    label = f"GR {block} rows {rows} live {live} replay {replay} read {k} input {p}"
                    want_block, want_injection, want_full = expected[k]
                    _assert_padded_equal(full, want_full, f"{label} gathered")
                    _assert_padded_equal(block_, want_block, f"{label} block")
                    _assert_padded_equal(injection, want_injection, f"{label} injection")
                if replay and replay % 500 == 0:
                    logger.info(f"GR {block} rows {rows} live {live}: {replay} replays bitwise")
            logger.info(f"GR {block} rows {rows} live {live}: {REPLAYS} replays x {TRACE_READS} reads bitwise")
        finally:
            ttnn.release_trace(mesh, trace)
    finally:
        for tensor in owned:
            if tensor.is_allocated():
                ttnn.deallocate(tensor)


class _Consumer:
    def __init__(self, memory_config, rows=None):
        self.memory_config, self.rows = memory_config, rows

    def fused_gather_memory_config(self, rows):
        return self.memory_config if self.rows is None or rows == self.rows else None


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 4_000_000}], indirect=True)
def test_gather_request_take(tp_harness):
    """The served read inside ``gather_into``: the consumer takes the gathered block (or a view's, or a copy's after
    ``rekey_gathered``), bitwise ``ttnn.all_gather``; a mismatched layout or rows is refused (None, freed)."""

    harness = tp_harness
    mesh = harness.mesh_device
    module, _ = _module(harness, "attn")
    lrg = fused.gr_read
    fused.gr_fold.line_semaphores(mesh)
    fused.line_gather.semaphores(mesh)
    layout = _layouts()["act8"]
    residual = _residual(harness, 7900, 32, live=5)
    owned = [residual]
    try:
        with fused.program.live_rows_hint(5), lrg.gather_into(_Consumer(layout)):
            block_, state = fused.gr_recip_last.gr_read_recip_last(module, residual)
        owned += [block_, state.injection]
        assert lrg.take_gathered(block_, ttnn.DRAM_MEMORY_CONFIG) is None, "a layout mismatch is refused"
        with fused.program.live_rows_hint(5), lrg.gather_into(_Consumer(layout)):
            block_, state = fused.gr_recip_last.gr_read_recip_last(module, residual)
        owned += [block_, state.injection]
        full = lrg.take_gathered(block_, layout)
        assert full is not None, "the consumer takes the read's gather"
        owned.append(full)
        want = ttnn.all_gather(block_, dim=3, cluster_axis=1, memory_config=layout)
        owned.append(want)
        _assert_padded_equal(full, want, "served read gathered")
        assert lrg.take_gathered(block_, layout) is None, "taken once"
        # a copy of the first rows (the MoE input slice), rekeyed
        with fused.program.live_rows_hint(5), lrg.gather_into(_Consumer(layout, 5), 5):
            block_, state = fused.gr_recip_last.gr_read_recip_last(module, residual)
        owned += [block_, state.injection]
        rows5 = ttnn.slice(block_, (0, 0, 0, 0), (1, 1, 5, int(block_.shape[3])), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        owned.append(rows5)
        lrg.rekey_gathered(block_, rows5)
        full = lrg.take_gathered(rows5, layout)
        assert full is not None, "the copy takes the rekeyed gather"
        owned.append(full)
        want = ttnn.all_gather(rows5, dim=3, cluster_axis=1, memory_config=layout)
        owned.append(want)
        _assert_padded_equal(full, want, "rekeyed gathered")
        # off the request: nothing gathered
        block_, state = fused.gr_recip_last.gr_read_recip_last(module, residual)
        owned += [block_, state.injection]
        assert lrg.take_gathered(block_, layout) is None
    finally:
        for tensor in owned:
            if tensor.is_allocated():
                ttnn.deallocate(tensor)


def _traced_call_us(mesh, run, programs: int, calls: int = 8, replays: int = 3) -> float:
    """Median per-call device time (us) of ``calls`` calls captured in one trace and replayed ``replays`` times: each
    call's first program start to its last program end, the slower chip. ``run`` returns the tensors it allocated."""

    for tensor in run():  # eager: compile, plans, program cache
        ttnn.deallocate(tensor)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        outputs = [run() for _ in range(calls)]
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    seen = set()

    def drain():
        ttnn.synchronize_device(mesh)
        ttnn.ReadDeviceProfiler(mesh)
        fresh = {}
        for chip, entries in (ttnn.get_latest_programs_perf_data() or {}).items():
            for p in entries:
                r = p.program_analyses_results.get(PROFILER_ANALYSIS)
                if r is None:
                    continue
                key = (int(chip), int(p.program_execution_uid.runtime_id), int(r.start_timestamp))
                if key not in seen:
                    seen.add(key)
                    fresh.setdefault(int(chip), []).append((int(r.start_timestamp), int(r.start_timestamp) + int(r.duration)))
        return fresh

    drain()
    per_call = []
    try:
        for _ in range(replays):
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            fresh = drain()
            assert fresh, "no device profiler data: run with TT_METAL_DEVICE_PROFILER=1"
            spans = [0.0] * calls
            for chip, entries in fresh.items():
                entries.sort()
                assert len(entries) == calls * programs, f"chip {chip}: {len(entries)} programs for {calls} x {programs}"
                for c in range(calls):
                    group = entries[c * programs : (c + 1) * programs]
                    spans[c] = max(spans[c], max(e for _, e in group) - group[0][0])
            per_call += spans
    finally:
        ttnn.release_trace(mesh, trace)
        for tensors in outputs:
            for tensor in tensors:
                if tensor.is_allocated():
                    ttnn.deallocate(tensor)
    return sorted(per_call)[len(per_call) // 2] / 1e3


@pytest.mark.timeout(1800)
@pytest.mark.skipif(os.environ.get("QWEN38_GR_PROFILE") != "1", reason="the micro needs QWEN38_GR_PROFILE=1")
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 4_000_000}], indirect=True)
@pytest.mark.parametrize("block", ["attn", "mlp"])
def test_gathering_low_rank_gate_micro(tp_harness, block):
    harness = tp_harness
    mesh = harness.mesh_device
    module, _ = _module(harness, block)
    lrg = fused.gr_read
    fused.gr_fold.line_semaphores(mesh)
    fused.line_gather.semaphores(mesh)
    up = module.weights.up
    _, up_spill = lrg.chain_spills(module)
    layout = _layouts()["act8"]
    for index, rows in enumerate((1, 5, 10, 20)):
        # the whole-tile form (no hint: the plain decode step's rows) and, at R <= 16, the valid-rows form (hint R:
        # the MTP verify / batch passes; the residual's rows past R zero)
        for hint in (None, rows) if rows <= 16 else (None,):
            residual = _residual(harness, 7950 + index, rows, hint)
            with _hint(hint):
                normalized, gathered = _front(module, residual)

                def fold():
                    full = fused.program.allocate((1, 1, rows, HIDDEN_SIZE), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                                  layout)
                    return [*lrg.low_rank_gate(gathered, normalized, up, up_spill=up_spill, gather=full), full]

                def plain():
                    pair = lrg.low_rank_gate(gathered, normalized, up, up_spill=up_spill)
                    return [*pair, ttnn.all_gather(pair[0], dim=3, cluster_axis=1, memory_config=layout)]

                def gate_only():
                    return list(lrg.low_rank_gate(gathered, normalized, up, up_spill=up_spill))

                fold_us = _traced_call_us(mesh, fold, 1)
                plain_us = _traced_call_us(mesh, plain, 2)
                gate_us = _traced_call_us(mesh, gate_only, 1)
            form = "rows" if hint is not None and lrg.GATHER_ROWS else "tiles"
            logger.info(
                f"AG1 micro GR {block} R={rows} {form}: gathering low_rank_gate {fold_us:.2f} us, low_rank_gate + "
                f"all_gather {plain_us:.2f} us (low_rank_gate alone {gate_us:.2f} us)"
            )
            for tensor in (residual, normalized, gathered):
                ttnn.deallocate(tensor)
