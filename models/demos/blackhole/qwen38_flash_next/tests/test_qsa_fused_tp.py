# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The fused QSA programs at the process's TP (``QWEN38_TP`` 4, 2 or 1) on the 1 x TP mesh, on the real checkpoint.

``test_qsa_fused_against_composed``: one layer as two modules over the same weights, the composed chains
(``QWEN38_FUSED_OFF=all``) and the default fused programs, run through the same prefill plan (32/128-row chunks,
1024-row slabs past the 2048-token index budget), the eager hand-off and position-generic decode steps: every pass's
output and every step's state (KV cache, staging, compressed index cache, raw-key ring) must be bitwise the composed
module's, and both against the dense reference (``test_qsa_tp``'s oracle rows).

``test_qsa_fused_device_time`` (``QWEN38_QSA_TIMING=1``): one layer's body captured in a trace and replayed, composed
versus fused: the generic decode step (R = 1), a 32-row and a 128-row chunk and a 2048-row slab; device time per call
with host dispatch removed. The decode step also runs untraced: wall time per call with host dispatch included.

Run:  QWEN38_FUSED_DEVICE_TEST=1 QWEN38_TP=<1|2|4> pytest models/demos/blackhole/qwen38_flash_next/tests/test_qsa_fused_tp.py
Env:  as test_qsa_tp.py (QWEN38_CHECKPOINT, QWEN38_CACHE_ROOT, QWEN38_QSA_ORACLE_CACHE).
"""

from __future__ import annotations

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import run_for_blackhole
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import HIDDEN_SIZE, pcc
from models.demos.blackhole.qwen38_flash_next.tests.test_qsa_tp import (
    PREFILL_LAYER,
    QSA_DEVICE_PARAMS,
    _oracle_rows,
    _prefill_inputs,
    _QSAHarness,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import fused
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.qsa import (
    Qwen38TTNNQSA,
    Qwen38TTNNQSAChunkConstants,
    Qwen38TTNNQSAPositionConstants,
    chunk_handoff_ring_select_rows,
    derive_qsa_chunk_inputs,
    derive_qsa_position_inputs,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1",
    reason="a device test: set QWEN38_FUSED_DEVICE_TEST=1 on a held 1 x QWEN38_TP mesh",
)

TRACED_PARAMS = {**QSA_DEVICE_PARAMS, "trace_region_size": 64_000_000}
QSA_FUSED = (
    "qsa_index_tail",
    "qsa_main_tail",
    "qsa_post_attention",
    "qsa_widen_partial",
    "qsa_selection_row",
    "qsa_score_merge",
    "qsa_rows",
    "qsa_rows_post_attention",
)
# (rows, start) passes, then the decode steps after the hand-off: the long plan's slabs put the decode steps past the
# index budget (the top-k drops blocks), its chunks run the 128- and 32-row forms
FUSED_PLAN = "long"
PLANS = {"long": ([(1024, 0), (1024, 1024), (128, 2048), (32, 2176)], 6)}


def _module(harness, weights, layer_index: int, *, composed: bool, monkeypatch) -> Qwen38TTNNQSA:
    """The QSA module over ``weights`` with every fused program off (``composed``) or the defaults admitted at this TP;
    the switches are read at construction."""

    with monkeypatch.context() as patch:
        patch.delenv("QWEN38_FUSED", raising=False)
        if composed:
            patch.setenv("QWEN38_FUSED_OFF", "all")
        else:
            patch.delenv("QWEN38_FUSED_OFF", raising=False)
        return Qwen38TTNNQSA(
            harness.mesh_device,
            harness.contract,
            weights,
            layer_index=layer_index,
            rms_norm_eps=harness.config.rms_norm_eps,
            max_context=harness.config.max_position_embeddings,
            allocated_context=weights_allocated_context(),
            collective_topology=harness.topology,
        )


def weights_allocated_context() -> int:
    from models.demos.blackhole.qwen38_flash_next.ttnn.builder import RESIDENT_DEFAULT_QSA_CACHE_CAPACITY

    return RESIDENT_DEFAULT_QSA_CACHE_CAPACITY


def _bound_programs(module: Qwen38TTNNQSA) -> dict[str, bool]:
    return {
        "index_tail": module._index_tail_fused is not None,
        "main_tail": module._main_tail_fused is not None,
        "post_attention": module._post_attention_fused is not None,
        "widen_partial": module._widen_partial_fused is not None,
        "selection_row": module._selection_row_fused is not None,
        "score_merge": module._score_merge_fused is not None,
        "rows": module._rows_fused is not None,
    }


def _download_state(harness, state) -> dict[str, list[torch.Tensor]]:
    """Every device's copy of the generic state's buffers (the KV cache rows written so far are compared whole)."""

    out = {}
    for name in ("packed_kv_cache", "kv_staging", "compressed_index_cache", "raw_key_ring"):
        tensor = getattr(state, name)
        out[name] = [ttnn.to_torch(shard) for shard in ttnn.get_device_tensors(tensor)]
    return out


class _Plan:
    """One module's run of a prefill plan, hand-off and decode steps; returns every pass's / step's output rows."""

    def __init__(self, harness, plan: str) -> None:
        self.harness = harness
        self.passes, self.steps = PLANS[plan]
        self.hidden, self.cos, self.sin = _prefill_inputs(harness.config, plan)

    def rope_rows(self, table: torch.Tensor, positions):
        return self.harness.upload_replicated(table[0, list(positions)].reshape(1, 1, -1, 64))

    def scalar(self, value: int):
        return self.harness.upload_replicated(
            torch.tensor([[[[value]]]]), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
        )

    def run(self, module: Qwen38TTNNQSA, *, states_after_steps: bool = False):
        harness, mesh, contract = self.harness, self.harness.mesh_device, self.harness.contract
        blocks = module.allocated_compressed_blocks
        position_constants = Qwen38TTNNQSAPositionConstants.build(mesh, contract, blocks)
        state = module.allocate_generic_state()
        chunk_states, chunk_constants = {}, {}
        outputs: dict[str, torch.Tensor] = {}
        states: dict[str, dict] = {}
        prefilled = sum(rows for rows, _ in self.passes)
        try:
            for rows, start in self.passes:
                if rows not in chunk_constants:
                    chunk_constants[rows] = Qwen38TTNNQSAChunkConstants.build(mesh, contract, blocks, rows=rows)
                    chunk_states[rows] = module.allocate_chunk_state(rows)
                constants = chunk_constants[rows]
                position = self.scalar(start)
                chunk = derive_qsa_chunk_inputs(position, position_constants, constants)
                block_positions = [min(start + 4 * i, start + rows - 4) for i in range(constants.block_tiles * 32)]
                ropes = (
                    self.rope_rows(self.cos, range(start, start + rows)),
                    self.rope_rows(self.sin, range(start, start + rows)),
                    self.rope_rows(self.cos, block_positions),
                    self.rope_rows(self.sin, block_positions),
                )
                hidden_rows = harness.upload_sharded(
                    self.hidden[:, start : start + rows].reshape(1, 1, rows, HIDDEN_SIZE)
                )
                output = module.forward_chunk_generic(
                    hidden_rows,
                    state,
                    chunk_states[rows],
                    cos=ropes[0],
                    sin=ropes[1],
                    block_start_cos=ropes[2],
                    block_start_sin=ropes[3],
                    chunk=chunk,
                    constants=constants,
                )
                outputs[f"{rows}-row pass at P={start}"] = harness.download_sharded(output).reshape(rows, HIDDEN_SIZE)
                for tensor in (output, hidden_rows, position, *ropes):
                    ttnn.deallocate(tensor)
                chunk.deallocate()
            ring_select = harness.upload_replicated(chunk_handoff_ring_select_rows(prefilled))
            module.handoff_chunk_state(state, chunk_states[32], ring_select=ring_select, open_block=prefilled % 32 != 0)
            ttnn.deallocate(ring_select)
            for position in range(prefilled, prefilled + self.steps):
                device_position = self.scalar(position)
                inputs = derive_qsa_position_inputs(device_position, position_constants)
                token = harness.upload_sharded(self.hidden[:, position : position + 1].reshape(1, 1, 1, HIDDEN_SIZE))
                ropes = (
                    self.rope_rows(self.cos, [position]),
                    self.rope_rows(self.sin, [position]),
                    self.rope_rows(self.cos, [position & ~3]),
                    self.rope_rows(self.sin, [position & ~3]),
                )
                output = module.forward_decode_generic(
                    token,
                    state,
                    cos=ropes[0],
                    sin=ropes[1],
                    block_start_cos=ropes[2],
                    block_start_sin=ropes[3],
                    position=inputs,
                )
                outputs[f"generic decode P={position}"] = harness.download_sharded(output).reshape(1, HIDDEN_SIZE)
                if states_after_steps:
                    states[f"P={position}"] = _download_state(harness, state)
                for tensor in (output, token, device_position, *ropes):
                    ttnn.deallocate(tensor)
                inputs.deallocate()
        finally:
            for chunk_state in chunk_states.values():
                module.release_chunk_state(chunk_state)
            for constants in chunk_constants.values():
                constants.deallocate()
            module.release_generic_state(state)
            position_constants.deallocate()
        return outputs, states


@run_for_blackhole()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [QSA_DEVICE_PARAMS], indirect=True)
def test_qsa_fused_against_composed(mesh_device, tmp_path, device_checkpoint_dir, monkeypatch, pcc_thresholds):
    harness = _QSAHarness(mesh_device, tmp_path, device_checkpoint_dir)
    weights, reference_module = harness.layer(PREFILL_LAYER)
    reference_module.deallocate()
    composed = _module(harness, weights, PREFILL_LAYER, composed=True, monkeypatch=monkeypatch)
    fused_module = _module(harness, weights, PREFILL_LAYER, composed=False, monkeypatch=monkeypatch)
    bound = _bound_programs(fused_module)
    logger.info(f"TP{TP_SIZE} fused programs bound: {bound}")
    assert not any(_bound_programs(composed).values())
    plan = _Plan(harness, FUSED_PLAN)
    try:
        want, want_states = plan.run(composed, states_after_steps=True)
        got, got_states = plan.run(fused_module, states_after_steps=True)
    finally:
        composed.deallocate()
        fused_module.deallocate()
        weights.deallocate()
    expected = _oracle_rows(harness.checkpoint, FUSED_PLAN)
    prefilled = sum(rows for rows, _ in PLANS[FUSED_PLAN][0])
    failures = []
    for label, rows in want.items():
        same = torch.equal(got[label], rows)
        if label.startswith("generic decode"):
            position = int(label.split("=")[1])
            reference = expected[position : position + 1]
        else:
            rows_count, start = int(label.split("-")[0]), int(label.split("=")[1])
            reference = expected[start : start + rows_count]
        score_fused, score_composed = pcc(got[label], reference), pcc(rows, reference)
        diff = (got[label] - rows).abs().max().item()
        logger.info(
            f"TP{TP_SIZE} {label}: fused == composed {same} (max |diff| {diff:.3g}); PCC vs oracle fused "
            f"{score_fused:.6f} composed {score_composed:.6f}"
        )
        if not same:
            failures.append(label)
        assert score_fused >= pcc_thresholds["test_qsa_tp"], f"{label}: fused PCC {score_fused}"
    for step, buffers in want_states.items():
        for name, shards in buffers.items():
            for device, (a, b) in enumerate(zip(got_states[step][name], shards)):
                if not torch.equal(a, b):
                    failures.append(f"{step} {name} device {device}")
    assert prefilled == 2208
    assert not failures, f"fused differs from composed at: {failures}"


# ------------------------------------------------------------------------------------------------- device time


def _replay_time(mesh, run, replays: int) -> float:
    """``run()`` once eagerly (compiles), captured in a trace, replayed ``replays`` times: seconds per replay."""

    for tensor in run():
        ttnn.deallocate(tensor)
    ttnn.synchronize_device(mesh)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    outputs = run()
    ttnn.end_trace_capture(mesh, trace, cq_id=0)
    try:
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
        start = time.perf_counter()
        for _ in range(replays):
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        return (time.perf_counter() - start) / replays
    finally:
        ttnn.release_trace(mesh, trace)
        for tensor in outputs:
            ttnn.deallocate(tensor)


def _eager_time(mesh, run, calls: int) -> float:
    """``run()`` ``calls`` times eagerly (after a warm-up call), synchronized once at the end: wall seconds per call,
    host dispatch included (what an untraced decode step costs when the host, not the device, is the bound)."""

    for tensor in run():
        ttnn.deallocate(tensor)
    ttnn.synchronize_device(mesh)
    start = time.perf_counter()
    for _ in range(calls):
        for tensor in run():
            ttnn.deallocate(tensor)
    ttnn.synchronize_device(mesh)
    return (time.perf_counter() - start) / calls


def _time_module(harness, module: Qwen38TTNNQSA, forms, position: int) -> dict[str, float]:
    mesh, contract = harness.mesh_device, harness.contract
    blocks = module.allocated_compressed_blocks
    generator = torch.Generator().manual_seed(77)
    position_constants = Qwen38TTNNQSAPositionConstants.build(mesh, contract, blocks)
    state = module.allocate_generic_state()
    times = {}
    owned = []

    def rope(rows: int):
        return harness.upload_replicated((torch.rand(1, 1, rows, 64, generator=generator) - 0.5).to(torch.bfloat16))

    def scalar(value: int):
        return harness.upload_replicated(torch.tensor([[[[value]]]]), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)

    try:
        for form in forms:
            if form == 1:
                device_position = scalar(position)
                inputs = derive_qsa_position_inputs(device_position, position_constants)
                token = harness.upload_sharded(torch.randn(1, 1, 1, HIDDEN_SIZE, generator=generator))
                ropes = [rope(1) for _ in range(4)]
                owned += [device_position, token, *ropes]

                def run():
                    return (
                        module.forward_decode_generic(
                            token,
                            state,
                            cos=ropes[0],
                            sin=ropes[1],
                            block_start_cos=ropes[2],
                            block_start_sin=ropes[3],
                            position=inputs,
                        ),
                    )

                times["decode R=1"] = _replay_time(mesh, run, 50)
                times["decode R=1 eager (host dispatch included)"] = _eager_time(mesh, run, 20)
                inputs.deallocate()
                continue
            rows = form
            constants = Qwen38TTNNQSAChunkConstants.build(mesh, contract, blocks, rows=rows)
            chunk_state = module.allocate_chunk_state(rows)
            start = CHUNK_START  # a multiple of every form's rows
            device_position = scalar(start)
            chunk = derive_qsa_chunk_inputs(device_position, position_constants, constants)
            hidden_rows = harness.upload_sharded(torch.randn(1, 1, rows, HIDDEN_SIZE, generator=generator))
            ropes = [rope(rows), rope(rows), rope(constants.block_tiles * 32), rope(constants.block_tiles * 32)]
            owned += [device_position, hidden_rows, *ropes]

            def run_chunk():
                return (
                    module.forward_chunk_generic(
                        hidden_rows,
                        state,
                        chunk_state,
                        cos=ropes[0],
                        sin=ropes[1],
                        block_start_cos=ropes[2],
                        block_start_sin=ropes[3],
                        chunk=chunk,
                        constants=constants,
                    ),
                )

            times[f"{rows}-row pass"] = _replay_time(mesh, run_chunk, 20 if rows <= 128 else 4)
            chunk.deallocate()
            module.release_chunk_state(chunk_state)
            constants.deallocate()
    finally:
        for tensor in owned:
            if tensor.is_allocated():
                ttnn.deallocate(tensor)
        module.release_generic_state(state)
        position_constants.deallocate()
    return times


CHUNK_START = 4096
TIMED_FORMS = tuple(int(v) for v in os.environ.get("QWEN38_QSA_TIMING_FORMS", "1,32,128,2048").split(","))


@pytest.mark.skipif(os.environ.get("QWEN38_QSA_TIMING") != "1", reason="set QWEN38_QSA_TIMING=1 for the device time")
@run_for_blackhole()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [TRACED_PARAMS], indirect=True)
def test_qsa_fused_device_time(mesh_device, tmp_path, device_checkpoint_dir, monkeypatch):
    harness = _QSAHarness(mesh_device, tmp_path, device_checkpoint_dir)
    weights, reference_module = harness.layer(PREFILL_LAYER)
    reference_module.deallocate()
    position = int(os.environ.get("QWEN38_QSA_TIMING_POSITION", "8200"))
    results = {}
    for label, composed in (("composed", True), ("fused", False)):
        module = _module(harness, weights, PREFILL_LAYER, composed=composed, monkeypatch=monkeypatch)
        try:
            logger.info(f"TP{TP_SIZE} {label}: bound {_bound_programs(module)}")
            results[label] = _time_module(harness, module, TIMED_FORMS, position)
        finally:
            module.deallocate()
    weights.deallocate()
    load = os.getloadavg()
    for form in results["composed"]:
        c, f = results["composed"][form] * 1e3, results["fused"][form] * 1e3
        kind = "wall" if "eager" in form else "device"
        logger.info(
            f"QSA {kind} time TP{TP_SIZE} {form} at P~{position}: composed {c:.3f} ms, fused {f:.3f} ms "
            f"({c / f:.2f}x; load {load[0]:.1f})"
        )
