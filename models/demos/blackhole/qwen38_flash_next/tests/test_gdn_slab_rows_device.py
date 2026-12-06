# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gdn_slab_rows`` (the fused prefill-slab GDN body) against the composed slab body, bitwise, on one checkpoint layer.

Decode 5 positions (a non-trivial recurrent state and FIR history), then one slab pass from that state twice: the
fused body (``gdn_pre_rows`` + the chunk prims + ``gdn_post_rows``) and the composed chain
(``gdn_slab_rows.rows_body_chain``), on the same rows state and input. The pass's output rows and final recurrent state
must be bitwise equal; then the fused pass is committed and two more decode positions run, and those outputs are checked
against the oracle as in ``test_gdn_tp_slab``. Slabs 512 and 2048 rows (the streamed prefill's two forms) and 256.

``test_gdn_slab_rows_padded_bitwise``: the same on a padded slab (the streamed prefill's last pass: ``real`` real rows,
the rest pad rows of random hidden), the fused body with ``gdn_pre_rows``' row count against the masked chain
(``rows_body_chain(padding=)``); the fused pass is committed with ``commit_rows_padded`` and the next decode positions
continue from the last real row (oracle PCC).

``QWEN38_GDN_SLAB_TIMING=1`` also logs the synchronized wall time of both bodies (mean of 5 passes after a warm one).

Run:  QWEN38_FUSED_DEVICE_TEST=1 QWEN38_TP=2 pytest models/demos/blackhole/qwen38_flash_next/tests/test_gdn_slab_rows_device.py
Env:  as test_gdn_tp.py (MODEL_WEIGHTS_DIR / QWEN38_CHECKPOINT; TT_MESH_GRAPH_DESC_PATH on the 400G pair at TP2).
"""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import run_for_blackhole
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import HIDDEN_SIZE, pcc
from models.demos.blackhole.qwen38_flash_next.tests.test_gdn_tp import (  # noqa: F401 (fixture)
    GDN_DEVICE_PARAMS,
    PROJECTION_DTYPES,
    gdn_harness,
    pytestmark,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import fused
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.gdn import CONV_KERNEL_SIZE, build_rows_padding, refill_rows_padding


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))


@run_for_blackhole()
@pytest.mark.timeout(3600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [GDN_DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("slab_rows", [512, 2048, 256])
def test_gdn_slab_rows_bitwise(gdn_harness, slab_rows, pcc_thresholds, record_property):
    if not fused.enabled(fused.gdn_slab_rows.NAME):
        pytest.skip(f"gdn_slab_rows does not serve at TP{TP_SIZE} (or is switched off)")
    harness = gdn_harness
    weights, module, reference = harness.build(0, PROJECTION_DTYPES["bf8"])
    generator = torch.Generator().manual_seed(3100 + slab_rows)
    sizes = (5, slab_rows, 2)
    hidden = torch.randn((1, sum(sizes), HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
    segments = torch.split(hidden, sizes, dim=1)
    expected, reference_state = [], None
    for segment in segments:
        output, reference_state = reference.forward(segment, reference_state)
        expected.append(output)

    state = module.allocate_state()
    constants = module.allocate_rows_constants(slab_rows)
    rows_state = module.allocate_rows_state(constants)
    rows_input = None
    try:
        assert rows_state.slab_buffers is not None, "the slab rows state carries no gdn_slab_rows constants"

        def decode(segment):
            outputs = []
            for row in range(segment.shape[1]):
                token = harness.upload_sharded(segment[:, row : row + 1].reshape(1, 1, 1, HIDDEN_SIZE))
                result = module.forward_decode(token, state)
                outputs.append(harness.download_sharded(result.hidden_sharded))
                ttnn.deallocate(token)
                ttnn.deallocate(result.hidden_sharded)
            return torch.cat(outputs, dim=2)

        got = [decode(segments[0])]
        module.sync_rows_history_from_state(state, rows_state)
        rows_input = harness.upload_sharded(segments[1].reshape(1, 1, slab_rows, HIDDEN_SIZE))

        def slab_pass(body):
            module._rows_slab_call = body
            result = module.forward_rows(rows_input, state, rows_state)
            return (
                result,
                harness.download_sharded(result.hidden_rows),
                harness.download_sharded(result.final_state, dim=1),
            )

        chain_result, chain_rows, chain_state = slab_pass(fused.gdn_slab_rows.rows_body_chain)
        ttnn.deallocate(chain_result.final_state)
        # the history the commit must land: the chain's q|k|v rows T-3..T-1 in rows 0..2 of a zero tile
        chain_qkv = harness.download_sharded(rows_state.qkv)
        expected_history = torch.zeros_like(chain_qkv[:, :, :32, :])
        expected_history[:, :, :3, :] = chain_qkv[:, :, slab_rows - 3 :, :]
        fused_result, fused_rows, fused_state = slab_pass(fused.gdn_slab_rows.rows_body_slab)
        rows_equal, state_equal = _bits_equal(fused_rows, chain_rows), _bits_equal(fused_state, chain_state)
        logger.info(
            f"TP{TP_SIZE} slab {slab_rows}: output rows bitwise {rows_equal} (max |d| "
            f"{(fused_rows - chain_rows).abs().max().item():.3e}), final state bitwise {state_equal} (max |d| "
            f"{(fused_state - chain_state).abs().max().item():.3e})"
        )
        record_property("rows_bitwise", rows_equal)
        record_property("state_bitwise", state_equal)
        assert rows_equal and state_equal

        if os.environ.get("QWEN38_GDN_SLAB_TIMING") == "1":
            for name, body in (
                ("chain", fused.gdn_slab_rows.rows_body_chain),
                ("fused", fused.gdn_slab_rows.rows_body_slab),
            ):
                module._rows_slab_call = body
                times = []
                for _ in range(6):
                    ttnn.synchronize_device(harness.mesh_device)
                    started = time.perf_counter()
                    timed = module.forward_rows(rows_input, state, rows_state)
                    ttnn.synchronize_device(harness.mesh_device)
                    times.append(time.perf_counter() - started)
                    ttnn.deallocate(timed.final_state)
                logger.info(f"TP{TP_SIZE} slab {slab_rows} {name} body: {1e3 * sum(times[1:]) / 5:.2f} ms")

        got.append(fused_rows)
        module.commit_rows_full(state, rows_state, fused_result.final_state)
        history = harness.download_sharded(rows_state.history)
        history_equal = history.shape == expected_history.shape and torch.equal(
            history.contiguous().view(torch.int32), expected_history.contiguous().view(torch.int32)
        )
        logger.info(f"TP{TP_SIZE} slab {slab_rows}: committed FIR history bitwise the chain's rows {history_equal}")
        assert history_equal, "the fused pass's committed FIR history differs from the chain's q|k|v rows T-3..T-1"
        state.conv_phase = (sizes[0] + slab_rows) % CONV_KERNEL_SIZE
        module.sync_state_from_rows_history(rows_state, state)
        got.append(decode(segments[2]))
        for index, (actual, reference_rows) in enumerate(zip(got, expected)):
            score = pcc(actual.reshape(-1, HIDDEN_SIZE), reference_rows.reshape(-1, HIDDEN_SIZE))
            logger.info(f"TP{TP_SIZE} slab {slab_rows} segment {index} ({sizes[index]} rows): PCC {score:.6f}")
            assert score >= pcc_thresholds["test_gdn_tp"], f"segment {index}: PCC {score:.6f}"
    finally:
        module._rows_slab_call = fused.resolve_admitted(fused.gdn_slab_rows.NAME)
        if rows_input is not None:
            ttnn.deallocate(rows_input)
        rows_state.deallocate()
        constants.deallocate()
        state.deallocate()
        weights.deallocate()


@run_for_blackhole()
@pytest.mark.timeout(3600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [GDN_DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("slab_rows,real", [(2048, 1344), (2048, 32), (512, 480)])
def test_gdn_slab_rows_padded_bitwise(gdn_harness, slab_rows, real, pcc_thresholds, record_property):
    if not fused.enabled(fused.gdn_slab_rows.NAME):
        pytest.skip(f"gdn_slab_rows does not serve at TP{TP_SIZE} (or is switched off)")
    harness = gdn_harness
    weights, module, reference = harness.build(0, PROJECTION_DTYPES["bf8"])
    generator = torch.Generator().manual_seed(4100 + slab_rows + real)
    sizes = (5, real, 2)
    hidden = torch.randn((1, sum(sizes), HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
    pad_rows = torch.randn((1, slab_rows - real, HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
    segments = torch.split(hidden, sizes, dim=1)
    expected, reference_state = [], None
    for segment in segments:
        output, reference_state = reference.forward(segment, reference_state)
        expected.append(output)

    state = module.allocate_state()
    constants = module.allocate_rows_constants(slab_rows)
    rows_state = module.allocate_rows_state(constants)
    padding = build_rows_padding(harness.mesh_device, real, slab_rows)
    rows_input = None
    try:
        assert rows_state.slab_buffers is not None, "the slab rows state carries no gdn_slab_rows constants"
        assert fused.gdn_slab_rows.admits(module, None, rows_state, state, padding=padding)

        def decode(segment):
            outputs = []
            for row in range(segment.shape[1]):
                token = harness.upload_sharded(segment[:, row : row + 1].reshape(1, 1, 1, HIDDEN_SIZE))
                result = module.forward_decode(token, state)
                outputs.append(harness.download_sharded(result.hidden_sharded))
                ttnn.deallocate(token)
                ttnn.deallocate(result.hidden_sharded)
            return torch.cat(outputs, dim=2)

        got = [decode(segments[0])]
        module.sync_rows_history_from_state(state, rows_state)
        slab_input = torch.cat([segments[1], pad_rows], dim=1)
        rows_input = harness.upload_sharded(slab_input.reshape(1, 1, slab_rows, HIDDEN_SIZE))

        def slab_pass(body, pass_padding=padding):
            module._rows_slab_call = body
            result = module.forward_rows(rows_input, state, rows_state, padding=pass_padding)
            return (
                result,
                harness.download_sharded(result.hidden_rows),
                harness.download_sharded(result.final_state, dim=1),
            )

        chain_result, chain_rows, chain_state = slab_pass(fused.gdn_slab_rows.rows_body_chain)
        ttnn.deallocate(chain_result.final_state)
        fused_result, fused_rows, fused_state = slab_pass(fused.gdn_slab_rows.rows_body_slab)
        # Q4c: the rows-word program (the traced padded bodies' form) on a persistent padding built for another real
        # count, refilled with this pass's images: the program reads the word, so it must give the runtime-arg bits
        other = slab_rows - 32 if real != slab_rows - 32 else 32
        word_padding = build_rows_padding(harness.mesh_device, other, slab_rows, rows_word=True)
        try:
            refill_rows_padding(word_padding, real)
            word_result, word_rows, word_state = slab_pass(fused.gdn_slab_rows.rows_body_slab, word_padding)
            ttnn.deallocate(word_result.final_state)
        finally:
            word_padding.deallocate()
        word_equal = _bits_equal(word_rows, fused_rows) and _bits_equal(word_state, fused_state)
        logger.info(f"TP{TP_SIZE} padded slab {slab_rows} real {real}: rows word vs runtime arg bitwise {word_equal}")
        record_property("rows_word_bitwise", word_equal)
        assert word_equal
        rows_equal, state_equal = _bits_equal(fused_rows, chain_rows), _bits_equal(fused_state, chain_state)
        real_equal = _bits_equal(fused_rows[..., :real, :], chain_rows[..., :real, :])
        logger.info(
            f"TP{TP_SIZE} padded slab {slab_rows} real {real}: output rows bitwise {rows_equal} (real rows "
            f"{real_equal}, max |d| {(fused_rows - chain_rows).abs().max().item():.3e}), final state bitwise "
            f"{state_equal} (max |d| {(fused_state - chain_state).abs().max().item():.3e})"
        )
        record_property("rows_bitwise", rows_equal)
        record_property("state_bitwise", state_equal)
        assert rows_equal and state_equal

        got.append(fused_rows[..., :real, :])
        module.commit_rows_padded(state, rows_state, fused_result.final_state, padding)
        state.conv_phase = (sizes[0] + real) % CONV_KERNEL_SIZE
        module.sync_state_from_rows_history(rows_state, state)
        got.append(decode(segments[2]))
        for index, (actual, reference_rows) in enumerate(zip(got, expected)):
            score = pcc(actual.reshape(-1, HIDDEN_SIZE), reference_rows.reshape(-1, HIDDEN_SIZE))
            logger.info(f"TP{TP_SIZE} padded slab {slab_rows}/{real} segment {index} ({sizes[index]} rows): PCC {score:.6f}")
            assert score >= pcc_thresholds["test_gdn_tp"], f"segment {index}: PCC {score:.6f}"
    finally:
        module._rows_slab_call = fused.resolve_admitted(fused.gdn_slab_rows.NAME)
        if rows_input is not None:
            ttnn.deallocate(rows_input)
        padding.deallocate()
        rows_state.deallocate()
        constants.deallocate()
        state.deallocate()
        weights.deallocate()
