# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""T9: the TP2 prefill QSA glue programs (``ttnn/fused/qsa_prefill``) against the op chains they replace, bitwise.

Run (hardware, under /data/tools/tt-hw):
    QWEN38_TP=2 QWEN38_FUSED_DEVICE_TEST=1 pytest models/demos/blackhole/qwen38_flash_next/tests/test_qsa_prefill_device.py
``QWEN38_QSA_PREFILL_TIMING=1`` adds wall timings (both forms, 5 reps after a warm-up).
"""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    assert_tensors_equal,
    download_shards,
    upload,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_prefill
from models.demos.blackhole.qwen38_flash_next.ttnn.fused.registry import tp_admitted

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh")

BF16, RM, TILE = ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
TIMING = os.environ.get("QWEN38_QSA_PREFILL_TIMING") == "1"


def _free(tensors):
    for tensor in tensors:
        if tensor is not None and tensor.is_allocated():
            ttnn.deallocate(tensor)


def _bits(tensor, rows=None):
    shards = [shard.view(torch.int16) for shard in download_shards(tensor)]
    if rows is not None:
        shards = [shard[..., rows[0] : rows[1], :] for shard in shards]
    return shards


def _assert_bits_equal(fused, composed, label, fused_rows=None):
    for device, (a, b) in enumerate(zip(_bits(fused, fused_rows), _bits(composed))):
        diff = (a != b).sum().item()
        logger.info(f"{label} device {device}: {diff} differing of {a.numel()}")
        assert_tensors_equal(a, b, f"{label} device {device}")


def _timed(mesh, run, reps=5):
    out = run()
    _free([out])
    ttnn.synchronize_device(mesh)
    started = time.perf_counter()
    for _ in range(reps):
        _free([run()])
    ttnn.synchronize_device(mesh)
    return (time.perf_counter() - started) / reps * 1e3


def _gate_inputs(mesh, generator, heads_padded, rows):
    heads = qsa.QUERY_HEADS_PER_DEVICE
    attention = torch.randn(1, heads_padded, rows, qsa.HEAD_DIM, generator=generator)
    attention[:, :, :7, :5] = 0.0  # signed zeros through the multiply
    attention[:, :, 7, :3] = -0.0
    qg = torch.randn(1, 1, rows, 2 * heads * qsa.HEAD_DIM, generator=generator) * 4.0
    qg[..., 3, :64] = torch.tensor([float("inf"), float("-inf"), 0.0, -0.0] * 16)
    return upload(mesh, attention, BF16, layout=RM), upload(mesh, qg, BF16)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("heads_padded, rows", [(16, 2048), (32, 2048), (16, 512)])
def test_gate_rows_bitwise(mesh_device, heads_padded, rows):
    if TP_SIZE not in tp_admitted(qsa_prefill.GATE_NAME):
        pytest.skip(f"{qsa_prefill.GATE_NAME} is not admitted at TP{TP_SIZE}")
    mesh = mesh_device
    generator = torch.Generator().manual_seed(9900 + heads_padded + rows)
    owned = []
    try:
        attention, qg = _gate_inputs(mesh, generator, heads_padded, rows)
        owned += [attention, qg]
        composed = qsa_prefill.gate_rows_composed(attention, qg)
        fused = qsa_prefill.gate_rows(attention, qg)
        owned += [composed, fused]
        _assert_bits_equal(fused, composed, f"gate_rows H {heads_padded} rows {rows}")
        if TIMING:
            t_c = _timed(mesh, lambda: qsa_prefill.gate_rows_composed(attention, qg))
            t_f = _timed(mesh, lambda: qsa_prefill.gate_rows(attention, qg))
            logger.info(f"gate_rows H {heads_padded} rows {rows}: chain {t_c:.3f} ms, fused {t_f:.3f} ms")
    finally:
        _free(owned)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_gate_rows_row_group(mesh_device):
    """Two 2048-row passes of a 4096-row group: each pass's attention and qg rows (a row group's qg at row 2048) into
    one [1, 1, 4096, heads 256] output, equal to each pass's chain."""

    if TP_SIZE not in tp_admitted(qsa_prefill.GATE_NAME):
        pytest.skip(f"{qsa_prefill.GATE_NAME} is not admitted at TP{TP_SIZE}")
    mesh = mesh_device
    generator = torch.Generator().manual_seed(9950)
    heads = qsa.QUERY_HEADS_PER_DEVICE
    rows, group = 2048, 4096
    owned = []
    try:
        attentions = []
        for _ in range(2):
            attention, _qg = _gate_inputs(mesh, generator, 16, rows)
            _free([_qg])
            attentions.append(attention)
        qg_host = torch.randn(1, 1, group, 2 * heads * qsa.HEAD_DIM, generator=generator)
        qg = upload(mesh, qg_host, BF16)
        owned += [*attentions, qg]
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, group, heads * qsa.HEAD_DIM]), BF16, TILE, mesh,
                                             ttnn.DRAM_MEMORY_CONFIG)
        owned.append(out)
        for p, attention in enumerate(attentions):
            qsa_prefill.gate_rows(attention, qg, out, rows=rows, qg_row=p * rows, out_row=p * rows)
        for p, attention in enumerate(attentions):
            qg_pass = ttnn.slice(qg, (0, 0, p * rows, 0), (1, 1, (p + 1) * rows, 2 * heads * qsa.HEAD_DIM))
            composed = qsa_prefill.gate_rows_composed(attention, qg_pass)
            owned += [qg_pass, composed]
            _assert_bits_equal(out, composed, f"row group pass {p}", fused_rows=(p * rows, (p + 1) * rows))
    finally:
        _free(owned)
