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


def _timed(mesh, run, reps=5, pair=False):
    out = run()
    _free(list(out) if pair else [out])
    ttnn.synchronize_device(mesh)
    started = time.perf_counter()
    for _ in range(reps):
        out = run()
        _free(list(out) if pair else [out])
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


def _qk_inputs(mesh, generator, rows):
    heads = qsa.QUERY_HEADS_PER_DEVICE
    qg = torch.randn(1, 1, rows, 2 * heads * qsa.HEAD_DIM, generator=generator) * 3.0
    qg[..., 5, :256] = 0.0  # an all-zero query row: rsqrt(eps)
    kv = torch.randn(1, 1, rows, 2 * qsa.HEAD_DIM, generator=generator) * 2.0
    kv[..., 9, 256:300] = -0.0
    gammas = [1.0 + 0.1 * torch.randn(1, 1, 1, qsa.HEAD_DIM, generator=generator) for _ in range(2)]
    angles = torch.rand(1, 1, rows, 32, generator=generator) * 100.0
    cos = torch.cat([angles.cos(), angles.cos()], dim=-1)
    sin = torch.cat([angles.sin(), angles.sin()], dim=-1)
    return [upload(mesh, t, BF16) for t in (qg, kv, *gammas, cos, sin)]


def _compute_config(mesh):
    return ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("sparse_heads, rows", [(16, 2048), (32, 2048), (16, 512)])
def test_qk_tail_bitwise(mesh_device, sparse_heads, rows):
    if TP_SIZE not in tp_admitted(qsa_prefill.QK_NAME):
        pytest.skip(f"{qsa_prefill.QK_NAME} is not admitted at TP{TP_SIZE}")
    mesh = mesh_device
    generator = torch.Generator().manual_seed(9800 + sparse_heads + rows)
    eps = 1e-6
    owned = []
    try:
        inputs = _qk_inputs(mesh, generator, rows)
        owned += inputs
        config = _compute_config(mesh)
        kw = dict(rows=rows, sparse_heads=sparse_heads, eps=eps)
        c_query, c_slab = qsa_prefill.qk_tail_rows_composed(*inputs, compute_config=config, **kw)
        f_query, f_slab = qsa_prefill.qk_tail_rows(*inputs, **kw)
        owned += [c_query, c_slab, f_query, f_slab]
        _assert_bits_equal(f_query, c_query, f"qk_tail query H {sparse_heads} rows {rows}")
        _assert_bits_equal(f_slab, c_slab, f"qk_tail slab rows {rows}")
        if TIMING:
            t_c = _timed(mesh, lambda: qsa_prefill.qk_tail_rows_composed(*inputs, compute_config=config, **kw), pair=True)
            t_f = _timed(mesh, lambda: qsa_prefill.qk_tail_rows(*inputs, **kw), pair=True)
            logger.info(f"qk_tail H {sparse_heads} rows {rows}: chain {t_c:.3f} ms, fused {t_f:.3f} ms")
    finally:
        _free(owned)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_qk_tail_row_group(mesh_device):
    """The second 2048-row pass of a 4096-row group: qg / kv / RoPE rows at 2048 and the slab rows at 2048 of a
    4096-row slab, equal to the chain on that pass's rows."""

    if TP_SIZE not in tp_admitted(qsa_prefill.QK_NAME):
        pytest.skip(f"{qsa_prefill.QK_NAME} is not admitted at TP{TP_SIZE}")
    mesh = mesh_device
    generator = torch.Generator().manual_seed(9850)
    rows, group = 2048, 4096
    owned = []
    try:
        inputs = _qk_inputs(mesh, generator, group)
        owned += inputs
        qg, kv, q_gamma, k_gamma, cos, sin = inputs
        slab = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, group, 512]), BF16, RM, mesh, ttnn.DRAM_MEMORY_CONFIG)
        owned.append(slab)
        f_query, _ = qsa_prefill.qk_tail_rows(
            *inputs, rows=rows, sparse_heads=16, eps=1e-6, slab=slab, qg_row=rows, kv_row=rows, rope_row=rows,
            slab_row=rows,
        )
        owned.append(f_query)
        passes = [ttnn.slice(t, (0, 0, rows, 0), (1, 1, group, int(t.shape[3]))) for t in (qg, kv, cos, sin)]
        owned += passes
        c_query, c_slab = qsa_prefill.qk_tail_rows_composed(
            passes[0], passes[1], q_gamma, k_gamma, passes[2], passes[3], rows=rows, sparse_heads=16, eps=1e-6,
            compute_config=_compute_config(mesh),
        )
        owned += [c_query, c_slab]
        _assert_bits_equal(f_query, c_query, "row group query")
        _assert_bits_equal(slab, c_slab, "row group slab", fused_rows=(rows, group))
    finally:
        _free(owned)
