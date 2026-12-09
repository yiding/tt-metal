# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""dg11: the batch's GDN commit of B lanes in one program (``Qwen38TTNNGDN.commit_rows_batch``:
``gdn_rows_scan.run_commit_lanes``, every lane's pick and FIR history select) against each lane's own ``commit_rows``
(``run_pick`` and the concat + exact 0/1 select matmul) on the same forward pass, with checkpoint layer 0: every lane's
committed recurrent state and whole history tile, bitwise. Cases: 2, 3 and 4 lanes at R = 5 and 2; the accept counts
of every lane in range, out of range (R, -1, 0.5: the pick clamps, the select picks nothing) and q|k|v / history rows
holding -0 and bf16 denormals (the matmul's x * 1.0 + 0 writes +0 for both).

Run:  QWEN38_FUSED_DEVICE_TEST=1 QWEN38_TP=2 pytest models/demos/blackhole/qwen38_flash_next/tests/test_gdn_commit_lanes_device.py
"""

import os

import pytest
import torch

import ttnn
from models.common.utility_functions import run_for_blackhole
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    assert_tensors_equal,
    download_shards,
    upload,
)
from models.demos.blackhole.qwen38_flash_next.tests.test_gdn_rows_shared_device import _inputs, _Layer
from models.demos.blackhole.qwen38_flash_next.ttnn import gdn as gdn_module
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh")


def _accepts(case: str, rows: int, lanes: int) -> list[float]:
    if case == "in-range":
        return [float((3 * u + 1) % rows) for u in range(lanes)]
    if case == "edges":
        return [0.0, float(rows - 1), float(rows), -1.0, 0.5][:lanes] if lanes < 4 else [float(rows - 1), float(rows), -1.0, 0.5]
    raise ValueError(case)


def _specials(seed: int, shape) -> torch.Tensor:
    """Random bf16 values with -0, +-denormals and exact zeros sprinkled in."""

    generator = torch.Generator().manual_seed(seed)
    values = torch.randn(shape, generator=generator).to(torch.bfloat16)
    bits = values.view(torch.int16)
    pick = torch.randint(0, 6, shape, generator=generator)
    bits[pick == 0] = 0x8000 - 0x10000  # -0
    bits[pick == 1] = 0x0001  # the smallest positive denormal
    bits[pick == 2] = 0x8040 - 0x10000  # a negative denormal
    return bits.view(torch.bfloat16)


def _overwrite(layer: _Layer, seed: int) -> None:
    """Every lane's landed q|k|v rows and history rows 0..2 with special values (both arms see the same)."""

    width = gdn_module.QKV_WIDTH
    for u, (_, rows_state) in enumerate(layer.lanes):
        for tensor, real, salt in ((rows_state.qkv, layer.rows, 0), (rows_state.history, gdn_module.CONV_HISTORY_ROWS, 1)):
            host = torch.zeros(1, 1, 32, width, dtype=torch.bfloat16)
            host[:, :, :real] = _specials(seed + 10 * u + salt, (1, 1, real, width))
            source = upload(layer.mesh, host, ttnn.bfloat16, shard_dim=3)
            gdn_module._copy_inplace(source, tensor, label="test specials")
            ttnn.deallocate(source)


def _forward(layer: _Layer, hidden, recurrent, history, specials: bool) -> None:
    layer.load(recurrent, history)
    for u, (state, rows_state) in enumerate(layer.lanes):
        own = torch.zeros_like(hidden)
        own[:, :, : layer.rows] = hidden[:, :, u * layer.rows : (u + 1) * layer.rows]
        tile = layer.harness.upload_sharded(own)
        result = layer.module.forward_rows(tile, state, rows_state, full_tile=True)
        ttnn.deallocate(tile)
        ttnn.deallocate(result.hidden_rows)
    if specials:
        _overwrite(layer, 7100 + layer.rows)


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    """The tensor's bit patterns (torch.equal treats -0 and +0 as equal)."""

    tensor = tensor.contiguous()
    return tensor.view(torch.int16) if tensor.dtype == torch.bfloat16 else tensor.view(torch.int32)


def _committed(layer: _Layer):
    return [(download_shards(state.recurrent), download_shards(rows_state.history)) for state, rows_state in layer.lanes]


@run_for_blackhole()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("values", ["plain", "specials"])
@pytest.mark.parametrize("case", ["in-range", "edges"])
@pytest.mark.parametrize("lanes", [2, 3, 4])
@pytest.mark.parametrize("rows", [5, 2])
def test_gdn_commit_lanes_is_each_lanes_commit(tp_harness, rows, lanes, case, values):
    if TP_SIZE != 2:
        pytest.skip("the verify-rows fold's batch commit is checked at TP2")
    layer = _Layer(tp_harness, rows, lanes)
    hidden, recurrent, history = _inputs(rows, 6100 + rows + 100 * lanes, lanes)
    accepts = _accepts(case, rows, lanes)
    accepted = [upload(layer.mesh, torch.full((1, 1, 1, 1), a), ttnn.float32) for a in accepts]

    # each lane's own commit (B=1)
    _forward(layer, hidden, recurrent, history, values == "specials")
    for u, (state, rows_state) in enumerate(layer.lanes):
        selectors = gdn_module.build_rows_selectors(accepted[u], layer.constants)
        layer.module.commit_rows(state, rows_state, selectors)
        selectors.deallocate()
    want = _committed(layer)

    # the batched commit on the same forward pass
    _forward(layer, hidden, recurrent, history, values == "specials")
    entries = [(state, rows_state, accepted[u], False) for u, (state, rows_state) in enumerate(layer.lanes)]
    assert layer.module.commit_rows_batch(entries), "the batched commit does not serve the lanes"
    got = _committed(layer)

    for u in range(lanes):
        for device, (g, w) in enumerate(zip(got[u][0], want[u][0], strict=True)):
            assert_tensors_equal(_bits(g), _bits(w), f"lane {u} (accept {accepts[u]}): committed state, device {device}")
        for device, (g, w) in enumerate(zip(got[u][1], want[u][1], strict=True)):
            assert_tensors_equal(_bits(g), _bits(w), f"lane {u} (accept {accepts[u]}): committed history, device {device}")
    for tensor in accepted:
        ttnn.deallocate(tensor)
