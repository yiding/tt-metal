# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""BP1: the MTP batch pass's PLE injection of B lanes in one pass over their lane-major rows
(``Qwen38TTNNPLE.inject_rows_batch``) against each lane's own B=1 ``inject_rows`` on the same inputs and states
(each lane its own rows state, history and host rows): every lane's injected rows and its landed conv input rows
(``normalized``, what its commit reads), bit for bit, at 2, 3 and 4 lanes of R = 5 and 2 rows. The residual rows
and the histories carry -0 and bf16 denormals. Also: the batch layer's pad of the injected rows is a view of them (the
batch layer frees the owner, ``mtp_batch._ple_layer_shared``).

Run:  QWEN38_FUSED_DEVICE_TEST=1 QWEN38_TP=2 pytest models/demos/blackhole/qwen38_flash_next/tests/test_ple_batch_rows_device.py
"""

import os

import pytest
import torch

import ttnn
from models.common.utility_functions import run_for_blackhole
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    HIDDEN_SIZE,
    RESIDUAL_BRANCHES,
    assert_tensors_equal,
    download_shards,
    upload,
)
from models.demos.blackhole.qwen38_flash_next.tt.ple import Qwen38HostPLEEmbedding
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2
from models.demos.blackhole.qwen38_flash_next.ttnn import ple as ple_module
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.ple import Qwen38TTNNPLE, Qwen38TTNNPLEWeights

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh")

LANE_TOKENS = ((151644, 872, 198, 17, 2048), (785, 3974, 13876, 38835, 34208), (11, 13, 220, 9707, 1879), (1, 2, 3, 4, 5))


def _specials(seed: int, shape) -> torch.Tensor:
    """Random bf16 values with -0, +-denormals and exact zeros sprinkled in."""

    generator = torch.Generator().manual_seed(seed)
    values = torch.randn(shape, generator=generator).to(torch.bfloat16)
    bits = values.view(torch.int16)
    pick = torch.randint(0, 12, shape, generator=generator)
    bits[pick == 0] = 0x8000 - 0x10000  # -0
    bits[pick == 1] = 0x0001  # the smallest positive denormal
    bits[pick == 2] = 0x8040 - 0x10000  # a negative denormal
    bits[pick == 3] = 0
    return bits.view(torch.bfloat16)


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.contiguous().view(torch.int16)


def _arm(module, mesh, lanes, rows, residuals, histories):
    """Fresh rows states with the given histories and each lane's prepared rows (the same host rows in both arms)."""

    states, prepared = [], []
    for u in range(lanes):
        state = module.allocate_rows_state(rows)
        source = upload(mesh, histories[u], ttnn.bfloat16, shard_dim=3)
        ple_module._copy_inplace(source, state.history, label="test history")
        ttnn.deallocate(source)
        states.append(state)
        prepared.append(module.prepare_rows_input(LANE_TOKENS[u][:rows], state))
    return states, prepared


@run_for_blackhole()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("lanes", [2, 3, 4])
@pytest.mark.parametrize("rows", [5, 2])
def test_ple_batch_rows_is_each_lanes_inject_rows(tp_harness, rows, lanes):
    harness = tp_harness
    mesh = harness.mesh_device
    host = Qwen38HostPLEEmbedding(harness.checkpoint)
    weights = Qwen38TTNNPLEWeights.from_checkpoint(
        harness.checkpoint, mesh, harness.contract, harness.component_cache_root, tt_metal_sha=harness.tt_metal_sha
    )
    module = Qwen38TTNNPLE(mesh, harness.contract, host, weights, collective_topology=harness.topology)
    residuals = [_specials(8100 + 10 * u + rows, (1, RESIDUAL_BRANCHES, rows, HIDDEN_SIZE)) for u in range(lanes)]
    histories = [
        _specials(8200 + 10 * u + rows, (1, ple_module.CONV_STATE_LENGTH, RESIDUAL_BRANCHES, HIDDEN_SIZE)) * 0.5
        for u in range(lanes)
    ]
    owned = []
    try:
        # each lane's own B=1 rows pass
        states, prepared = _arm(module, mesh, lanes, rows, residuals, histories)
        owned += [*states, *prepared]
        want = []
        for u in range(lanes):
            residual = upload(mesh, residuals[u], ttnn.bfloat16, shard_dim=3)
            injected = module.inject_rows(residual, prepared[u], states[u])  # consumes the residual
            want.append((download_shards(injected), download_shards(states[u].normalized)))
            ttnn.deallocate(injected)
        # one batch pass over the lanes' lane-major rows
        states, prepared = _arm(module, mesh, lanes, rows, residuals, histories)
        owned += [*states, *prepared]
        assert module.inject_rows_batch_admits(prepared, states), "the batch rows pass does not serve the lanes"
        residual = upload(mesh, torch.cat(residuals, dim=2), ttnn.bfloat16, shard_dim=3)
        injected = module.inject_rows_batch(residual, prepared, states)
        padded = mtp_v2._pad_rows(injected, lanes * rows, label="test pad")
        assert padded.buffer_address() == injected.buffer_address(), "the pad of the injected rows is not a view"
        got_rows = download_shards(injected)
        for shard in download_shards(padded):
            assert torch.count_nonzero(shard[:, :, lanes * rows :]) == 0, "the pad rows are not zero"
        ttnn.deallocate(injected)
        for u in range(lanes):
            got_normalized = download_shards(states[u].normalized)
            for device, (g, w) in enumerate(zip(got_rows, want[u][0], strict=True)):
                assert_tensors_equal(
                    _bits(g[:, :, u * rows : (u + 1) * rows]), _bits(w), f"lane {u} injected rows, device {device}"
                )
            for device, (g, w) in enumerate(zip(got_normalized, want[u][1], strict=True)):
                assert_tensors_equal(_bits(g), _bits(w), f"lane {u} conv input rows, device {device}")
    finally:
        for item in owned:
            if isinstance(item, ple_module.Qwen38TTNNPLERowsPreparedInput):
                if item.active:
                    item.release()
            else:
                item.deallocate()
        weights.deallocate()
