# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The MTP input mixer (``ttnn/mtp.py`` ``Qwen38TTNNMTPInput``) on the ``1 x QWEN38_TP`` mesh against the CPU contract
``reference.mtp_input_fusion`` on the real checkpoint: the 1-row ``__call__`` and the 32-row rows form, in the form the
process serves (the fused programs where admitted, else the chain) and in the chain (``QWEN38_MTP_MIXER_FAST=0``).
At any model dims (the widths come from ``config.DIMS``).

    QWEN38_FUSED_DEVICE_TEST=1 QWEN38_CHECKPOINT=... pytest tests/test_mtp_input_tp_device.py
"""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.checkpoint import Qwen38Checkpoint
from models.demos.blackhole.qwen38_flash_next.config import DIMS
from models.demos.blackhole.qwen38_flash_next.reference import mtp_input_fusion
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, pcc
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp as M
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, Qwen38MeshContract
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import default_dense_weight_plan

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1" or not os.environ.get("QWEN38_CHECKPOINT"),
    reason="requires a held mesh and QWEN38_CHECKPOINT",
)

HIDDEN, BRANCHES = DIMS.hidden_size, DIMS.residual_branches
MTP_INPUT_PCC = 0.999


def _mixer(mesh, monkeypatch, checkpoint, *, chain: bool):
    contract = Qwen38MeshContract(tuple(int(i) for i in mesh.get_device_ids()))
    dtype = default_dense_weight_plan().dtype("mtp")
    prepared = M._prepare_host_weights({name: checkpoint.tensor(name) for name in M.MTP_INPUT_TENSOR_SPECS})
    mapper = ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH_SHAPE, dims=(None, 3))

    def up(value, value_dtype):
        return ttnn.from_torch(
            value.contiguous(),
            dtype=value_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=mapper,
        )

    weights = M.Qwen38TTNNMTPInputWeights(
        embedding_norm_scale=up(prepared["embedding_norm_scale"], ttnn.float32),
        hidden_norm_scale=up(prepared["hidden_norm_scale"], ttnn.float32),
        fc_embedding=up(prepared["fc_embedding"], dtype),
        fc_hidden=up(prepared["fc_hidden"], dtype),
        epsilon=M.RMS_NORM_EPS,
        cache_directory=None,
        projection_dtype=dtype,
    )
    monkeypatch.setenv(M.MTP_MIXER_FAST_ENV, "0" if chain else "1")
    return M.Qwen38TTNNMTPInput(mesh, contract, weights)


def _up(mesh, host):
    return ttnn.from_torch(
        host.to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH_SHAPE, dims=(None, 3)),
    )


def _down(tensor) -> torch.Tensor:
    return torch.cat([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(tensor)], dim=3)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("form", ["served", "chain"])
@pytest.mark.parametrize("rows", [1, 32])
def test_mtp_input_against_reference(mesh_device, monkeypatch, form, rows):
    mesh = mesh_device
    checkpoint = Qwen38Checkpoint(os.environ["QWEN38_CHECKPOINT"])
    mixer = _mixer(mesh, monkeypatch, checkpoint, chain=form == "chain")
    tensors = {name: checkpoint.tensor(name) for name in M.MTP_INPUT_TENSOR_SPECS}
    generator = torch.Generator().manual_seed(5100 + rows)
    embedding = torch.randn((1, 1, rows, HIDDEN), generator=generator).to(torch.bfloat16)
    residual = (torch.randn((1, BRANCHES, rows, HIDDEN), generator=generator) * 0.5).to(torch.bfloat16)
    tt_embedding, tt_residual = _up(mesh, embedding), _up(mesh, residual)
    if rows == 1:
        out = mixer(tt_embedding, tt_residual)
    else:
        out = mixer.rows(tt_embedding, tt_residual)
    got = _down(out).reshape(1, BRANCHES, rows, HIDDEN)
    for t in (out, tt_embedding, tt_residual):
        ttnn.deallocate(t)
    expected = mtp_input_fusion(
        embedding[0, 0],
        residual[0].permute(1, 0, 2).reshape(rows, BRANCHES * HIDDEN),
        tensors["mtp.pre_fc_norm_embedding.weight"],
        tensors["mtp.pre_fc_norm_hidden.weight"],
        tensors["mtp.fc_embedding.weight"],
        tensors["mtp.fc_hidden.weight"],
        BRANCHES,
        HIDDEN,
        M.RMS_NORM_EPS,
    )
    expected = expected.reshape(rows, BRANCHES, HIDDEN).permute(1, 0, 2).unsqueeze(0)
    score = pcc(got, expected)
    logger.info(
        f"{DIMS.manifest.key} MTP input {form} rows {rows}: PCC {score:.6f} (fused P2: {mixer._fused_gamma is not None})"
    )
    assert score >= MTP_INPUT_PCC, f"MTP input {form} rows {rows}: PCC {score:.6f}"
