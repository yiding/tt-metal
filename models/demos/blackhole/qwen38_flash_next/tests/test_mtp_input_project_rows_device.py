# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""PR1: the MTP input mixer's rows-form projections (``Qwen38TTNNMTPInput._project_rows``, rows > 32) as one linear on
the ``[1,1,B*rows,2560]`` view are bitwise the former one-linear-per-32-row-tile form, at the 128-row chunk and a
multi-tile slab row count, with the production dense dtype of the fc weights; and the whole rows form equals the
32-row form tile by tile.

    QWEN38_FUSED_DEVICE_TEST=1 QWEN38_CHECKPOINT=... pytest tests/test_mtp_input_project_rows_device.py
"""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.checkpoint import Qwen38Checkpoint
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, assert_tensors_equal
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp as M
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, Qwen38MeshContract
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import default_dense_weight_plan

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1" or not os.environ.get("QWEN38_CHECKPOINT"),
    reason="requires a held mesh and QWEN38_CHECKPOINT",
)

ROWS = tuple(int(r) for r in os.environ.get("PR1_TEST_ROWS", "128,256").split(","))


def _mixer(mesh):
    ckpt = Qwen38Checkpoint(os.environ["QWEN38_CHECKPOINT"])
    prepared = M._prepare_host_weights({name: ckpt.tensor(name) for name in M.MTP_INPUT_TENSOR_SPECS})
    mapper = ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH_SHAPE, dims=(None, 3))
    dtype = default_dense_weight_plan().dtype("mtp")

    def up(value, dt):
        return ttnn.from_torch(value.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=mesh,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mapper)

    weights = M.Qwen38TTNNMTPInputWeights(
        embedding_norm_scale=up(prepared["embedding_norm_scale"], ttnn.float32),
        hidden_norm_scale=up(prepared["hidden_norm_scale"], ttnn.float32),
        fc_embedding=up(prepared["fc_embedding"], dtype),
        fc_hidden=up(prepared["fc_hidden"], dtype),
        epsilon=M.RMS_NORM_EPS,
        cache_directory=None,
        projection_dtype=dtype,
    )
    contract = Qwen38MeshContract(tuple(int(i) for i in mesh.get_device_ids()))
    return M.Qwen38TTNNMTPInput(mesh, contract, weights)


def _per_tile(mixer, gathered, weight):
    """The former ``_project_rows``: one ``ttnn.linear`` per 32-row tile, concatenated."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    shape = list(gathered.shape)
    parts = []
    for tile in range(shape[2] // ttnn.TILE_SIZE):
        piece = ttnn.slice(gathered, (0, 0, tile * ttnn.TILE_SIZE, 0),
                           (shape[0], shape[1], (tile + 1) * ttnn.TILE_SIZE, shape[3]), memory_config=dram)
        parts.append(ttnn.linear(piece, weight, memory_config=dram, dtype=ttnn.bfloat16,
                                 compute_kernel_config=mixer.projection_compute_config))
        ttnn.deallocate(piece)
    out = ttnn.concat(parts, dim=2, memory_config=dram)
    for part in parts:
        ttnn.deallocate(part)
    return out


def _host(tensor):
    return [ttnn.to_torch(d) for d in ttnn.get_device_tensors(tensor)]


def _replicated(mesh, host):
    return ttnn.from_torch(host.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))


def _sharded(mesh, host):
    return ttnn.from_torch(host.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG,
                           mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH_SHAPE, dims=(None, 3)))


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_mtp_input_project_rows_one_linear_is_the_per_tile_form(mesh_device):
    mesh = mesh_device
    mixer = _mixer(mesh)
    gen = torch.Generator().manual_seed(1512)
    H = M.HIDDEN_SIZE
    for rows in ROWS:
        for branches, weight, label in ((1, mixer.weights.fc_embedding, "embedding"),
                                        (M.RESIDUAL_BRANCHES, mixer.weights.fc_hidden, "hidden")):
            full = _replicated(mesh, torch.randn(1, branches, rows, H, generator=gen) * 2.0)
            got = mixer._project_rows(full, weight, rows=rows)
            want = _per_tile(mixer, full, weight)
            assert tuple(got.shape) == tuple(want.shape), (label, rows)
            for d, (g, w) in enumerate(zip(_host(got), _host(want))):
                assert_tensors_equal(g, w, f"{label} rows {rows} device {d}")
            for t in (full, got, want):
                ttnn.deallocate(t)
        # the rows form against the 32-row form tile by tile (the fused form at TP2, the chain elsewhere)
        emb_host = torch.randn(1, 1, rows, H, generator=gen) * 0.05
        hid_host = torch.randn(1, M.RESIDUAL_BRANCHES, rows, H, generator=gen) * 2.0
        whole = _host(mixer.rows(_sharded(mesh, emb_host), _sharded(mesh, hid_host)))
        for tile in range(rows // ttnn.TILE_SIZE):
            lo, hi = tile * ttnn.TILE_SIZE, (tile + 1) * ttnn.TILE_SIZE
            short = _host(mixer.rows(_sharded(mesh, emb_host[:, :, lo:hi]), _sharded(mesh, hid_host[:, :, lo:hi])))
            for d, (g, w) in enumerate(zip(whole, short)):
                assert_tensors_equal(g[:, :, lo:hi], w, f"rows {rows} tile {tile} device {d}")
