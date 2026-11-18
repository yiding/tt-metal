# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``fused/mtp_accept`` on the device versus its host mirror (``accept_reference``), bitwise, at every candidate-row
width: 128 lanes (TP4's four shards), 64 (TP2) and 32 (TP1). The program runs on one core and reads replicated rows, so
one chip (hardware or ``libttsim_bh.so``, ``QWEN38_TP=1``) checks every width; the mesh of the process's TP runs it too.

    QWEN38_FUSED_DEVICE_TEST=1 QWEN38_TP=1 TT_METAL_SIMULATOR=/data/config/libttsim_bh.so \\
        pytest models/demos/blackhole/qwen38_flash_next/tests/test_mtp_accept_device.py
"""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    assert_tensors_equal,
    download_replica,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import device_sampler as ds
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (
    MESH_SHAPE,
    Qwen38MeshContract,
    replicate_tensor_2d_mesh_mapper,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import mtp_accept as ma
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import sampler_tail as st

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh")

SENTINEL = -1.0
SHARD_VOCAB = 62080
POLICIES = (
    ds.Qwen38DeviceSamplerPolicy(temperature=0.7, top_k=20, top_p=0.95, min_p=0.0),
    ds.Qwen38DeviceSamplerPolicy(temperature=1.0, top_k=32, top_p=1.0, min_p=0.0),  # every lane kept: the guard fires
)


def upload(mesh, host: torch.Tensor, dtype, *, layout=ttnn.TILE_LAYOUT):
    """Replicated over the mesh with the chain's mapper (a 1x1 mesh too: the program's tensors share one topology)."""

    if dtype == ttnn.uint32:
        host = host.to(torch.int64)
    return ttnn.from_torch(
        host,
        dtype=dtype,
        layout=layout,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh),
    )


def _candidate_rows(rows: int, lanes: int, rng: torch.Generator) -> torch.Tensor:
    """Per row and shard 32 bf16-exact values then 32 distinct ids of the shard's slice ``[rows, 2 * lanes]``."""

    shards = lanes // ma.SHARD_LANES
    host = torch.empty(rows, 2 * lanes)
    for row in range(rows):
        values = (torch.randn(shards, ma.SHARD_LANES, generator=rng) * 2).to(torch.bfloat16).float()
        values[:, 1] = values.max()  # a tie at the maximum across the shards
        for shard in range(shards):
            ids = torch.randperm(SHARD_VOCAB, generator=rng)[: ma.SHARD_LANES] + shard * SHARD_VOCAB
            start = shard * 2 * ma.SHARD_LANES
            host[row, start : start + ma.SHARD_LANES] = values[shard]
            host[row, start + ma.SHARD_LANES : start + 2 * ma.SHARD_LANES] = ids.float()
    return host


def _drafts(rows_host: torch.Tensor, lanes: int, drafts: int, rng: torch.Generator) -> list[int]:
    """Draft j: row j's best candidate (likely accepted) or a random kept-or-not candidate of the row."""

    picked = []
    for j in range(drafts):
        packs = rows_host[j].reshape(lanes // ma.SHARD_LANES, 2, ma.SHARD_LANES)
        values, ids = packs[:, 0].reshape(-1), packs[:, 1].reshape(-1)
        best = torch.rand((), generator=rng) < 0.7
        lane = int(values.argmax()) if best else int(torch.randint(0, lanes, (), generator=rng))
        picked.append(int(ids[lane]))
    return picked


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("lanes", ma.ADMITTED_LANES)
@pytest.mark.parametrize("drafts", (3, 4))  # the device acceptance admits k <= 4 (sampler_tail rows)
def test_mtp_accept_is_its_host_mirror_at_every_lane_count(mesh_device, lanes: int, drafts: int) -> None:
    contract = Qwen38MeshContract(tuple(int(device_id) for device_id in mesh_device.get_device_ids()))
    rows = drafts + 1
    constants = st.Qwen38TTNNSamplerTailConstants.build(mesh_device, contract, rows=rows)
    outputs = []
    try:
        accept_tile = upload(mesh_device, torch.zeros(1, 1, 1, 1), ttnn.float32)
        accept_index = upload(
            mesh_device, torch.zeros(1, 1, 1, 1, dtype=torch.int32), ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
        )
        next_token = upload(mesh_device, torch.zeros(1, 1, 1, 1), ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)
        alignment = upload(mesh_device, torch.full((1, 1, 1, 32), SENTINEL), ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)
        statistics = ma.allocate_statistics(mesh_device)
        outputs += [accept_tile, accept_index, next_token, alignment, statistics]
        for trial in range(6):
            rng = torch.Generator().manual_seed(1000 * lanes + 10 * drafts + trial)
            policy = POLICIES[trial % len(POLICIES)]
            rows_host = _candidate_rows(rows, lanes, rng)
            draft_ids = _drafts(rows_host, lanes, drafts, rng)
            uniforms = [
                int(n) * 2.0**-ma.UNIFORM_BITS for n in torch.randint(0, 1 << ma.UNIFORM_BITS, (rows,), generator=rng)
            ]
            draft_host = torch.full((1, 1, 1, 32), SENTINEL)
            draft_host[0, 0, 0, :drafts] = torch.tensor(draft_ids, dtype=torch.float32)
            candidate_rows = upload(
                mesh_device, rows_host.reshape(1, 1, rows, 2 * lanes), ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT
            )
            draft_lanes = upload(mesh_device, draft_host, ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)
            constants.write_policy(policy)
            constants.write_uniforms(uniforms)
            ma.mtp_accept(
                candidate_rows,
                draft_lanes,
                constants,
                accept_tile=accept_tile,
                accept_index=accept_index,
                next_token=next_token,
                alignment_tokens=alignment,
                statistics=statistics,
            )
            reference = ma.accept_reference(rows_host, draft_ids, policy, uniforms, sentinel=int(SENTINEL))
            label = f"lanes={lanes} k={drafts} trial={trial}"
            stats = download_replica(statistics).reshape(-1).to(torch.float32)
            assert_tensors_equal(
                stats.view(torch.int32), reference.statistics_row().view(torch.int32), f"{label}: statistics"
            )
            assert int(download_replica(accept_index).reshape(-1)[0]) == reference.accepted, label
            assert float(download_replica(accept_tile).reshape(-1)[0]) == float(reference.accepted), label
            assert int(download_replica(next_token).reshape(-1)[0]) == reference.token, label
            assert download_replica(alignment).reshape(-1).to(torch.int64).tolist() == list(reference.alignment), label
            ttnn.deallocate(candidate_rows)
            ttnn.deallocate(draft_lanes)
    finally:
        for tensor in outputs:
            ttnn.deallocate(tensor)
        constants.release()
