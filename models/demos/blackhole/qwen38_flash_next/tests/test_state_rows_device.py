# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The fixed-size state copies (ttnn/fused/state_rows, M4 W14b) against host references, on the 1 x QWEN38_TP mesh.

copy_pages: a generic state's batch-index runs into one lane of B-lane tensors (fp32 recurrent-like and bf16
staging-like tiles, several jobs per launch, the other lanes untouched); copy_rows: tile rows between TILE tensors
(the conv slots' one-row-per-lane layout: rows in both 16-row faces, fp32 and bf16, more jobs than one launch holds,
a narrow width); both run twice with other arguments (the program cache's hit must take the new runtime args).
Data movement only, so the file runs on the simulator (TT_METAL_SIMULATOR=libttsim_bh.so / _x2 at QWEN38_TP=1 / 2)."""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    assert_tensors_equal,
    download_replica,
    upload,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import state_rows as sr

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh")

MESH_PARAMS = (
    DEVICE_PARAMS
    if TP_SIZE > 1
    else {
        k: v for k, v in DEVICE_PARAMS.items() if k not in ("fabric_config", "reliability_mode", "fabric_tensix_config")
    }
)
BF16, FP32, TILE = ttnn.bfloat16, ttnn.float32, ttnn.TILE_LAYOUT


def _free(tensors):
    for tensor in tensors:
        if tensor is not None and tensor.is_allocated():
            ttnn.deallocate(tensor)


def _rand(shape, seed, dtype=torch.bfloat16):
    rng = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=rng).to(dtype)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [MESH_PARAMS], indirect=True)
def test_copy_pages_into_a_lane(mesh_device):
    lanes = 3
    owned = []
    try:
        rec_src_host = _rand((1, 2, 64, 64), 1, torch.float32)
        rec_dst_host = _rand((lanes, 2, 64, 64), 2, torch.float32)
        stg_src_host = _rand((1, 1, 32, 96), 3)
        stg_dst_host = _rand((1, lanes, 32, 96), 4)
        rec_src, rec_dst = upload(mesh_device, rec_src_host, FP32), upload(mesh_device, rec_dst_host, FP32)
        stg_src, stg_dst = upload(mesh_device, stg_src_host, BF16), upload(mesh_device, stg_dst_host, BF16)
        owned += [rec_src, rec_dst, stg_src, stg_dst]
        for lane in (1, 2):  # the second launch hits the program cache with other runtime args
            first, pages = sr.batch_pages(rec_dst, lane, dim=0)
            sr.copy_pages([sr.PageJob(rec_src, rec_dst, 0, first, pages)])
            jobs = []
            first, pages = sr.batch_pages(stg_dst, lane, dim=1)
            jobs.append(sr.PageJob(stg_src, stg_dst, 0, first, pages))
            sr.copy_pages(jobs)
            rec_dst_host[lane] = rec_src_host[0]
            stg_dst_host[0, lane] = stg_src_host[0, 0]
            assert_tensors_equal(download_replica(rec_dst), rec_dst_host, f"recurrent lanes after lane {lane}")
            assert_tensors_equal(download_replica(stg_dst), stg_dst_host, f"staging lanes after lane {lane}")
    finally:
        _free(owned)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [MESH_PARAMS], indirect=True)
@pytest.mark.parametrize("dtype,width", [(BF16, 256), (BF16, 96), (FP32, 64)])
def test_copy_rows(mesh_device, dtype, width):
    torch_dtype = torch.bfloat16 if dtype == BF16 else torch.float32
    owned = []
    try:
        # the conv-slot shape: a generic slot [1, 1, 1, W] (row 0 of a padded tile) into lane rows of [1, 1, 4, W]
        slots_host = [_rand((1, 1, 1, width), 10 + i, torch_dtype) for i in range(4)]
        lanes_host = [_rand((1, 1, 4, width), 20 + i, torch_dtype) for i in range(4)]
        slots = [upload(mesh_device, host, dtype) for host in slots_host]
        lane_slots = [upload(mesh_device, host, dtype) for host in lanes_host]
        # a two-tile-row source and destination: rows in both faces and both tile rows
        big_src_host = _rand((1, 2, 40, width), 30, torch_dtype)
        big_dst_host = _rand((1, 1, 64, width), 31, torch_dtype)
        big_src, big_dst = upload(mesh_device, big_src_host, dtype), upload(mesh_device, big_dst_host, dtype)
        owned += [*slots, *lane_slots, big_src, big_dst]
        for lane, rotate in ((2, 1), (0, 3)):  # the second run hits the program cache with other runtime args
            jobs = [sr.RowJob(slots[(rotate + k) % 4], lane_slots[k], 0, lane) for k in range(4)]
            sr.copy_rows(jobs)
            for k in range(4):
                lanes_host[k][0, 0, lane] = slots_host[(rotate + k) % 4][0, 0, 0]
            for k in range(4):
                assert_tensors_equal(download_replica(lane_slots[k]), lanes_host[k], f"lane slot {k} lane {lane}")
        # padded-grid rows: src [1, 2, 40, W] pads every index to 64 rows (row g = index g // 64, row g % 64)
        pairs = [(0, 63), (17, 2), (39, 16), (64, 31), (64 + 33, 40), (64 + 5, 5)]
        sr.copy_rows([sr.RowJob(big_src, big_dst, s, d) for s, d in pairs])
        for s, d in pairs:
            big_dst_host[0, 0, d] = big_src_host[0, s // 64, s % 64]
        assert_tensors_equal(download_replica(big_dst), big_dst_host, "padded-grid rows")
    finally:
        _free(owned)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [MESH_PARAMS], indirect=True)
def test_copy_rows_more_jobs_than_one_launch(mesh_device):
    jobs_count = sr.MAX_ROW_JOBS + 6
    owned = []
    try:
        src_host = _rand((1, 1, 128, 64), 40)
        dst_host = _rand((1, 1, 128, 64), 41)
        src, dst = upload(mesh_device, src_host, BF16), upload(mesh_device, dst_host, BF16)
        owned += [src, dst]
        order = torch.randperm(128, generator=torch.Generator().manual_seed(42))[:jobs_count]
        jobs = [sr.RowJob(src, dst, int(s), int(d)) for s, d in zip(range(jobs_count), order.tolist())]
        sr.copy_rows(jobs)
        for job in jobs:
            dst_host[0, 0, job.dst_row] = src_host[0, 0, job.src_row]
        assert_tensors_equal(download_replica(dst), dst_host, "70 row jobs")
    finally:
        _free(owned)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [MESH_PARAMS], indirect=True)
def test_copy_pages_keeps_every_tensors_topology(mesh_device):
    """A launch whose first source and last destination have different placements (the admission's staging and
    PLE jobs): generic_op would stamp the destination with the source's topology."""

    owned = []
    try:
        width = 64 * TP_SIZE
        # the staging family's placement (sharded on dim 1) first: generic_op stamps its output from a sharded input
        rep_src = upload(mesh_device, _rand((1, TP_SIZE, 32, 64), 50), BF16, shard_dim=1)
        rep_dst = upload(mesh_device, _rand((1, 2 * TP_SIZE, 32, 64), 51), BF16, shard_dim=1)
        shard_src = upload(mesh_device, _rand((1, 1, 32, width), 52), BF16, shard_dim=3)
        shard_dst = upload(mesh_device, _rand((1, 2, 32, width), 53), BF16, shard_dim=3)
        owned += [rep_src, rep_dst, shard_src, shard_dst]
        before = [repr(t.tensor_topology()) for t in owned]
        sr.copy_pages(
            [
                sr.PageJob(rep_src, rep_dst, 0, *sr.batch_pages(rep_dst, 1, dim=1)),
                sr.PageJob(shard_src, shard_dst, 0, *sr.batch_pages(shard_dst, 1, dim=1)),
            ]
        )
        assert [repr(t.tensor_topology()) for t in owned] == before
    finally:
        _free(owned)
