# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D45: the fused MTP input mixer's programs (``ttnn/fused/mtp_mixer``) stage by stage against the chain's ops, bitwise
on every device, TP2 (simulator x2 or the p150s).  The whole mixer against the chain is in
``test_mtp_input_fast_device.py``.

    QWEN38_TP=2 QWEN38_FUSED_DEVICE_TEST=1 pytest tests/test_mtp_mixer_fused_device.py
"""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, assert_tensors_equal
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import mtp_mixer as MX

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1" or TP_SIZE != 2,
    reason="requires a held TP2 mesh (simulator x2 or the p150s)",
)

HIDDEN = MX.HIDDEN


def _up(mesh, host, dtype=ttnn.bfloat16):
    return ttnn.from_torch(
        host.to(torch.float32 if dtype == ttnn.float32 else torch.bfloat16),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH_SHAPE, dims=(None, 3)),
    )


def _bits16(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


def _tile_words(page_rows: torch.Tensor) -> torch.Tensor:
    """A bf16 ``[32, 32 * n]`` row block -> its n tiles' 1024 uint16 words each, in tile (face) order."""

    n = page_rows.shape[1] // 32
    tiles = page_rows.contiguous().view(torch.int16).reshape(32, n, 32).permute(1, 0, 2)
    faces = [tiles[:, :16, :16], tiles[:, :16, 16:], tiles[:, 16:, :16], tiles[:, 16:, 16:]]
    return torch.cat([f.reshape(n, 256) for f in faces], dim=1)


def _fp32_tile(words: torch.Tensor) -> torch.Tensor:
    """2048 uint16 words (two bf16 pages holding one fp32 tile's bytes) -> the fp32 tile ``[32, 32]``."""

    w = words.to(torch.int32) & 0xFFFF
    values = (w[0::2] | (w[1::2] << 16)).to(torch.int32).view(torch.float32)
    faces = values.reshape(4, 16, 16)
    top = torch.cat([faces[0], faces[1]], dim=1)
    bottom = torch.cat([faces[2], faces[3]], dim=1)
    return torch.cat([top, bottom], dim=0)


def _compute_config(mesh):
    return ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


def _reference_stats(mesh, emb, hid, rows):
    """The chain's three statistics tiles per device: embedding, hidden chunks 0 and 1 (mtp.py _normalize /
    _normalize_chunked)."""

    config = _compute_config(mesh)
    dram = ttnn.DRAM_MEMORY_CONFIG
    out = [ttnn.rms_norm_pre_all_gather(emb, dtype=ttnn.float32, memory_config=dram, compute_kernel_config=config)]
    tokens = ttnn.permute(hid, (0, 2, 1, 3), memory_config=dram) if rows > 1 else hid  # mtp.py rows(): token-major
    flat = ttnn.reshape(tokens, (1, 1, rows, 4 * MX.LOCAL_HIDDEN))
    for chunk in range(MX.CHUNKS):
        start, end = chunk * HIDDEN, (chunk + 1) * HIDDEN
        piece = ttnn.slice(flat, (0, 0, 0, start), (1, 1, rows, end), memory_config=dram)
        out.append(ttnn.rms_norm_pre_all_gather(piece, dtype=ttnn.float32, memory_config=dram, compute_kernel_config=config))
    return out


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("rows", [1, 32])
def test_mtp_mixer_p1(mesh_device, rows):
    """P1: the staging tensor's raw tiles are the inputs' and its statistics tiles the chain's pre-all-gather outputs."""

    mesh = mesh_device
    gen = torch.Generator().manual_seed(4501 + rows)
    emb_host = torch.randn(1, 1, rows, HIDDEN, generator=gen) * 0.05
    hid_host = torch.randn(1, 4, rows, HIDDEN, generator=gen) * 3.0
    emb, hid = _up(mesh, emb_host), _up(mesh, hid_host)
    staging = MX.p1(emb, hid)
    want = _reference_stats(mesh, emb, hid, rows)
    for d, stage in enumerate(ttnn.get_device_tensors(staging)):
        got = ttnn.to_torch(stage).reshape(32, MX.STAGE_TILES * 32)
        emb_local = ttnn.to_torch(ttnn.get_device_tensors(emb)[d]).reshape(rows, MX.LOCAL_HIDDEN)
        hid_local = ttnn.to_torch(ttnn.get_device_tensors(hid)[d]).reshape(4, rows, MX.LOCAL_HIDDEN)
        assert_tensors_equal(_bits16(got[:rows, : MX.LOCAL_HIDDEN]), _bits16(emb_local), f"embedding copy device {d}")
        for b in range(4):
            lo = (MX.RESIDUAL_STAGE + b * MX.LOCAL_TILES) * 32
            assert_tensors_equal(
                _bits16(got[:rows, lo : lo + MX.LOCAL_HIDDEN]), _bits16(hid_local[b]), f"branch {b} copy device {d}"
            )
        words = _tile_words(got)
        for s in range(MX.STATS_TILES):
            page = MX.STATS_STAGE + 2 * s
            tile = _fp32_tile(torch.cat([words[page], words[page + 1]]))
            ref = ttnn.to_torch(ttnn.get_device_tensors(want[s])[d]).reshape(rows, 32)
            assert_tensors_equal(
                tile[:rows, :1].contiguous().view(torch.int32),
                ref[:, :1].contiguous().view(torch.int32),
                f"stats {s} device {d}",
            )
