# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The torch fake's norm ops apply ``weight=`` as the device does (``helpers/torch_ttnn.py`` ``_gamma_row``).

``ttnn.rms_norm_post_all_gather`` and ``ttnn.rms_norm`` take a TILE gamma one tile row high and broadcast its row 0
over every input row (``ckl::BroadcastDim::Row``); a ROW_MAJOR gamma is the row as 32-wide sticks. The fake used to
apply a multi-row weight row by row, which hid the PLE's per-branch gamma bug (lab note ``q38fn numerics``; the PLE
chain is checked against the oracle in ``test_ple_norm_gamma_no_device.py``). The GR and the final mixer pass no
weight (their per-branch gamma is a flat multiply) and MTP passes one-row gammas; their oracle checks in
``test_tp_base_no_device.py`` and the MTP tests now run on these semantics, so a multi-row ``weight=`` there fails.
"""

from __future__ import annotations

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.tests.helpers.torch_ttnn import (
    FP32,
    ROW_MAJOR,
    TILE,
    TP,
    FakeChunk,
    FakeTensor,
    make_rows_ttnn,
    replicated,
    sharded,
)

WIDTH = 2560
EPS = 1e-6


@pytest.fixture
def fake():
    return make_rows_ttnn(FakeChunk())


def _inputs():
    torch.manual_seed(41)
    x = sharded(torch.randn(1, 1, 4, WIDTH).to(torch.bfloat16))
    gamma = 1.0 + 0.5 * torch.randn(1, 1, 4, WIDTH)
    return x, gamma


def _gathered(fake, x) -> FakeTensor:
    stats = fake.rms_norm_pre_all_gather(x, dtype=FP32)
    return FakeTensor([torch.cat(stats.torch_shards(), dim=3)] * TP, FP32, TILE)


def _post(fake, x, weight=None):
    return fake.rms_norm_post_all_gather(x, _gathered(fake, x), epsilon=EPS, weight=weight, dtype=FP32)


def test_post_all_gather_fake_broadcasts_tile_gamma_row_zero_no_device(fake):
    x, gamma = _inputs()
    unit = _post(fake, x).torch_shards()
    scaled = _post(fake, x, sharded(gamma, dtype=FP32)).torch_shards()
    for device, (u, s, g) in enumerate(zip(unit, scaled, torch.chunk(gamma, TP, dim=3))):
        assert torch.equal(s, u * g[..., :1, :]), f"device {device}: not branch 0's gamma on every branch"
        assert not torch.allclose(s, u * g, rtol=1e-2), f"device {device}: the per-row weight the device never applies"


def test_post_all_gather_fake_row_major_gamma_is_one_row_no_device(fake):
    x, gamma = _inputs()
    row = gamma[..., 0, :].reshape(1, 1, 1, WIDTH)
    # the device's [W/32, 32] sticks
    sticks = FakeTensor([g.reshape(-1, 32).clone() for g in torch.chunk(row, TP, dim=3)], FP32, ROW_MAJOR)
    expected = _post(fake, x, sharded(row, dtype=FP32)).torch_shards()
    for got, want in zip(_post(fake, x, sticks).torch_shards(), expected):
        assert torch.equal(got, want)


@pytest.mark.parametrize(
    "shape, layout",
    [
        ((1, 4, 1, WIDTH), TILE),  # four tile rows: the device reads the first only
        ((1, 1, 33, WIDTH), TILE),  # more than one tile row high
        ((1, 1, 4, WIDTH), ROW_MAJOR),  # four rows of sticks: not the input's width
    ],
)
def test_norm_fakes_refuse_gammas_the_device_reads_differently_no_device(fake, shape, layout):
    x, _ = _inputs()
    weight = FakeTensor([torch.ones(*shape[:-1], shape[-1] // TP) for _ in range(TP)], FP32, layout)
    with pytest.raises(ValueError, match="gamma"):
        _post(fake, x, weight)
    with pytest.raises(ValueError, match="gamma"):
        fake.rms_norm(replicated(torch.randn(1, 1, 4, WIDTH // TP), FP32), epsilon=EPS, weight=weight)


def test_rms_norm_fake_broadcasts_tile_gamma_row_zero_no_device(fake):
    torch.manual_seed(42)
    x = replicated(torch.randn(1, 1, 4, 128), FP32)
    gamma = 1.0 + 0.5 * torch.randn(1, 1, 4, 128)
    unit = fake.rms_norm(x, epsilon=EPS).torch_shards()
    scaled = fake.rms_norm(x, epsilon=EPS, weight=replicated(gamma, FP32)).torch_shards()
    for u, s in zip(unit, scaled):
        assert torch.equal(s, (u * gamma[..., :1, :]).to(s.dtype))
