# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D45: the fused MTP input mixer's host-side plan (fused/mtp_mixer), no device: the staging layout, the norm cores'
tile cover and the registry admission / switch."""

import pytest

from models.demos.blackhole.qwen38_flash_next.ttnn import fused
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import mtp_mixer as MX
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import registry


def test_mtp_mixer_staging_layout_no_device():
    assert (MX.LOCAL_TILES, MX.CHUNK_TILES, MX.CHUNKS) == (40, 80, 2)
    assert (MX.EMBED_STAGE, MX.RESIDUAL_STAGE, MX.STATS_STAGE, MX.STAGE_TILES) == (0, 40, 200, 206)
    assert MX.E_STATS == (200, 406)
    assert MX.R_STATS == (202, 204, 408, 410)  # [dev0 c0, dev0 c1, dev1 c0, dev1 c1], the chain's gathered order
    assert (MX.E_REDUCE_FACTOR, MX.R_REDUCE_FACTOR) == (2560, 10240)


@pytest.mark.parametrize("norm_cores", [10, 20, 30, 40])
def test_mtp_mixer_norm_cover_no_device(norm_cores):
    """Every one of the 400 normalised tiles exactly once, each core inside one 40-tile block of consecutive staging
    pages, with its gamma page and its activation CB tile."""

    jobs = MX.norm_jobs(norm_cores)
    assert len(jobs) <= norm_cores
    seen = {"e": set(), "r": set()}
    for group, page, count, gamma, act in jobs:
        assert count > 0
        device, local = divmod(page, MX.STAGE_TILES)
        for t in range(count):
            if group == "e":
                k = act + t
                assert local + t == k % 40 and device == k // 40 and gamma + t == k
            else:
                b, k = divmod(act + t, MX.K_TILES)
                assert local + t == MX.RESIDUAL_STAGE + b * 40 + k % 40 and device == k // 40
                assert gamma + t == (1 + b) * MX.K_TILES + k
            seen[group].add(act + t)
    assert seen["e"] == set(range(MX.K_TILES))
    assert seen["r"] == set(range(MX.BRANCHES * MX.K_TILES))


def test_mtp_mixer_registry_no_device():
    assert registry.kernel("mtp_mixer").tolerance == registry.BITWISE
    assert registry.tp_admitted("mtp_mixer") == frozenset({2})
    for tp in (1, 4):
        assert "mtp_mixer" not in fused.enabled_names({"QWEN38_FUSED_OFF": ""}, tp=tp)
    assert "mtp_mixer" not in fused.enabled_names({"QWEN38_FUSED_OFF": "mtp_mixer"}, tp=2)
    assert "mtp_mixer" in fused.enabled_names({}, tp=2)  # default on at TP2 (bitwise)
    assert registry.kernel(MX.FAST_NAME).tolerance == registry.ULP
    assert MX.FAST_NAME not in fused.enabled_names({}, tp=2)  # the fast mode is opt-in
    assert MX.FAST_NAME in fused.enabled_names({"QWEN38_FUSED": MX.FAST_NAME}, tp=2)
