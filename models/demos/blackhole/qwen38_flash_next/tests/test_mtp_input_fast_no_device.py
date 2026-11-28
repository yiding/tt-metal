# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D19 ([[2026-11-28 - q38fn d19 mtp draft tt]]): the MTP input mixer's fast forms (``QWEN38_MTP_MIXER_FAST``) on the
torch fake: the 1-row form and the rows form equal the chain's, at every TP; the switch parses strictly; the fast
form's scale chunks are released with the mixer. The device bitwise proof is ``test_mtp_input_fast_device.py``."""

from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.ttnn import mtp as mtp_module
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE


def _mixer(fast: bool):
    from models.demos.blackhole.qwen38_flash_next.tests.helpers.torch_ttnn import FP32, FakeContract, bf16_randn, sharded

    mixer = object.__new__(mtp_module.Qwen38TTNNMTPInput)
    mixer.mesh_device, mixer.mesh_contract, mixer.collective_topology = "mesh", FakeContract(), "linear"
    mixer.compute_config = mixer.projection_compute_config = "compute_config"
    torch.manual_seed(19)
    scale_e, scale_h = 1.0 + 0.1 * torch.randn(1, 1, 1, 2560), 1.0 + 0.1 * torch.randn(1, 1, 4, 2560)
    fc_e, fc_h = bf16_randn(1, 1, 2560, 2560, scale=2560**-0.5), bf16_randn(1, 1, 2560, 2560, scale=2560**-0.5)
    mixer.weights = SimpleNamespace(
        released=False,
        epsilon=1e-6,
        embedding_norm_scale=sharded(scale_e, dtype=FP32),
        hidden_norm_scale=sharded(scale_h, dtype=FP32),
        fc_embedding=sharded(fc_e),
        fc_hidden=sharded(fc_h),
    )
    mixer.fast = fast
    mixer._hidden_scale_chunks = []
    if fast:
        mixer._precut_hidden_scale()
    return mixer


def test_the_fast_mixer_forms_equal_the_chain(verify_fake) -> None:
    from models.demos.blackhole.qwen38_flash_next.tests.helpers.torch_ttnn import bf16_randn, cat_shards, sharded

    chain, fast = _mixer(False), _mixer(True)
    # TP2 / TP1 cut the flattened hidden scale into 2 / 4 chunks; TP4's 2560-wide row is one chunk (the chain serves)
    assert len(fast._hidden_scale_chunks) == {1: 4, 2: 2, 4: 0}[TP_SIZE]
    embedding, residual = bf16_randn(1, 1, 1, 2560), bf16_randn(1, 4, 1, 2560) * 3
    residual[:, 0] *= 8
    want = cat_shards(chain(sharded(embedding), sharded(residual)), 3)
    got = cat_shards(fast(sharded(embedding), sharded(residual)), 3)
    assert got.shape == want.shape == (1, 4, 1, 2560) and torch.equal(got, want)
    embedding_rows, residual_rows = bf16_randn(1, 1, 32, 2560), bf16_randn(1, 4, 32, 2560) * 2
    want = cat_shards(chain.rows(sharded(embedding_rows), sharded(residual_rows)), 3)
    got = cat_shards(fast.rows(sharded(embedding_rows), sharded(residual_rows)), 3)
    assert torch.equal(got, want)


def test_the_fast_mixer_switch_parses_strictly_and_releases_its_chunks(verify_fake) -> None:
    assert mtp_module.mtp_mixer_fast({}) is True
    assert mtp_module.mtp_mixer_fast({mtp_module.MTP_MIXER_FAST_ENV: "0"}) is False
    with pytest.raises(ValueError, match="QWEN38_MTP_MIXER_FAST"):
        mtp_module.mtp_mixer_fast({mtp_module.MTP_MIXER_FAST_ENV: "yes"})
    fast = _mixer(True)
    released = []
    fast.weights.deallocate = lambda: released.append("weights")
    chunks = list(fast._hidden_scale_chunks)
    fast.deallocate()
    assert released == ["weights"] and fast._hidden_scale_chunks == []
    assert all(getattr(chunk, "deallocated", True) for chunk in chunks)
