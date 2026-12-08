# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""dm2: the fused final mixer's switch and weight layout, no device. The bitwise proof against the chain is
``test_final_mixer_fused_device.py``."""

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.ttnn import final_mixer as FM
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE


@pytest.mark.parametrize(
    "value, on",
    [
        (None, True),
        ("", True),
        ("1", True),
        ("on", True),
        (" TRUE ", True),
        ("exact", True),
        ("0", False),
        ("off", False),
        ("no", False),
    ],
)
def test_switch_parses_strictly(monkeypatch, value, on) -> None:
    if value is None:
        monkeypatch.delenv(FM.FUSED_ENV, raising=False)
    else:
        monkeypatch.setenv(FM.FUSED_ENV, value)
    assert FM.fused_from_env() == (on and TP_SIZE in FM.FUSED_TP)


@pytest.mark.parametrize("value", ["2", "maybe", "of"])
def test_switch_rejects_other_values(monkeypatch, value) -> None:
    monkeypatch.setenv(FM.FUSED_ENV, value)
    with pytest.raises(ValueError):
        FM.fused_from_env()


def test_fused_layout_pads_with_zero_tiles() -> None:
    """The GR layout: gamma over the 32 tile rows, the down columns / up rows padded by whole zero tiles to the GR
    partial width, the real columns / rows untouched; on the host the padded chain gives the unpadded chain's result."""

    assert FM.FUSED_PARTIAL_WIDTH == FM.RESIDUAL_RANK + 64 and FM.FUSED_PARTIAL_WIDTH % 32 == 0
    gen = torch.Generator().manual_seed(5)
    width, rank = 4 * 96, FM.RESIDUAL_RANK
    prepared = {
        "norm_scale": torch.randn(1, 4, 1, 96, generator=gen),
        "down": torch.randn(1, 1, width, rank, generator=gen).to(torch.bfloat16),
        "up": torch.randn(1, 1, rank, width, generator=gen).to(torch.bfloat16),
    }
    fused = FM._prepare_fused(prepared)
    assert fused["norm_scale_rows"].shape == (1, 4, 32, 96)
    assert torch.equal(fused["norm_scale_rows"], prepared["norm_scale"].expand(1, 4, 32, 96))
    assert fused["gr_down"].shape == (1, 1, width, FM.FUSED_PARTIAL_WIDTH)
    assert fused["gr_up"].shape == (1, 1, FM.FUSED_PARTIAL_WIDTH, width)
    assert torch.equal(fused["gr_down"][..., :rank], prepared["down"])
    assert torch.equal(fused["gr_up"][..., :rank, :], prepared["up"])
    assert not fused["gr_down"][..., rank:].any() and not fused["gr_up"][..., rank:, :].any()
    x = torch.randn(3, width, generator=gen)
    low = torch.nn.functional.silu(x @ prepared["down"][0, 0].float())
    low_padded = torch.nn.functional.silu(x @ fused["gr_down"][0, 0].float())
    assert torch.equal(low_padded[:, rank:], torch.zeros(3, 64))
    # (host BLAS may block the longer K differently: close here; the device proof is bitwise)
    torch.testing.assert_close(low_padded @ fused["gr_up"][0, 0].float(), low @ prepared["up"][0, 0].float())


def test_builder_passes_the_shared_tt_ccl() -> None:
    import inspect

    from models.demos.blackhole.qwen38_flash_next.ttnn import builder

    source = inspect.getsource(builder.Qwen38TTNNBuilder._build_final_mixer)
    assert "tt_ccl=self.tt_ccl" in source
