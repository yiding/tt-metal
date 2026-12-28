# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Window padding (2026-12-25): gdp_step writes the window's rows 3 to 31 as zeros; the check tool's planted patterns;
l1_fill stays out of serving code."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytest.importorskip("ttnn")

import torch  # noqa: E402

from models.demos.blackhole.nc95.tools import win_pad_check as WP  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import gdp_step as GS  # noqa: E402

NC95 = Path(GS.__file__).resolve().parents[3]


def test_the_steps_window_has_zeros_below_its_rows():
    """a tile of the window is three rows of the inputs and 29 of zeros that this core made; tools/win_pad_check.py sees them on a device"""
    src = (Path(GS.__file__).resolve().parent / "kernels" / "step.rs").read_text()
    assert "let zeros = zeros.fill(Element::new(0.0));" in src
    assert "(inputs.view(r, i - 1).rows::<ROWS, 3>(), zeros.rows::<0, 13>(), zeros.rows::<0, 16>())" in src
    assert not re.search(r"environ.*WIN_PAD", Path(GS.__file__).read_text())  # no switch


def test_plant_rows():
    x = torch.randn(1, 1, 3, 40).bfloat16()
    y = WP.plant_rows(x, 3)
    assert tuple(y.shape) == (1, 1, 32, 40) and torch.equal(y[..., :3, :].view(torch.int16), x.view(torch.int16))
    pad = y[..., 3:, :].contiguous().view(torch.int16).flatten().tolist()
    want = [p - 65536 if p >= 32768 else p for p in WP.PLANT]
    assert pad[: len(want)] == want and set(pad) == set(want)
    f = y[..., 3:, :].float()
    assert (~torch.isfinite(f)).any() and torch.isfinite(f).any()  # non-finite and the largest finite values


def test_l1_fill_stays_out_of_serving_code():
    hits = [str(p.relative_to(NC95)) for p in (NC95 / "tt").rglob("*.py")
            if "l1_fill" in p.read_text() and p.parent.name != "l1_fill"]
    assert hits == []
    assert re.search(r"assert bytes_ % 4096 == 0", (NC95 / "tt" / "fused" / "l1_fill" / "__init__.py").read_text())
