# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of N41 part A: the live-rows SFPU plumbing of tt/fused/resid and tt/fused/ln (kernels/live_rows.h;
imports ttnn; opens no device). The kernels themselves: tools/n41_live_rows_check.py on the simulator."""

import re
from pathlib import Path

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt import runtime as R  # noqa: E402

TT = Path(R.__file__).resolve().parent
FUSED = TT / "fused"


# ------------------------------------------------------------------------------------------- live-rows SFPU
def test_live_rows_default_on_and_defines():
    from models.demos.blackhole.nc95.tt.fused import ln, resid

    assert resid.LIVE_ROWS is True or __import__("os").environ.get("NC95_RESID_LIVE_ROWS") == "0"
    assert 'defs.append(("RESID_LIVE", "1"))' in Path(resid.__file__).read_text()
    assert '("LN_LIVE", "1")' in Path(ln.__file__).read_text() and "resid.LIVE_ROWS" in Path(ln.__file__).read_text()


@pytest.mark.parametrize("kernel", ["resid/kernels/compute.cpp", "ln/kernels/compute.cpp"])
def test_live_rows_cover_every_elementwise_tile_op(kernel):
    """Every whole-tile element-wise SFPU op of the per-tile loops goes through live_rows:: (the statistic's one tile
    keeps the whole-tile ops: mul_unary / add_unary / sub / mul on the column-0 statistic, rsqrt)."""
    src = (FUSED / kernel).read_text()
    code = "\n".join(line.split("//")[0] for line in src.splitlines())
    bare = re.findall(r"\b(add_binary_tile|sub_binary_tile|mul_binary_tile|mul_unary_tile|resid_rne_tile)\(([^)]*)\)", code)
    if kernel.startswith("resid"):
        assert bare == [("mul_unary_tile", "0, inv_d_bits(")], bare  # (the regex stops at the first ")")
    else:  # ln: the statistic block (E[x^2], mu, mu^2, var)
        assert bare == [("mul_unary_tile", "0, inv_d"), ("mul_unary_tile", "1, inv_d"), ("mul_binary_tile", "1, 1, 2"),
                        ("sub_binary_tile", "0, 2, 0")], bare
    assert "#include \"" in src and "live_rows.h" in src


def test_gdp_rows_iterations_rule():
    """gdp_rows.h: 2 * ceil(R / 4) iterations of faces 0-1 for R <= 16 (Blackhole: 4 tile rows x even / odd columns per
    SFPU iteration); live_rows.h / resid_rne_rows use the same rule."""
    h = (FUSED / "kernels" / "gdp_rows.h").read_text()
    assert "R <= 16 ? 2 * ((R + 3) / 4) : 8" in h and "calculate_binop_with_scalar" in h
    assert "(2 * ((R + 3) / 4))" in (FUSED / "resid" / "kernels" / "resid_sfpu.h").read_text()
