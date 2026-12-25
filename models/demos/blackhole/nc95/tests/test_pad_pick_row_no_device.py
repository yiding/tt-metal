# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Padding audit (12-25): the drafter's accepted-row pick takes its product in bf16 (decode.pick_row).

An fp32 ttnn.multiply is the SFPU's IEEE product (0 * NaN = NaN, 0 * inf = NaN); summed over rows it carried a
non-finite value of any other row (another lane's, a rejected draft's) into every lane's pick. In bf16 the product is
the FPU's / the 16-bit-dest SFPU's, where 0 * x = 0. The simulator case is tools/pad_audit_xi.py --cases pick (with
--pick-old for the former form, which it catches)."""

import re
from pathlib import Path

import pytest

from models.demos.blackhole.nc95.tt import decode as DEC

TT = Path(__file__).resolve().parents[1] / "tt"


class _T:
    def __init__(self, name, dtype):
        self.name, self.dtype = name, dtype


@pytest.fixture
def rec(monkeypatch):
    log = []
    monkeypatch.setattr(DEC.ttnn, "typecast", lambda x, dt: log.append(("typecast", x.name, dt)) or _T(x.name + "'", dt))
    monkeypatch.setattr(DEC.ttnn, "multiply", lambda a, b: log.append(("multiply", a.dtype, b.dtype)) or _T("p", a.dtype))
    monkeypatch.setattr(DEC.ttnn, "sum", lambda x, dim, keepdim: log.append(("sum", x.dtype, dim, keepdim)) or _T("s", x.dtype))
    return log


@pytest.mark.parametrize("g_dt", ["bfloat16", "float32"])
def test_pick_row_multiplies_in_bf16(rec, g_dt):
    bf16 = DEC.ttnn.bfloat16
    out = DEC.pick_row(_T("g", getattr(DEC.ttnn, g_dt)), _T("oh", DEC.ttnn.float32))
    muls = [e for e in rec if e[0] == "multiply"]
    assert muls == [("multiply", bf16, bf16)]
    assert ("sum", bf16, 2, True) in rec
    assert out.dtype == bf16


def test_no_fp32_row_pick_left_in_the_decoders():
    for name in ("decode.py", "lanes.py"):
        src = (TT / name).read_text()
        assert not re.search(r"multiply\(\s*(g32|ttnn\.typecast\(g, ttnn\.float32\))", src), name
        assert "pick_row(g, " in src, name
