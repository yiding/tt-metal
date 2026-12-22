# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of the N47 probe switches (NC95_GDP_QKW, NC95_GDP_F10; timing what-ifs, default off). The kernels
themselves: tools/n47_qk_check.py on the simulator (off bitwise the int kernels; xfer and f10 bitwise the default;
none finite and different)."""

from pathlib import Path

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt import runtime as R  # noqa: E402

FUSED = Path(R.__file__).resolve().parent / "fused"
HEADER = "gdp_qk_once.h"


def _gdp_step():
    from models.demos.blackhole.nc95.tt.fused import gdp_step

    return gdp_step


@pytest.mark.parametrize("v,mode", [("", 0), ("0", 0), ("off", 0), ("none", 1), ("xfer", 2)])
def test_qkw_switch(monkeypatch, v, mode):
    monkeypatch.setenv("NC95_GDP_QKW", v)
    assert _gdp_step().qkw_mode() == mode


def test_qkw_default_off_and_rejects(monkeypatch):
    g = _gdp_step()
    monkeypatch.delenv("NC95_GDP_QKW", raising=False)
    monkeypatch.delenv("NC95_GDP_F10", raising=False)
    assert g.qkw_mode() == 0 and not g.f10_on()
    monkeypatch.setenv("NC95_GDP_QKW", "1")
    with pytest.raises(ValueError):
        g.qkw_mode()
    monkeypatch.setenv("NC95_GDP_F10", "yes")
    with pytest.raises(ValueError):
        g.f10_on()


def test_probe_header_only_in_gdp_step():
    """gdp_qk_once.h is included by gdp_step's kernels only (a shared-header change rebuilds every kernel)."""
    users = sorted(p.relative_to(FUSED).as_posix() for p in FUSED.rglob("*") if p.suffix in (".cpp", ".h", ".inc")
                   and HEADER in p.read_text() and p.name != HEADER)
    assert users == ["gdp_step/kernels/compute.cpp", "gdp_step/kernels/reader.cpp", "gdp_step/kernels/writer.cpp"]


def test_shares_cover_each_qk_norm_once():
    """Mirror of gdp_qk::owns_norm: half 0 q + k_0, half 1 k_1 + k_2; every norm on exactly one half."""
    owns = lambda n, d: (n >> 1) == d  # noqa: E731
    assert [sum(owns(n, d) for d in (0, 1)) for n in range(4)] == [1, 1, 1, 1]
    text = (FUSED / "kernels" / HEADER).read_text()
    assert "return (n >> 1) == d;" in text
