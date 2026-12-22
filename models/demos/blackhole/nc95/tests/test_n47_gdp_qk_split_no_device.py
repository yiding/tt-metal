# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of N47 (gdp_step's q / k prologue once per dv pair; NC95_GDP_QKW=xfer default, none = the
duplicated N19 form). The kernels themselves: tools/n47_qk_check.py on the simulator (default bitwise the none form
and the int kernels)."""

from pathlib import Path

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt import runtime as R  # noqa: E402

FUSED = Path(R.__file__).resolve().parent / "fused"
HEADER = "gdp_qk_once.h"


def _gdp_step():
    from models.demos.blackhole.nc95.tt.fused import gdp_step

    return gdp_step


@pytest.mark.parametrize("v,on", [("xfer", True), ("none", False)])
def test_qkw_switch(monkeypatch, v, on):
    monkeypatch.setenv("NC95_GDP_QKW", v)
    assert _gdp_step().qk_split() is on


def test_qkw_default_on_and_rejects(monkeypatch):
    g = _gdp_step()
    monkeypatch.delenv("NC95_GDP_QKW", raising=False)
    assert g.qk_split()
    for bad in ("", "0", "off", "1"):
        monkeypatch.setenv("NC95_GDP_QKW", bad)
        with pytest.raises(ValueError):
            g.qk_split()


def test_no_probe_paths_left():
    """The timing-only probe paths (ceiling mapping, F10 reads) are gone from gdp_step."""
    srcs = [p for p in (FUSED / "gdp_step").rglob("*") if p.suffix in (".py", ".cpp", ".h")]
    for p in [FUSED / "kernels" / HEADER, *srcs]:
        t = p.read_text()
        assert "GDP_F10" not in t and "kmap" not in t and "q_from_k" not in t and "#ifdef GDP_QKW" not in t, p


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
