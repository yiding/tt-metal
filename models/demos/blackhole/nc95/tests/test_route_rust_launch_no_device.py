# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95_vllm_serve.sh and the router tail in Rust: on by default with the toolchain that the GDP step in Rust uses too;
NC95_ROUTE_RUST=0 is the launch without it; the toolchain is needed, and set, if either of the two is on.

    PYTHONPATH=$PWD python -m pytest models/demos/blackhole/nc95/tests/test_route_rust_launch_no_device.py
"""

import pytest

from models.demos.blackhole.nc95.tests.test_gdp_rust_launch_no_device import _launch, toolchain  # noqa: F401

SWITCHES = ("NC95_GDP_STEP_RUST", "NC95_ROUTE_RUST")


def test_default_and_way_back(toolchain):  # noqa: F811
    p, summary, env, serve = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain, NC95_ROUTE_RUST="")  # empty counts as not set
    assert p.returncode == 0, p.stderr[-2000:]
    assert [env[s] for s in SWITCHES] == ["1", "1"] and env["PYTHONPATH"].split(":")[-1] == f"{toolchain}/python"
    assert f"router tail in Rust (toolchain {toolchain})" in summary and f"GDP step in Rust (toolchain {toolchain})" in summary

    p, summary, back, serve0 = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain, NC95_ROUTE_RUST=0)
    assert p.returncode == 0, p.stderr[-2000:]
    assert "router tail in C++" in summary and "GDP step in Rust" in summary and serve0 == serve
    assert {k: v for k, v in env.items() if k != "NC95_ROUTE_RUST"} == {k: v for k, v in back.items() if k != "NC95_ROUTE_RUST"}
    assert back["NC95_ROUTE_RUST"] == "0"


@pytest.mark.parametrize("gdp", [0, 1])
@pytest.mark.parametrize("route", [0, 1])
def test_the_toolchain_is_for_either(toolchain, gdp, route):  # noqa: F811
    switches = dict(zip(SWITCHES, (gdp, route)))
    p, _, env, _ = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain, **switches)
    assert p.returncode == 0, p.stderr[-2000:]
    path = env["PYTHONPATH"].split(":")
    assert path.count(f"{toolchain}/python") == (1 if gdp or route else 0) and [env[s] for s in SWITCHES] == [str(gdp), str(route)]
    p, _, env, _ = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain / "none", **switches)
    if gdp or route:
        assert p.returncode == 2 and "no Rust toolchain" in p.stderr and all(f"{s}=0" in p.stderr for s in SWITCHES)
    else:
        assert p.returncode == 0, p.stderr[-2000:]


def test_other_values_are_refused():
    p, *_ = _launch(NC95_ROUTE_RUST=2)
    assert p.returncode == 2 and "NC95_ROUTE_RUST must be 0 or 1" in p.stderr
