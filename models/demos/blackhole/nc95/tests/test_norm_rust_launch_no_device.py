# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95_vllm_serve.sh and the norms in Rust: on by default (user 2026-12-27); 0, the C++ kernel, is the way back for each and
changes only its switch and the launch line; the toolchain is needed, and set, for each alone too; the residual program of a
step needs one with r.segments, which the launcher's own has.

    PYTHONPATH=$PWD python -m pytest models/demos/blackhole/nc95/tests/test_norm_rust_launch_no_device.py
"""

import pytest

from models.demos.blackhole.nc95.tests.test_gdp_rust_launch_no_device import _launch, toolchain  # noqa: F401

SWITCHES = {"NC95_LN_RUST": "LayerNorm", "NC95_RESID_RUST": "residual-step", "NC95_RESID_ROWS_RUST": "residual-prompt"}
DEFAULT = {s: "" for s in SWITCHES}  # empty counts as not set
OTHERS_OFF = {"NC95_GDP_STEP_RUST": 0}  # _launch has the rest at 0


@pytest.fixture
def with_segments(toolchain):  # noqa: F811
    library = toolchain / "rust" / "safe" / "data_movement.rs"
    library.parent.mkdir(parents=True, exist_ok=True)
    library.write_text("    pub fn segments<'a>() {}\n")
    return toolchain


@pytest.mark.parametrize("switch", SWITCHES)
def test_on_by_default_and_0_changes_only_the_switch(with_segments, switch):
    p, summary, env, serve = _launch(TT_METAL_RUST_TOOLCHAIN=with_segments, **DEFAULT)
    assert p.returncode == 0, p.stderr[-2000:]
    assert all(env[s] == "1" for s in SWITCHES) and "norms in C++" not in summary
    assert f"; norms in Rust: LayerNorm residual-step residual-prompt (toolchain {with_segments})" in summary

    p, line, back, serve0 = _launch(TT_METAL_RUST_TOOLCHAIN=with_segments, **DEFAULT | {switch: 0})
    assert p.returncode == 0, p.stderr[-2000:]
    name = SWITCHES[switch]
    assert back[switch] == "0" and serve0 == serve and line.replace(f"; norms in C++: {name} ({switch}=0)", "") == summary.replace(f" {name}", "")
    assert {k: v for k, v in env.items() if k != switch} == {k: v for k, v in back.items() if k != switch}


def test_the_launchers_own_toolchain_has_segments():
    p, summary, env, _ = _launch(**DEFAULT)
    assert p.returncode == 0, p.stderr[-2000:]
    assert all(env[s] == "1" for s in SWITCHES) and "norms in Rust: LayerNorm residual-step residual-prompt" in summary


@pytest.mark.parametrize("switch", SWITCHES)
def test_the_toolchain_is_for_each_alone_too(with_segments, switch):
    p, _, env, _ = _launch(TT_METAL_RUST_TOOLCHAIN=with_segments, **OTHERS_OFF, **{switch: 1})
    assert p.returncode == 0, p.stderr[-2000:]
    assert env["TT_METAL_RUST_TOOLCHAIN"] == str(with_segments)
    assert env["PYTHONPATH"].split(":").count(f"{with_segments}/python") == 1
    p, *_ = _launch(TT_METAL_RUST_TOOLCHAIN=with_segments / "none", **OTHERS_OFF, **{switch: 1})
    assert p.returncode == 2 and "no Rust toolchain" in p.stderr and switch in p.stderr
    p, *_ = _launch(TT_METAL_RUST_TOOLCHAIN=with_segments / "none", **OTHERS_OFF)  # not looked at
    assert p.returncode == 0, p.stderr[-2000:]


def test_a_step_needs_segments(toolchain):  # noqa: F811
    for switch, code in (("NC95_LN_RUST", 0), ("NC95_RESID_ROWS_RUST", 0), ("NC95_RESID_RUST", 2)):
        p, *_ = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain, **{switch: 1})
        assert p.returncode == code and ("r.segments" in p.stderr and "NC95_RESID_RUST=0" in p.stderr) == (code == 2), p.stderr[-2000:]


@pytest.mark.parametrize("switch", SWITCHES)
def test_other_values_are_refused(switch):
    p, *_ = _launch(**{switch: 2})
    assert p.returncode == 2 and f"{switch} must be 0 or 1" in p.stderr
