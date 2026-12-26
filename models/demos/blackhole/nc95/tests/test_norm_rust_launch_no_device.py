# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95_vllm_serve.sh and the norms in Rust: off by default, and then neither the launch line nor the command names them; each
switch changes only itself and the launch line; the toolchain is needed, and set, for each alone too, and the residual
program of a step needs one with r.segments.

    PYTHONPATH=$PWD python -m pytest models/demos/blackhole/nc95/tests/test_norm_rust_launch_no_device.py
"""

import pytest

from models.demos.blackhole.nc95.tests.test_gdp_rust_launch_no_device import _launch, toolchain  # noqa: F401

SWITCHES = {"NC95_LN_RUST": "LayerNorm", "NC95_RESID_RUST": "residual-step", "NC95_RESID_ROWS_RUST": "residual-prompt"}
OTHERS_OFF = {"NC95_GDP_STEP_RUST": 0, "NC95_ROUTE_RUST": 0, "NC95_DSA_SELECT_RUST": 0, "NC95_XIDX_RUST": 0}


@pytest.fixture
def with_segments(toolchain):  # noqa: F811
    library = toolchain / "rust" / "safe" / "data_movement.rs"
    library.parent.mkdir(parents=True, exist_ok=True)
    library.write_text("    pub fn segments<'a>() {}\n")
    return toolchain


@pytest.mark.parametrize("switch", SWITCHES)
def test_off_by_default_and_1_changes_only_the_switch(with_segments, switch):
    p, summary, env, serve = _launch(TT_METAL_RUST_TOOLCHAIN=with_segments, **{switch: ""})  # empty counts as not set
    assert p.returncode == 0, p.stderr[-2000:]
    assert all(env[s] == "0" for s in SWITCHES) and "norms in Rust" not in summary

    p, on, new, serve1 = _launch(TT_METAL_RUST_TOOLCHAIN=with_segments, **{switch: 1})
    assert p.returncode == 0, p.stderr[-2000:]
    note = f"; norms in Rust: {SWITCHES[switch]} (toolchain {with_segments})"
    assert new[switch] == "1" and note in on and on.replace(note, "") == summary and serve1 == serve
    assert {k: v for k, v in env.items() if k != switch} == {k: v for k, v in new.items() if k != switch}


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
        assert p.returncode == code and ("r.segments" in p.stderr) == (code == 2), p.stderr[-2000:]


@pytest.mark.parametrize("switch", SWITCHES)
def test_other_values_are_refused(switch):
    p, *_ = _launch(**{switch: 2})
    assert p.returncode == 2 and f"{switch} must be 0 or 1" in p.stderr
