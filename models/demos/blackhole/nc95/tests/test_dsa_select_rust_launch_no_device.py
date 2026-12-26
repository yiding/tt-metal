# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95_vllm_serve.sh and the DSA's selection in Rust: off by default (NC95_DSA_SELECT_RUST=0, the ops); 1 changes only
the switch; the toolchain is needed, and set, for it alone too; the launcher's own toolchain is one that has what the
selection's kernels use (library 87c4877 or later, 105f273 doesn't compile them).

    PYTHONPATH=$PWD python -m pytest models/demos/blackhole/nc95/tests/test_dsa_select_rust_launch_no_device.py
"""

from pathlib import Path

import pytest

from models.demos.blackhole.nc95.tests.test_gdp_rust_launch_no_device import _launch, toolchain  # noqa: F401

SWITCH = "NC95_DSA_SELECT_RUST"
OTHERS_OFF = {"NC95_GDP_STEP_RUST": 0, "NC95_ROUTE_RUST": 0}


def test_off_by_default_and_1_changes_only_the_switch(toolchain):  # noqa: F811
    p, summary, env, serve = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain, **{SWITCH: ""})  # empty counts as not set
    assert p.returncode == 0, p.stderr[-2000:]
    assert env[SWITCH] == "0" and "DSA selection by the ops" in summary

    p, summary, on, serve1 = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain, **{SWITCH: 1})
    assert p.returncode == 0, p.stderr[-2000:]
    assert on[SWITCH] == "1" and f"DSA selection in Rust (toolchain {toolchain})" in summary and serve1 == serve
    assert {k: v for k, v in env.items() if k != SWITCH} == {k: v for k, v in on.items() if k != SWITCH}


def test_the_toolchain_is_for_the_selection_alone_too(toolchain):  # noqa: F811
    p, _, env, _ = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain, **OTHERS_OFF, **{SWITCH: 1})
    assert p.returncode == 0, p.stderr[-2000:]
    assert env["TT_METAL_RUST_TOOLCHAIN"] == str(toolchain) and env["PYTHONPATH"].split(":").count(f"{toolchain}/python") == 1
    p, *_ = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain / "none", **OTHERS_OFF, **{SWITCH: 1})
    assert p.returncode == 2 and "no Rust toolchain" in p.stderr and f"{SWITCH}=0" in p.stderr
    p, *_ = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain / "none", **OTHERS_OFF, **{SWITCH: 0})  # not looked at
    assert p.returncode == 0, p.stderr[-2000:]


def test_the_launchers_own_toolchain():
    p, _, env, _ = _launch(**{SWITCH: 1})
    assert p.returncode == 0, p.stderr[-2000:]
    version = Path(env["TT_METAL_RUST_TOOLCHAIN"], "VERSION").read_text()
    assert "tensix-lang 87c4877," in version, version


def test_other_values_are_refused():
    p, *_ = _launch(**{SWITCH: 2})
    assert p.returncode == 2 and f"{SWITCH} must be 0 or 1" in p.stderr
