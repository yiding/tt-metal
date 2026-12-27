# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95_vllm_serve.sh and the DSA's selection in Rust: on by default (user 2026-12-26); NC95_DSA_SELECT_RUST=0, the ops,
is the way back and changes only the switch; the launch line says so if the ops run for want of the paged pool; the toolchain is needed, and set, for it alone too; the launcher's own toolchain is one that has what the
selection's kernels use (library 87c4877 or later, 105f273 doesn't compile them).

    PYTHONPATH=$PWD python -m pytest models/demos/blackhole/nc95/tests/test_dsa_select_rust_launch_no_device.py
"""

from pathlib import Path

import pytest

from models.demos.blackhole.nc95.tests.test_gdp_rust_launch_no_device import _launch, toolchain  # noqa: F401

SWITCH = "NC95_DSA_SELECT_RUST"
OTHERS_OFF = {"NC95_GDP_STEP_RUST": 0, "NC95_ROUTE_RUST": 0}


def test_on_by_default_and_0_changes_only_the_switch(toolchain):  # noqa: F811
    p, summary, env, serve = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain, **{SWITCH: ""})  # empty counts as not set
    assert p.returncode == 0, p.stderr[-2000:]
    assert env[SWITCH] == "1" and f"DSA selection in Rust (toolchain {toolchain})" in summary

    p, summary, back, serve0 = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain, **{SWITCH: 0})
    assert p.returncode == 0, p.stderr[-2000:]
    assert back[SWITCH] == "0" and "DSA selection by the ops (NC95_DSA_SELECT_RUST=0)" in summary and serve0 == serve
    assert {k: v for k, v in env.items() if k != SWITCH} == {k: v for k, v in back.items() if k != SWITCH}


def test_without_the_paged_pool_the_launch_line_says_the_ops(toolchain):  # noqa: F811
    p, summary, *_ = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain, NC95_KV_PAGED=0, **{SWITCH: ""})
    assert p.returncode == 0, p.stderr[-2000:]
    assert "DSA selection by the ops (NC95_KV_PAGED=0" in summary and "DSA selection in Rust" not in summary


def test_the_toolchain_is_for_the_selection_alone_too(toolchain):  # noqa: F811
    p, _, env, _ = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain, **OTHERS_OFF, **{SWITCH: 1})
    assert p.returncode == 0, p.stderr[-2000:]
    assert env["TT_METAL_RUST_TOOLCHAIN"] == str(toolchain) and env["PYTHONPATH"].split(":").count(f"{toolchain}/python") == 1
    p, *_ = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain / "none", **OTHERS_OFF, **{SWITCH: 1})
    assert p.returncode == 2 and "no Rust toolchain" in p.stderr and f"{SWITCH}=0" in p.stderr
    p, *_ = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain / "none", **OTHERS_OFF, **{SWITCH: 0})  # not looked at
    assert p.returncode == 0, p.stderr[-2000:]


def test_the_launchers_own_toolchain():
    p, _, env, _ = _launch(**{SWITCH: ""})
    assert p.returncode == 0, p.stderr[-2000:]
    version = Path(env["TT_METAL_RUST_TOOLCHAIN"], "VERSION").read_text()
    assert "tensix-lang 71648d8," in version, version


def test_other_values_are_refused():
    p, *_ = _launch(**{SWITCH: 2})
    assert p.returncode == 2 and f"{SWITCH} must be 0 or 1" in p.stderr
