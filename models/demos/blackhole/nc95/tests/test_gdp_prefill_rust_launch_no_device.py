# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95_vllm_serve.sh and the GDP of prompts in Rust: on by default; NC95_GDP_PREFILL_RUST=0, the C++ kernels, is the way back
and changes only its switch and the launch line; the toolchain is needed, and set, for it alone too.

    PYTHONPATH=$PWD python -m pytest models/demos/blackhole/nc95/tests/test_gdp_prefill_rust_launch_no_device.py
"""

from models.demos.blackhole.nc95.tests.test_gdp_rust_launch_no_device import _launch, toolchain  # noqa: F401

SWITCH = "NC95_GDP_PREFILL_RUST"
OTHERS_OFF = {"NC95_GDP_STEP_RUST": 0}  # _launch has the rest at 0


def test_on_by_default_and_0_changes_only_the_switch(toolchain):  # noqa: F811
    p, summary, env, serve = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain, **{SWITCH: ""})  # empty counts as not set
    assert p.returncode == 0, p.stderr[-2000:]
    rust, cpp = f"GDP of prompts in Rust (toolchain {toolchain})", f"GDP of prompts in C++ ({SWITCH}=0)"
    assert env[SWITCH] == "1" and rust in summary

    p, line, back, serve0 = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain, **{SWITCH: 0})
    assert p.returncode == 0, p.stderr[-2000:]
    assert back[SWITCH] == "0" and serve0 == serve and line == summary.replace(rust, cpp)
    assert {k: v for k, v in env.items() if k != SWITCH} == {k: v for k, v in back.items() if k != SWITCH}


def test_it_needs_the_toolchain_alone_too(toolchain):  # noqa: F811
    p, _, env, _ = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain, **OTHERS_OFF, **{SWITCH: 1})
    assert p.returncode == 0, p.stderr[-2000:]
    assert env["TT_METAL_RUST_TOOLCHAIN"] == str(toolchain) and env["PYTHONPATH"].split(":").count(f"{toolchain}/python") == 1
    p, *_ = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain / "none", **OTHERS_OFF, **{SWITCH: 1})
    assert p.returncode == 2 and "no Rust toolchain" in p.stderr and f"{SWITCH}=0" in p.stderr
    p, *_ = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain / "none", **OTHERS_OFF, **{SWITCH: 0})  # not looked at
    assert p.returncode == 0, p.stderr[-2000:]


def test_other_values_are_refused():
    p, *_ = _launch(**{SWITCH: 2})
    assert p.returncode == 2 and f"{SWITCH} must be 0 or 1" in p.stderr
