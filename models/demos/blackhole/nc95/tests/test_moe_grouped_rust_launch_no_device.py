# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95_vllm_serve.sh and the MoE of prompts in Rust: dispatch, gemm and combine by default; NC95_MOE_GROUPED_RUST=0, the C++
kernels, and dispatch,combine, only the product in C++, are the ways back and change only the switch and the launch line; the
toolchain is needed, and set, for it alone too.

    PYTHONPATH=$PWD python -m pytest models/demos/blackhole/nc95/tests/test_moe_grouped_rust_launch_no_device.py
"""

import pytest

from models.demos.blackhole.nc95.tests.test_gdp_rust_launch_no_device import _launch, toolchain  # noqa: F401

SWITCH, DEFAULT = "NC95_MOE_GROUPED_RUST", "dispatch,gemm,combine"
OTHERS_OFF = {"NC95_GDP_STEP_RUST": 0}  # _launch has the rest at 0


def with_column(root):
    (root / "rust" / "safe").mkdir(parents=True)
    (root / "rust" / "safe" / "compute.rs").write_text("    pub fn matmul_column<A: Input>() {}\n")


@pytest.mark.parametrize("value,note", [("0", f"MoE of prompts in C++ ({SWITCH}=0)"), ("dispatch,combine", "MoE of prompts in Rust: dispatch,combine (toolchain {})")])
def test_on_by_default_and_the_ways_back_change_only_the_switch(toolchain, value, note):  # noqa: F811
    with_column(toolchain)
    p, summary, env, serve = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain, **{SWITCH: ""})  # empty counts as not set
    assert p.returncode == 0, p.stderr[-2000:]
    rust = f"MoE of prompts in Rust: {DEFAULT} (toolchain {toolchain})"
    assert env[SWITCH] == DEFAULT and rust in summary

    p, line, back, serve0 = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain, **{SWITCH: value})
    assert p.returncode == 0, p.stderr[-2000:]
    assert back[SWITCH] == value and serve0 == serve and line == summary.replace(rust, note.format(toolchain))
    assert {k: v for k, v in env.items() if k != SWITCH} == {k: v for k, v in back.items() if k != SWITCH}


def test_it_needs_the_toolchain_alone_too(toolchain):  # noqa: F811
    with_column(toolchain)
    p, _, env, _ = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain, **OTHERS_OFF, **{SWITCH: DEFAULT})
    assert p.returncode == 0, p.stderr[-2000:]
    assert env["TT_METAL_RUST_TOOLCHAIN"] == str(toolchain) and env["PYTHONPATH"].split(":").count(f"{toolchain}/python") == 1
    p, *_ = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain / "none", **OTHERS_OFF, **{SWITCH: DEFAULT})
    assert p.returncode == 2 and "no Rust toolchain" in p.stderr and f"{SWITCH}=0" in p.stderr
    p, *_ = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain / "none", **OTHERS_OFF, **{SWITCH: 0})  # not looked at
    assert p.returncode == 0, p.stderr[-2000:]


def test_the_product_needs_a_toolchain_that_has_its_operation(toolchain):  # noqa: F811
    for value in ("1", "gemm", "dispatch,gemm,combine"):
        p, *_ = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain, **{SWITCH: value})
        assert p.returncode == 2 and "matmul_column" in p.stderr, value
    with_column(toolchain)
    p, *_ = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain, **{SWITCH: "1"})
    assert p.returncode == 0, p.stderr[-2000:]


@pytest.mark.parametrize("value,ok", [("1", True), ("dispatch", True), ("combine", True), ("gemm", True), ("dispatch,gemm,combine", True), ("2", False), ("product", False), ("dispatch,", False)])
def test_the_launcher_and_the_code_take_the_same_values(toolchain, monkeypatch, value, ok):  # noqa: F811
    from models.demos.blackhole.nc95.tt.fused.moe_grouped import rust

    monkeypatch.setenv(SWITCH, DEFAULT)
    assert rust.wanted() == ("dispatch", "gemm", "combine")
    monkeypatch.setenv(SWITCH, value)
    with_column(toolchain)
    p, summary, env, _ = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain, **{SWITCH: value})
    if ok:
        assert rust.wanted() and p.returncode == 0 and env[SWITCH] == value and f"MoE of prompts in Rust: {value} " in summary, p.stderr[-2000:]
    else:
        with pytest.raises(ValueError, match=SWITCH):
            rust.wanted()
        assert p.returncode == 2 and f"{SWITCH} must be 0, 1" in p.stderr
