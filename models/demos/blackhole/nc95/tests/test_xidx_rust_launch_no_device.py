# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95_vllm_serve.sh and the experts' kernels in Rust: on by default (user 2026-12-26); NC95_XIDX_RUST=0, the C++ kernels,
is the way back and changes only the switch; the launch line says which kernels run; the toolchain is needed, and set,
for it alone too. The kernel needs one with the look at a link, which the launcher's own has.

    PYTHONPATH=$PWD python -m pytest models/demos/blackhole/nc95/tests/test_xidx_rust_launch_no_device.py
"""

import pytest

from models.demos.blackhole.nc95.tests.test_gdp_rust_launch_no_device import _launch, toolchain  # noqa: F401

SWITCH, ORDER = "NC95_XIDX_RUST", "NC95_XIDX_RUST_ORDER"
OTHERS_OFF = {"NC95_GDP_STEP_RUST": 0, "NC95_ROUTE_RUST": 0, "NC95_DSA_SELECT_RUST": 0}


@pytest.fixture
def with_link(toolchain):  # noqa: F811
    (toolchain / "rust" / "safe").mkdir(parents=True)
    (toolchain / "rust" / "safe" / "links.rs").write_text("    pub fn announced(&self) -> Announced<L> { Announced(PhantomData) }\n")
    return toolchain


def test_on_by_default_and_0_changes_only_the_switch(with_link):
    p, summary, env, serve = _launch(TT_METAL_RUST_TOOLCHAIN=with_link, **{SWITCH: ""})  # empty counts as not set
    assert p.returncode == 0, p.stderr[-2000:]
    assert env[SWITCH] == "1" and f"experts in Rust (toolchain {with_link})" in summary

    p, summary, back, serve0 = _launch(TT_METAL_RUST_TOOLCHAIN=with_link, **{SWITCH: 0})
    assert p.returncode == 0, p.stderr[-2000:]
    assert back[SWITCH] == "0" and "experts in C++ (NC95_XIDX_RUST=0)" in summary and serve0 == serve
    assert {k: v for k, v in env.items() if k != SWITCH} == {k: v for k, v in back.items() if k != SWITCH}


def test_the_toolchain_is_for_the_experts_alone_too(with_link):
    p, _, env, _ = _launch(TT_METAL_RUST_TOOLCHAIN=with_link, **OTHERS_OFF, **{SWITCH: 1})
    assert p.returncode == 0, p.stderr[-2000:]
    assert env["TT_METAL_RUST_TOOLCHAIN"] == str(with_link) and env["PYTHONPATH"].split(":").count(f"{with_link}/python") == 1
    p, *_ = _launch(TT_METAL_RUST_TOOLCHAIN=with_link / "none", **OTHERS_OFF, **{SWITCH: 1})
    assert p.returncode == 2 and "no Rust toolchain" in p.stderr and f"{SWITCH}=0" in p.stderr
    p, *_ = _launch(TT_METAL_RUST_TOOLCHAIN=with_link / "none", **OTHERS_OFF, **{SWITCH: 0})  # not looked at
    assert p.returncode == 0, p.stderr[-2000:]


def test_a_toolchain_without_the_look_at_a_link_is_refused(toolchain):  # noqa: F811
    p, *_ = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain, **{SWITCH: 1})
    assert p.returncode == 2 and "announced" in p.stderr and f"{SWITCH}=0" in p.stderr, p.stderr[-2000:]


def test_the_launchers_own_toolchain_has_it():
    p, summary, env, _ = _launch(**{SWITCH: ""})
    assert p.returncode == 0, p.stderr[-2000:]
    assert env[SWITCH] == "1" and "experts in Rust (toolchain /data/tools/" in summary


def test_other_values_are_refused():
    p, *_ = _launch(**{SWITCH: 2})
    assert p.returncode == 2 and f"{SWITCH} must be 0 or 1" in p.stderr


def test_the_core_order_is_on_by_default_and_0_changes_only_its_switch(with_link, monkeypatch):
    monkeypatch.delenv(ORDER, raising=False)
    p, summary, env, serve = _launch(TT_METAL_RUST_TOOLCHAIN=with_link, **{SWITCH: 1})
    own, cpp = "with their own core order", f"with the C++ kernels' core order ({ORDER}=0)"
    assert p.returncode == 0 and env[ORDER] == "1" and f"experts in Rust (toolchain {with_link}) {own}" in summary, p.stderr[-2000:]
    p, line, back, serve0 = _launch(TT_METAL_RUST_TOOLCHAIN=with_link, **{SWITCH: 1, ORDER: 0})
    assert p.returncode == 0 and back[ORDER] == "0" and serve0 == serve and line == summary.replace(own, cpp), p.stderr[-2000:]
    assert {k: v for k, v in env.items() if k != ORDER} == {k: v for k, v in back.items() if k != ORDER}
    p, *_ = _launch(**{ORDER: 2})
    assert p.returncode == 2 and f"{ORDER} must be 0 or 1" in p.stderr
