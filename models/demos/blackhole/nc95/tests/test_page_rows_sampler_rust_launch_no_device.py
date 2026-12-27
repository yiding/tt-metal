# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95_vllm_serve.sh with page_rows and the sampler in Rust: both on by default; NC95_PAGE_ROWS_RUST=0 and NC95_SAMPLER_RUST=0,
the C++ kernels, are the ways back and change only their switch and the launch line; each needs the toolchain, and sets it, alone too.

    PYTHONPATH=$PWD python -m pytest models/demos/blackhole/nc95/tests/test_page_rows_sampler_rust_launch_no_device.py
"""

import pytest

from models.demos.blackhole.nc95.tests.test_gdp_rust_launch_no_device import _launch, toolchain  # noqa: F401

PAGE, SAMPLER = SWITCHES = ("NC95_PAGE_ROWS_RUST", "NC95_SAMPLER_RUST")
OTHERS_OFF = {"NC95_GDP_STEP_RUST": 0}  # _launch has the rest at 0
NAMES = {PAGE: "page rows", SAMPLER: "sampler"}
PARTS = "argmax,ctl,sample,unshard"  # the grammar's mask stays in C++
DEFAULT, NOTES = {PAGE: "1", SAMPLER: PARTS}, {PAGE: "page rows in Rust", SAMPLER: f"sampler in Rust: {PARTS}"}
TABLE, HALF_ROWS = "    pub fn table(self) -> Table<'a, B, S> {\n", "    pub fn change_half_rows<const T: usize>(&mut self) {}\n"
NEEDS = {PAGE: (HALF_ROWS, "tables in L1"), SAMPLER: (TABLE, "change_half_rows")}  # a library without what the switch needs, and what the launcher says


@pytest.fixture
def with_tables(toolchain):  # noqa: F811
    return library(toolchain, TABLE + HALF_ROWS)


def library(root, text):
    (root / "rust" / "safe").mkdir(parents=True)
    (root / "rust" / "safe" / "tiles.rs").write_text(text)
    return root


@pytest.mark.parametrize("switch", SWITCHES)
def test_on_by_default_and_0_changes_only_the_switch(with_tables, switch):
    default = {s: "" for s in SWITCHES}  # empty counts as not set
    p, summary, env, serve = _launch(TT_METAL_RUST_TOOLCHAIN=with_tables, **default)
    assert p.returncode == 0, p.stderr[-2000:]
    assert all(env[s] == DEFAULT[s] and f"; {NOTES[s]} (toolchain {with_tables});" in summary for s in SWITCHES)

    p, line, back, serve0 = _launch(TT_METAL_RUST_TOOLCHAIN=with_tables, **default | {switch: 0})
    assert p.returncode == 0, p.stderr[-2000:]
    rust, cpp = f"{NOTES[switch]} (toolchain {with_tables})", f"{NAMES[switch]} in C++ ({switch}=0)"
    assert back[switch] == "0" and serve0 == serve and line == summary.replace(rust, cpp)
    assert {k: v for k, v in env.items() if k != switch} == {k: v for k, v in back.items() if k != switch}


@pytest.mark.parametrize("switch", SWITCHES)
def test_each_needs_the_toolchain_alone_too(with_tables, switch):
    p, _, env, _ = _launch(TT_METAL_RUST_TOOLCHAIN=with_tables, **OTHERS_OFF, **{switch: 1})
    assert p.returncode == 0, p.stderr[-2000:]
    assert env["TT_METAL_RUST_TOOLCHAIN"] == str(with_tables) and env["PYTHONPATH"].split(":").count(f"{with_tables}/python") == 1
    p, *_ = _launch(TT_METAL_RUST_TOOLCHAIN=with_tables / "none", **OTHERS_OFF, **{switch: 1})
    assert p.returncode == 2 and "no Rust toolchain" in p.stderr and f"{switch}=0" in p.stderr
    p, *_ = _launch(TT_METAL_RUST_TOOLCHAIN=with_tables / "none", **OTHERS_OFF)  # not looked at
    assert p.returncode == 0, p.stderr[-2000:]


@pytest.mark.parametrize("switch", SWITCHES)
def test_a_toolchain_without_its_operation_is_refused(toolchain, switch):  # noqa: F811
    text, name = NEEDS[switch]
    p, *_ = _launch(TT_METAL_RUST_TOOLCHAIN=library(toolchain, text), **{s: int(s == switch) for s in SWITCHES})
    assert p.returncode == 2 and name in p.stderr and f"{switch}=0" in p.stderr, p.stderr[-2000:]


def test_the_launchers_own_toolchain_has_them():
    p, summary, env, _ = _launch(**{s: "" for s in SWITCHES})
    assert p.returncode == 0, p.stderr[-2000:]
    assert all(env[s] == DEFAULT[s] for s in SWITCHES)


@pytest.mark.parametrize("value", ["1", "0", PARTS, "argmax", "ctl,sample", "mask", "unshard,mask", "all parts", "2", "argmax,", "nothing", "argmax,nothing"])
def test_the_launcher_and_the_sampler_take_the_same_values(with_tables, monkeypatch, value):
    from models.demos.blackhole.nc95.tt.fused import sampler_rust

    value = ",".join(sampler_rust.PARTS) if value == "all parts" else value
    monkeypatch.setenv(SAMPLER, value)
    p, summary, env, _ = _launch(TT_METAL_RUST_TOOLCHAIN=with_tables, **{SAMPLER: value})
    try:
        parts = sampler_rust.wanted()
    except ValueError:
        assert p.returncode == 2 and f"{SAMPLER} must be 0, 1 or a list of {','.join(sampler_rust.PARTS)}, got" in p.stderr
        return
    assert p.returncode == 0 and env[SAMPLER] == value, p.stderr[-2000:]
    note = f"sampler in C++ ({SAMPLER}=0)" if not parts else "sampler in Rust: all parts (" if value == "1" else f"sampler in Rust: {value} ("
    assert f"; {note}" in summary


def test_other_values_of_page_rows_are_refused():
    p, *_ = _launch(**{PAGE: 2})
    assert p.returncode == 2 and f"{PAGE} must be 0 or 1" in p.stderr
