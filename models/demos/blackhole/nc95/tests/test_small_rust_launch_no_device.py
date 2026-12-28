# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95_vllm_serve.sh with the small kernels in Rust: NC95_SMALL_RUST's default, its other values, and the toolchain that it needs.

    PYTHONPATH=$PWD python -m pytest models/demos/blackhole/nc95/tests/test_small_rust_launch_no_device.py
"""

import pytest

from models.demos.blackhole.nc95.tests.test_gdp_rust_launch_no_device import _launch, toolchain  # noqa: F401
from models.demos.blackhole.nc95.tt.fused import small_rust

SWITCH, DEFAULT, OTHERS_OFF = small_rust.SWITCH, "attend,kv,chunk_rows,pick,commit,prefix,layout", {"NC95_GDP_STEP_RUST": 0}  # _launch has the rest at 0


def note(value, root):
    return f"small kernels in C++ ({SWITCH}=0)" if value == "0" else f"small kernels in Rust: {'all parts' if value == '1' else value} (toolchain {root})"


@pytest.fixture
def with_kept(toolchain):  # noqa: F811
    (toolchain / "python" / "ttnn_rust.py").write_text("def kept(parts, semaphores={}, sizes=None):\n")
    return toolchain


def test_the_default_and_the_other_side_change_only_the_switch(with_kept):
    p, summary, env, serve = _launch(TT_METAL_RUST_TOOLCHAIN=with_kept, **{SWITCH: ""})  # empty counts as not set
    assert p.returncode == 0, p.stderr[-2000:]
    assert env[SWITCH] == DEFAULT and f"; {note(DEFAULT, with_kept)};" in summary
    other = "1" if DEFAULT == "0" else "0"
    p, line, back, serve0 = _launch(TT_METAL_RUST_TOOLCHAIN=with_kept, **{SWITCH: other})
    assert p.returncode == 0 and back[SWITCH] == other and serve0 == serve, p.stderr[-2000:]
    assert line == summary.replace(note(DEFAULT, with_kept), note(other, with_kept))
    assert {k: v for k, v in env.items() if k != SWITCH} == {k: v for k, v in back.items() if k != SWITCH}


def test_it_needs_the_toolchain_alone_too(with_kept):
    p, _, env, _ = _launch(TT_METAL_RUST_TOOLCHAIN=with_kept, **OTHERS_OFF, **{SWITCH: "kv"})
    assert p.returncode == 0, p.stderr[-2000:]
    assert env["TT_METAL_RUST_TOOLCHAIN"] == str(with_kept) and env["PYTHONPATH"].split(":").count(f"{with_kept}/python") == 1
    p, *_ = _launch(TT_METAL_RUST_TOOLCHAIN=with_kept / "none", **OTHERS_OFF, **{SWITCH: 1})
    assert p.returncode == 2 and "no Rust toolchain" in p.stderr and f"{SWITCH}=0" in p.stderr
    p, *_ = _launch(TT_METAL_RUST_TOOLCHAIN=with_kept / "none", **OTHERS_OFF, **{SWITCH: 0})  # not looked at
    assert p.returncode == 0, p.stderr[-2000:]
    (with_kept / "python" / "ttnn_rust.py").write_text("")
    p, *_ = _launch(TT_METAL_RUST_TOOLCHAIN=with_kept, **{SWITCH: 1})
    assert p.returncode == 2 and "kept programs" in p.stderr and f"{SWITCH}=0" in p.stderr


def test_the_launchers_own_toolchain_has_kept_programs():
    p, _, env, _ = _launch(**{SWITCH: 1})
    assert p.returncode == 0 and env[SWITCH] == "1", p.stderr[-2000:]


@pytest.mark.parametrize("value", ["1", "0", "all parts", *small_rust.PARTS, "kv,attend", "2", "kv,", "nothing", "kv,nothing"])
def test_the_launcher_and_the_model_take_the_same_values(with_kept, monkeypatch, value):
    value = ",".join(small_rust.PARTS) if value == "all parts" else value
    monkeypatch.setenv(SWITCH, value)
    p, summary, env, _ = _launch(TT_METAL_RUST_TOOLCHAIN=with_kept, **{SWITCH: value})
    try:
        small_rust.wanted()
    except ValueError:
        assert p.returncode == 2 and f"{SWITCH} must be 0, 1 or a list of {','.join(small_rust.PARTS)}, got" in p.stderr
        return
    assert p.returncode == 0 and env[SWITCH] == value and f"; {note(value, with_kept)};" in summary, p.stderr[-2000:]
