# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of the norms in Rust (tt/fused/resid/rust.py): the switches, the forms that take the C++ path, errors
without the toolchain, the places of the sums in the summer's page, and that tools/norm_rust_check.py's comparison sees one
bit. The kernels themselves: that tool, on the simulator."""

import os
import re
import subprocess
import sys

import pytest
import torch

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tools import norm_rust_check as check  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.resid import rust  # noqa: E402


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.setattr(rust, "RAN", {n: {"rust": 0, "cpp": 0, "cpp_because": {}} for n in rust.SWITCHES})
    for v in rust.SWITCHES.values():
        monkeypatch.delenv(v, raising=False)


@pytest.mark.parametrize("name", list(rust.SWITCHES))
def test_switch(monkeypatch, name):
    assert not rust.enabled(name) and not rust.select(name, None)
    monkeypatch.setenv(rust.SWITCHES[name], "1")
    assert rust.select(name, None) and not rust.select(name, "another form")
    assert rust.RAN[name] == {"rust": 1, "cpp": 2, "cpp_because": {"another form": 1}}
    assert all(r == {"rust": 0, "cpp": 0, "cpp_because": {}} for n, r in rust.RAN.items() if n != name)
    monkeypatch.setenv(rust.SWITCHES[name], "yes")
    with pytest.raises(ValueError):
        rust.enabled(name)


def test_ln_forms():
    form = dict(rows=3, bf16=True, n=32)
    assert not any(rust.unsupported_ln(**dict(form, rows=r)) for r in range(1, 17))
    assert all(rust.unsupported_ln(**dict(form, **x)) for x in (dict(rows=17), dict(rows=0), dict(bf16=False), dict(n=48)))


def test_step_forms():
    form = dict(rows=3, n=32, reads=1, parts=1, y_parts=2, fp32=True)
    assert not any(rust.unsupported_step(**dict(form, **x)) for x in (dict(), dict(rows=16), dict(reads=2), dict(parts=2), dict(n=24)))
    assert all(rust.unsupported_step(**dict(form, **x)) for x in (dict(rows=0), dict(rows=17), dict(n=48), dict(reads=0), dict(parts=3), dict(y_parts=4), dict(fp32=False)))


def test_a_step_needs_a_toolchain_with_segments(tmp_path, monkeypatch):
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "tt-rust-kernel").touch()
    monkeypatch.setenv("TT_METAL_RUST_TOOLCHAIN", str(tmp_path))
    with pytest.raises(RuntimeError, match="r.segments"):
        rust.helper("step")


def test_prompt_forms():
    form = dict(rows=8192, padded=8192, tiles=96, parts=2, fp32=True, tile_layout=True)
    assert not any(rust.unsupported_rows(**dict(form, **x)) for x in (dict(), dict(parts=1), dict(parts=0), dict(parts=0, fp32=False), dict(rows=8161)))
    assert all(rust.unsupported_rows(**dict(form, **x)) for x in (dict(rows=8160), dict(tiles=94), dict(parts=3), dict(fp32=False), dict(tile_layout=False)))


def test_missing_toolchain(monkeypatch, tmp_path):
    for root in (None, str(tmp_path)):
        monkeypatch.delenv("TT_METAL_RUST_TOOLCHAIN", raising=False)
        if root:
            monkeypatch.setenv("TT_METAL_RUST_TOOLCHAIN", root)
        with pytest.raises(RuntimeError, match="TT_METAL_RUST_TOOLCHAIN"):
            rust.helper("ln")
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "tt-rust-kernel").write_text("")
    monkeypatch.setitem(sys.modules, "ttnn_rust", None)  # as if it can't be imported
    with pytest.raises(RuntimeError, match="PYTHONPATH"):
        rust.helper("ln")


def test_switch_off_needs_no_toolchain():
    code = ("import sys; from models.demos.blackhole.nc95.tt.fused import ln; from models.demos.blackhole.nc95.tt.fused.resid import rust\n"
            "assert not rust.select('ln', None) and 'ttnn_rust' not in sys.modules")
    env = {k: v for k, v in os.environ.items() if k not in ("TT_METAL_RUST_TOOLCHAIN", *rust.SWITCHES.values())}
    env["PYTHONPATH"] = ":".join(p for p in env.get("PYTHONPATH", "").split(":") if "rust" not in p and "toolchain" not in p)
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


def test_places_of_the_sums():
    """No two sums in one place, all in the page, and as a tile: cores 8 i to 8 i + 7 in rows i, i + 4, i + 8 and so on, in
    this order, which is what summer.rs adds."""
    seen = {}
    for s in range(2):
        for c in range(rust.MAX_CORES):
            at = rust.place(s, c)
            quarter, row = divmod(at // 16, 16)
            assert at % 16 == 0 and at + 16 <= rust.PAGE and quarter % 2 == s
            assert quarter // 2 * 16 + row == 4 * (c % 8) + c // 8
            seen[at] = (s, c)
    assert len(seen) == 2 * rust.MAX_CORES


def test_constants_are_those_of_the_kernels():
    text = open(os.path.join(rust.KDIR, "sums.rs")).read()
    get = lambda n: int(re.search(rf"pub const {n}: u32 = (\d+);", text).group(1))  # noqa: E731
    assert (get("PAGE"), get("ADDED")) == (rust.PAGE, rust.ADDED)


@pytest.mark.parametrize("source", ["ln", "step", "summer", "sums", "norm", "rows", "statistic"])
def test_kernels_are_safe(source):
    text = open(os.path.join(rust.KDIR, f"{source}.rs")).read()
    assert "unsafe {" not in text and "unsafe fn" not in text
    assert "kernel! {" not in text or "#![forbid(unsafe_code)]" in text


def test_the_comparison_sees_one_bit():
    x = torch.randn(1, 1, 32, 64).bfloat16()
    x[0, 0, 3:] = 0
    assert not check.judge([[x]], [[x.clone()]], 3)
    for row, what in ((2, "other bits"), (3, "padding")):
        y = x.clone()
        check.bits(y)[0, 0, row, 7] ^= 1
        assert any(what in k for k in check.judge([[x]], [[y]], 3))
    # -0.0 in the padding is no 0 either
    y = x.clone()
    y[0, 0, 9, 9] = -0.0
    assert check.judge([[x]], [[y]], 3)
