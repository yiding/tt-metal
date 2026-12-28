# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of tt/fused/rust_toolchain.py: what is said without a toolchain, that nothing needs one before a kernel's first launch,
that all kernels' modules ask this one place, and that the kernels' sources have no unsafe code."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt.fused import rust_toolchain  # noqa: E402

NC95 = Path(rust_toolchain.__file__).resolve().parents[2]


def test_missing_toolchain(monkeypatch, tmp_path):
    monkeypatch.setattr(rust_toolchain, "_found", set())
    for root in (None, "", str(tmp_path)):
        monkeypatch.delenv(rust_toolchain.VARIABLE, raising=False)
        if root is not None:
            monkeypatch.setenv(rust_toolchain.VARIABLE, root)
        with pytest.raises(RuntimeError, match=rust_toolchain.VARIABLE):
            rust_toolchain.helper()
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "tt-rust-kernel").write_text("")
    monkeypatch.setitem(sys.modules, "ttnn_rust", None)  # as if it can't be imported
    with pytest.raises(RuntimeError, match=f"{tmp_path}/python into PYTHONPATH"):
        rust_toolchain.helper()
    module = object()
    monkeypatch.setitem(sys.modules, "ttnn_rust", module)
    assert rust_toolchain.helper() is module


def test_refuse():
    rust_toolchain.refuse("ln", None)
    with pytest.raises(ValueError, match="ln: there is no kernel for this form: 3 cards"):
        rust_toolchain.refuse("ln", "3 cards")


def modules():
    return [".".join(("models.demos.blackhole.nc95", *p.relative_to(NC95).with_suffix("").parts)).removesuffix(".__init__") for p in sorted((NC95 / "tt").rglob("*.py"))]


def test_no_module_needs_the_toolchain_to_be_imported():
    code = f"import importlib, sys\nfor m in {modules()}: importlib.import_module(m)\nassert 'ttnn_rust' not in sys.modules"
    env = {k: v for k, v in os.environ.items() if k != rust_toolchain.VARIABLE}
    env["PYTHONPATH"] = ":".join(p for p in env.get("PYTHONPATH", "").split(":") if "toolchain" not in p)
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


def test_one_place_looks_for_the_toolchain():
    for p in (NC95 / "tt").rglob("*.py"):
        text = p.read_text()
        if p.name != "rust_toolchain.py":
            assert "import ttnn_rust" not in text and rust_toolchain.VARIABLE not in text and "def helper" not in text, p


def test_the_kernels_are_safe():
    sources = list((NC95 / "tt").rglob("*.rs"))
    assert len(sources) > 20
    for p in sources:
        text = p.read_text()
        assert not re.search(r"\bunsafe\b", text.replace("#![forbid(unsafe_code)]", "")), p
        assert "#![forbid(unsafe_code)]" in text or "kernel!" not in text, p
