# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95_vllm_serve.sh and the kernels in Rust: they have no other version, so each launch needs a toolchain that has what they
use.

    PYTHONPATH=$PWD python -m pytest models/demos/blackhole/nc95/tests/test_rust_launch_no_device.py
"""

import os
import subprocess
from pathlib import Path

import pytest

SERVE = Path(__file__).resolve().parents[1] / "tools" / "nc95_vllm_serve.sh"
CHECKPOINT = os.environ.get("NC95_CHECKPOINT", "/data/models/NemoChonk-Nano-95B-A7B-Preview")
VENV = os.environ.get("NC95_VLLM_VENV", "/data/venvs/vllm-q38fn")
OWNED = ("TT_METAL_RUST_TOOLCHAIN",)
# what the kernels use, by the name in the launcher's message: a file of the toolchain and the line that has it
LIBRARY = {
    "kept programs": ("python/ttnn_rust.py", "def kept(parts, semaphores={}, sizes=None):"),
    "matmul_column": ("rust/safe/compute.rs", "    pub fn matmul_column<A: Input>() {}"),
    "announced": ("rust/safe/links.rs", "    pub fn announced(&self) -> Announced<L> { Announced(PhantomData) }"),
    "tables in L1": ("rust/safe/tables.rs", "    pub fn table(self) -> Table<'a, B, S> {"),
    "change_half_rows": ("rust/safe/tiles.rs", "    pub fn change_half_rows<const T: usize>(&mut self) {}"),
    "r.segments": ("rust/safe/data_movement.rs", "    pub fn segments<'a>() {}"),
    "an exchange between two cards": ("rust/safe/across.rs", "    pub fn across<const S: u32, const N: usize>() {}"),
    "InHalves": ("rust/safe/halves.rs", "pub struct InHalves<F, const T: u32, const S: u32>(PhantomData<F>);"),
    "adding in L1": ("rust/safe/compute.rs", "    pub fn adding<T>() {}"),
    "reads on a channel": ("rust/safe/data_movement.rs", "    pub fn on_channel<R>() {}"),
    "records in the host's memory": ("rust/safe/host.rs", "    pub fn to_host<'env, R>() {}"),
}


def _launch(**extra):
    if not Path(CHECKPOINT).is_dir() or not Path(VENV, "activate-q38fn.sh").is_file():
        pytest.skip("the launcher needs the checkpoint and the vLLM venv")
    env = {k: v for k, v in os.environ.items() if k not in OWNED} | {k: str(v) for k, v in extra.items()}
    p = subprocess.run(["bash", str(SERVE), "env"], env=env, capture_output=True, text=True, timeout=180)
    lines = p.stdout.splitlines()
    return p, lines[0] if lines else "", dict(x.split("=", 1) for x in lines[2:] if "=" in x and not x.startswith("serve:")), lines[-1:]


def make(root, without=None):
    for d in ("bin", "python", "rust/safe"):
        (root / d).mkdir(parents=True)
    (root / "bin" / "tt-rust-kernel").write_text("#!/bin/sh\n")
    (root / "bin" / "tt-rust-kernel").chmod(0o755)
    (root / "python" / "ttnn_rust.py").write_text("")
    for name, (file, line) in LIBRARY.items():
        if name != without:
            with open(root / file, "a") as f:  # several of them can be in one file
                f.write(line + "\n")
    return root


@pytest.fixture
def toolchain(tmp_path):
    return make(tmp_path / "toolchain")


def test_the_launchers_own_toolchain():
    p, summary, env, _ = _launch()
    assert p.returncode == 0, p.stderr[-2000:]
    root = env["TT_METAL_RUST_TOOLCHAIN"]
    assert "tt-llvm-toolchain 5164d71," in Path(root, "VERSION").read_text()
    assert f"; kernels in Rust (toolchain {root});" in summary and env["PYTHONPATH"].split(":")[-1] == f"{root}/python"
    assert not [k for k in env if k.startswith("NC95_") and "_RUST" in k]  # no switch for a kernel that has one version


def test_another_toolchain(toolchain):
    p, summary, env, _ = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain)
    assert p.returncode == 0, p.stderr[-2000:]
    path = env["PYTHONPATH"].split(":")
    assert env["TT_METAL_RUST_TOOLCHAIN"] == str(toolchain) and f"; kernels in Rust (toolchain {toolchain});" in summary
    assert path[-1] == f"{toolchain}/python" and path.count(path[-1]) == 1


@pytest.mark.parametrize("missing", [".", "bin/tt-rust-kernel", "python/ttnn_rust.py"])
def test_no_toolchain_stops_the_launch(toolchain, missing):
    root = toolchain / "none" if missing == "." else toolchain
    if missing != ".":
        (toolchain / missing).unlink()
    p, *_ = _launch(TT_METAL_RUST_TOOLCHAIN=root)
    assert p.returncode == 2 and f"no Rust toolchain in TT_METAL_RUST_TOOLCHAIN={root} " in p.stderr, p.stderr[-2000:]


@pytest.mark.parametrize("name", LIBRARY)
def test_an_older_library_stops_the_launch(tmp_path, name):
    p, *_ = _launch(TT_METAL_RUST_TOOLCHAIN=make(tmp_path / "old", without=name))
    assert p.returncode == 2 and f"a Rust toolchain with {name}, " in p.stderr, p.stderr[-2000:]


def test_without_the_paged_pool_the_launch_line_says_the_ops(toolchain):
    p, summary, *_ = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain)
    assert p.returncode == 0 and "by the ops" not in summary, p.stderr[-2000:]
    p, summary, *_ = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain, NC95_KV_PAGED=0)
    assert p.returncode == 0 and "DSA selection by the ops (NC95_KV_PAGED=0" in summary, p.stderr[-2000:]
