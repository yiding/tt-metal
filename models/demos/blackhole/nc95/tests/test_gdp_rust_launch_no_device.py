# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95_vllm_serve.sh and the GDP step in Rust (user 2026-12-26: the server's default): on with the toolchain's folder
last on PYTHONPATH; NC95_GDP_STEP_RUST=0 is the launch as it was; a toolchain that isn't there stops the launch. All with
the router tail, the experts, the norms, the GDP, the page rows, the MoE of prompts, the sampler and the small kernels in C++ and the DSA's
selection by the ops (OTHERS_0), which share the toolchain: test_{route,xidx,norm,gdp_prefill,moe_grouped,dsa_select,
page_rows_sampler,small}_rust_launch_no_device.py have those.

    PYTHONPATH=$PWD python -m pytest models/demos/blackhole/nc95/tests/test_gdp_rust_launch_no_device.py
"""

import os
import subprocess
from pathlib import Path

import pytest

SERVE = Path(__file__).resolve().parents[1] / "tools" / "nc95_vllm_serve.sh"
CHECKPOINT = os.environ.get("NC95_CHECKPOINT", "/data/models/NemoChonk-Nano-95B-A7B-Preview")
VENV = os.environ.get("NC95_VLLM_VENV", "/data/venvs/vllm-q38fn")
OTHERS_0 = {f"NC95_{s}_RUST": "0" for s in ("ROUTE", "DSA_SELECT", "XIDX", "LN", "RESID", "RESID_ROWS", "GDP_PREFILL", "PAGE_ROWS", "SAMPLER", "SMALL", "MOE_GROUPED")}
OWNED = ("NC95_GDP_STEP_RUST", *OTHERS_0, "TT_METAL_RUST_TOOLCHAIN")


def _launch(**extra):
    if not Path(CHECKPOINT).is_dir() or not Path(VENV, "activate-q38fn.sh").is_file():
        pytest.skip("the launcher needs the checkpoint and the vLLM venv")
    env = {k: v for k, v in os.environ.items() if k not in OWNED} | OTHERS_0 | {k: str(v) for k, v in extra.items()}
    p = subprocess.run(["bash", str(SERVE), "env"], env=env, capture_output=True, text=True, timeout=180)
    lines = p.stdout.splitlines()
    return p, lines[0] if lines else "", dict(x.split("=", 1) for x in lines[2:] if "=" in x and not x.startswith("serve:")), lines[-1:]


@pytest.fixture
def toolchain(tmp_path):
    (tmp_path / "bin").mkdir()
    (tmp_path / "python").mkdir()
    (tmp_path / "bin" / "tt-rust-kernel").write_text("#!/bin/sh\n")
    (tmp_path / "bin" / "tt-rust-kernel").chmod(0o755)
    (tmp_path / "python" / "ttnn_rust.py").write_text("def kept(parts, semaphores={}, sizes=None):\n")
    return tmp_path


def test_rust_is_the_default_and_0_is_the_way_back(toolchain):
    p, summary, env, serve = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain)
    assert p.returncode == 0, p.stderr[-2000:]
    assert env["NC95_GDP_STEP_RUST"] == "1" and env["TT_METAL_RUST_TOOLCHAIN"] == str(toolchain)
    path = env["PYTHONPATH"].split(":")
    assert path[-1] == f"{toolchain}/python" and f"GDP step in Rust (toolchain {toolchain})" in summary

    p, summary, back, serve0 = _launch(NC95_GDP_STEP_RUST=0)
    assert p.returncode == 0, p.stderr[-2000:]
    assert back["NC95_GDP_STEP_RUST"] == "0" and "GDP step in C++" in summary and serve0 == serve
    assert "TT_METAL_RUST_TOOLCHAIN" not in back and back["PYTHONPATH"].split(":") == path[:-1]
    rest = lambda e: {k: v for k, v in e.items() if k not in (*OWNED, "PYTHONPATH")}
    assert rest(env) == rest(back)


def test_no_toolchain_stops_the_launch(toolchain):
    p, *_ = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain / "none")
    assert p.returncode == 2 and "no Rust toolchain" in p.stderr and "NC95_GDP_STEP_RUST=0" in p.stderr
    (toolchain / "python" / "ttnn_rust.py").write_text("")  # an older one: every Rust kernel's program is one that the library keeps
    p, *_ = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain)
    assert p.returncode == 2 and "kept programs" in p.stderr and "NC95_GDP_STEP_RUST=0" in p.stderr
    (toolchain / "python" / "ttnn_rust.py").unlink()
    p, *_ = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain)
    assert p.returncode == 2 and "no Rust toolchain" in p.stderr
    p, *_ = _launch(TT_METAL_RUST_TOOLCHAIN=toolchain / "none", NC95_GDP_STEP_RUST=0)  # not looked at
    assert p.returncode == 0, p.stderr[-2000:]


def test_other_values_are_refused():
    p, *_ = _launch(NC95_GDP_STEP_RUST=2)
    assert p.returncode == 2 and "NC95_GDP_STEP_RUST must be 0 or 1" in p.stderr
