# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N35 launcher: NC95_VLLM_PARSERS (default 1: the mistral reasoning + tool parsers, unchanged; 0: none, test
launches only: vLLM 0.31's mistral parser attaches a grammar to every chat request, which MTP refuses).

    PYTHONPATH=$PWD python -m pytest models/demos/blackhole/nc95/tests/test_vllm_serve_parsers_no_device.py
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

SERVE = Path(__file__).resolve().parents[1] / "tools" / "nc95_vllm_serve.sh"
CHECKPOINT = os.environ.get("NC95_CHECKPOINT", "/data/models/NemoChonk-Nano-95B-A7B-Preview")
VENV = os.environ.get("NC95_VLLM_VENV", "/data/venvs/vllm-q38fn")
FLAGS = ("--reasoning-parser", "--tool-call-parser", "--enable-auto-tool-choice")


def _env_mode(value):
    if not Path(CHECKPOINT).is_dir() or not Path(VENV, "activate-q38fn.sh").is_file():
        pytest.skip("the launcher's env mode needs the checkpoint and the vLLM venv")
    env = {k: v for k, v in os.environ.items() if k != "NC95_VLLM_PARSERS"}
    if value is not None:
        env["NC95_VLLM_PARSERS"] = value
    return subprocess.run(["bash", str(SERVE), "env"], env=env, capture_output=True, text=True, timeout=120)


def _serve_line(p):
    assert p.returncode == 0, p.stderr[-2000:]
    return next(x for x in p.stdout.splitlines() if x.startswith("serve:")), p.stdout.splitlines()[0]


@pytest.mark.parametrize("value", [None, "1"])
def test_default_keeps_the_parsers(value):
    line, summary = _serve_line(_env_mode(value))
    assert all(f in line for f in FLAGS)
    assert "--reasoning-parser mistral" in line and "--tool-call-parser mistral" in line
    assert "automatic chat grammar" in summary and "N53" in summary  # (N35's open item, the 400, is closed)


def test_zero_drops_all_three():
    line, summary = _serve_line(_env_mode("0"))
    assert not any(f in line for f in FLAGS)
    assert "parsers OFF" in summary


@pytest.mark.parametrize("bad", ["2", "off", "yes"])
def test_bad_values_stop_the_launch(bad):
    p = _env_mode(bad)
    assert p.returncode == 2 and "NC95_VLLM_PARSERS" in p.stderr
