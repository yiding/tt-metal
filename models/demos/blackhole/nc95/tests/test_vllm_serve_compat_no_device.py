# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N35 launcher: the mistral_common compat shim (tools/vllm_compat) is on by default (the user approved it
2026-12-20). nc95_vllm_serve.sh's env mode: unset or 1 puts tools/vllm_compat first on PYTHONPATH after the preflight
and logs "shim on" in the launch line; 0 leaves it out and logs "shim off"; anything else stops the launch (exit 2).
A preflight refusal (another vLLM: the shim's exit 87) stops the launch too (exit 2).

    PYTHONPATH=$PWD python -m pytest models/demos/blackhole/nc95/tests/test_vllm_serve_compat_no_device.py
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
SERVE = TOOLS / "nc95_vllm_serve.sh"
CHECKPOINT = os.environ.get("NC95_CHECKPOINT", "/data/models/NemoChonk-Nano-95B-A7B-Preview")
VENV = os.environ.get("NC95_VLLM_VENV", "/data/venvs/vllm-q38fn")


def _env_mode(value: str | None):
    if not Path(CHECKPOINT).is_dir() or not Path(VENV, "activate-q38fn.sh").is_file():
        pytest.skip("the launcher's env mode needs the checkpoint and the vLLM venv")
    env = {k: v for k, v in os.environ.items() if k != "NC95_VLLM_MISTRAL_COMPAT"}
    if value is not None:
        env["NC95_VLLM_MISTRAL_COMPAT"] = value
    return subprocess.run(["bash", str(SERVE), "env"], env=env, capture_output=True, text=True, timeout=180)


def _pythonpath(stdout: str) -> list[str]:
    line = next(x for x in stdout.splitlines() if x.startswith("PYTHONPATH="))
    return line.split("=", 1)[1].split(":")


@pytest.mark.parametrize("value", [None, "1"])
def test_shim_on_by_default(value):
    p = _env_mode(value)
    assert p.returncode == 0, p.stderr[-2000:]
    summary = p.stdout.splitlines()[0]
    assert "compat shim on (vLLM 0.31.0" in summary
    assert _pythonpath(p.stdout)[0] == str(TOOLS / "vllm_compat")
    assert "NC95_VLLM_MISTRAL_COMPAT=1" in p.stdout.splitlines()


def test_shim_off_when_0():
    p = _env_mode("0")
    assert p.returncode == 0, p.stderr[-2000:]
    assert "compat shim off" in p.stdout.splitlines()[0]
    assert str(TOOLS / "vllm_compat") not in _pythonpath(p.stdout)


@pytest.mark.parametrize("bad", ["2", "yes", "on"])
def test_other_values_stop_the_launch(bad):
    p = _env_mode(bad)
    assert p.returncode == 2 and "NC95_VLLM_MISTRAL_COMPAT must be 0 or 1" in p.stderr


def test_a_refused_preflight_stops_the_launch(tmp_path):
    """a vLLM other than 0.31.0 ahead on the path: the sitecustomize exits 87 in the preflight -> launch exit 2"""
    if not Path(CHECKPOINT).is_dir() or not Path(VENV, "activate-q38fn.sh").is_file():
        pytest.skip("the launcher's env mode needs the checkpoint and the vLLM venv")
    fake = tmp_path / "site"
    (fake / "vllm-9.9.9.dist-info").mkdir(parents=True)
    (fake / "vllm-9.9.9.dist-info" / "METADATA").write_text("Metadata-Version: 2.1\nName: vllm\nVersion: 9.9.9\n")
    env = {k: v for k, v in os.environ.items() if k != "NC95_VLLM_MISTRAL_COMPAT"}
    env["NC95_VLLM_PLUGIN_SRC"] = str(fake)  # the launcher puts it on PYTHONPATH (ahead of the venv)
    (fake / "vllm_tt_plugin").mkdir()
    p = subprocess.run(["bash", str(SERVE), "env"], env=env, capture_output=True, text=True, timeout=180)
    assert p.returncode == 2 and "refused" in p.stderr, (p.returncode, p.stderr[-2000:])
