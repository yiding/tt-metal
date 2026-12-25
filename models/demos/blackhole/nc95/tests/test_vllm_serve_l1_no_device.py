# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N35 launcher: the kernel-config ring (N41, q38fn GL1). nc95_vllm_serve.sh builds vLLM's additional_config itself;
its tt.worker_l1_size must be what tt/runtime.mesh_open_l1_params gives the eager tools for the same
NC95_KERNEL_CONFIG_EXTRA_KIB (none at 0), and out-of-range values must stop the launch.

    PYTHONPATH=$PWD python -m pytest models/demos/blackhole/nc95/tests/test_vllm_serve_l1_no_device.py
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

SERVE = Path(__file__).resolve().parents[1] / "tools" / "nc95_vllm_serve.sh"
CHECKPOINT = os.environ.get("NC95_CHECKPOINT", "/data/models/NemoChonk-Nano-95B-A7B-Preview")
VENV = os.environ.get("NC95_VLLM_VENV", "/data/venvs/vllm-q38fn")


def _env_mode(extra: str | None):
    if not Path(CHECKPOINT).is_dir() or not Path(VENV, "activate-q38fn.sh").is_file():
        pytest.skip("the launcher's env mode needs the checkpoint and the vLLM venv")
    env = {k: v for k, v in os.environ.items() if k != "NC95_KERNEL_CONFIG_EXTRA_KIB"}
    if extra is not None:
        env["NC95_KERNEL_CONFIG_EXTRA_KIB"] = extra
    return subprocess.run(["bash", str(SERVE), "env"], env=env, capture_output=True, text=True, timeout=120)


def _launch(extra: str | None):
    p = _env_mode(extra)
    assert p.returncode == 0, p.stderr[-2000:]
    line = next(x for x in p.stdout.splitlines() if x.startswith("NC95_VLLM_LLM_KWARGS="))
    kwargs = json.loads(line.split("=", 1)[1])
    return kwargs["additional_config"]["tt"], p.stdout.splitlines()[0]


@pytest.mark.parametrize("extra", [None, "0", "64", "128", "512"])
def test_worker_l1_size_matches_the_runtime_rule(extra):
    from models.demos.blackhole.nc95.tt import runtime as R

    if not hasattr(R, "mesh_open_l1_params"):
        pytest.fail("tt/runtime.mesh_open_l1_params missing: this test needs N41 (kernel-config ring) underneath")
    environ = {} if extra is None else {"NC95_KERNEL_CONFIG_EXTRA_KIB": extra}
    want = R.mesh_open_l1_params(environ)
    tt, summary = _launch(extra)
    assert {k: v for k, v in tt.items() if k == "worker_l1_size"} == want
    kib = R.kernel_config_extra_kib(environ)
    assert f"kernel-config ring +{kib} KiB" in summary  # the launch line logs it


@pytest.mark.parametrize("bad", ["513", "-1", "x", "64k"])
def test_out_of_range_values_stop_the_launch(bad):
    p = _env_mode(bad)
    assert p.returncode == 2 and "NC95_KERNEL_CONFIG_EXTRA_KIB" in p.stderr
