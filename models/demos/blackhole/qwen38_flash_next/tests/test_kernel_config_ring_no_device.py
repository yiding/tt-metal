# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""GL1: the kernel-config ring knob (``QWEN38_KERNEL_CONFIG_EXTRA_KIB``) for the eager tools' mesh open and the launcher."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from models.demos.blackhole.qwen38_flash_next.config import (
    BH_DEFAULT_WORKER_L1_SIZE,
    KERNEL_CONFIG_EXTRA_ENV,
    KERNEL_CONFIG_EXTRA_KIB_DEFAULT,
    kernel_config_extra_kib,
    mesh_open_l1_params,
)

MODEL_DIR = Path(__file__).resolve().parents[1]
WRAPPER = MODEL_DIR / "tools" / "qwen38_vllm_serve.sh"
REPO = MODEL_DIR.parents[3]


def test_no_device_kernel_config_extra_default_and_values() -> None:
    assert KERNEL_CONFIG_EXTRA_KIB_DEFAULT == 64
    assert kernel_config_extra_kib({}) == 64
    assert mesh_open_l1_params({}) == {"worker_l1_size": 1_460_288 - 65_536}
    assert mesh_open_l1_params({KERNEL_CONFIG_EXTRA_ENV: "0"}) == {}
    assert mesh_open_l1_params({KERNEL_CONFIG_EXTRA_ENV: "32"}) == {"worker_l1_size": 1_460_288 - 32_768}
    assert kernel_config_extra_kib({KERNEL_CONFIG_EXTRA_ENV: "512"}) == 512


@pytest.mark.parametrize("raw", ["-1", "513", "x", "6.5", ""])
def test_no_device_kernel_config_extra_refuses_bad_values(raw) -> None:
    with pytest.raises(ValueError, match=KERNEL_CONFIG_EXTRA_ENV):
        kernel_config_extra_kib({KERNEL_CONFIG_EXTRA_ENV: raw})


def test_static_bh_default_worker_l1_size_matches_the_hal_source() -> None:
    """1,460,288 = MEM_L1_SIZE (1536 KiB) - (MEM_MAP_END + the 69 KiB default ring, 64-byte aligned). Pin the two HAL
    constants it rests on, so a tt-metal change to either fails here rather than silently shrinking the user L1."""

    hal = REPO / "tt_metal/llrt/hal/tt-1xx/blackhole/bh_hal_tensix.cpp"
    mem_map = REPO / "tt_metal/hw/inc/internal/tt-1xx/blackhole/dev_mem_map.h"
    if not hal.is_file() or not mem_map.is_file():
        pytest.skip("tt-metal sources not in this checkout")
    assert re.search(r"default_l1_kernel_config_size\s*=\s*69\s*\*\s*1024", hal.read_text())
    assert re.search(r"#define MEM_L1_SIZE \(1536 \* 1024\)", mem_map.read_text())
    assert BH_DEFAULT_WORKER_L1_SIZE == 1536 * 1024 - 112_576


def test_static_the_launcher_and_the_eager_open_use_the_same_rule() -> None:
    text = WRAPPER.read_text()
    assert 'kc_extra="${QWEN38_KERNEL_CONFIG_EXTRA_KIB:-64}"' in text
    assert f"$((1460288 - kc_extra * 1024))" in text and BH_DEFAULT_WORKER_L1_SIZE == 1460288
    session = (MODEL_DIR / "tools" / "qwen38_chat_session.py").read_text()
    assert "**mesh_open_l1_params()," in session


@pytest.mark.skipif(not Path("/data/venvs/vllm-q38fn/activate-q38fn.sh").is_file(), reason="needs the vLLM venv")
@pytest.mark.parametrize("extra, expected", [(None, 1_394_752), ("0", None), ("08", 1_452_096)])
def test_no_device_the_launcher_passes_worker_l1_size(extra, expected) -> None:
    environ = {
        key: value for key, value in os.environ.items() if not key.startswith(("TT_", "QWEN38_TP", "VIRTUAL_ENV"))
    }
    environ.pop(KERNEL_CONFIG_EXTRA_ENV, None)
    if extra is not None:
        environ[KERNEL_CONFIG_EXTRA_ENV] = extra
    out = subprocess.run(
        ["bash", str(WRAPPER), "--tp", "2", "env"], env=environ, capture_output=True, text=True, check=True
    ).stdout
    lines = dict(line.split("=", 1) for line in out.splitlines() if "=" in line and not line.startswith("serve:"))
    tt = json.loads(lines["QWEN38_VLLM_LLM_KWARGS"])["additional_config"]["tt"]
    assert tt.get("worker_l1_size") == expected
    assert lines[KERNEL_CONFIG_EXTRA_ENV] == str(int(extra or "64"))
    bad = subprocess.run(
        ["bash", str(WRAPPER), "--tp", "2", "env"], env={**environ, KERNEL_CONFIG_EXTRA_ENV: "600"}, capture_output=True
    )
    assert bad.returncode == 2
