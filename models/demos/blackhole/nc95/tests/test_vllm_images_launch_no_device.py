# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""tools/nc95_vllm_serve.sh with NC95_VLLM_VISION_DEVICE, and vLLM's own input side behind it (images_vllm_check.py)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

NC95 = Path(__file__).resolve().parents[1]
SERVE = NC95 / "tools" / "nc95_vllm_serve.sh"
if not Path("/data/venvs/vllm-q38fn/activate-q38fn.sh").exists():
    pytest.skip("no vLLM environment", allow_module_level=True)


def launch(setting, *args, **env):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("NC95_", "TT_MODEL_CLASS", "PYTHONPATH", "VIRTUAL_ENV"))}
    e["TT_METAL_SIMULATOR"] = "/data/config/libttsim_bh_x2.so"
    if setting is not None:
        e["NC95_VLLM_VISION_DEVICE"] = setting
    return subprocess.run([str(SERVE), *(args or ("env",))], env={**e, **env}, capture_output=True, text=True, timeout=600)


@pytest.mark.parametrize("setting", [None, "off", "OFF"])
def test_off_is_the_launch_without_images(setting):
    r = launch(setting)
    assert r.returncode == 0, r.stderr
    out = r.stdout.replace(f"NC95_VLLM_VISION_DEVICE={setting}\n", "")
    for word in ("VISION", "images on", ", images ", "Images", "mm-processor", "mm_processor", "vllm-q38fn-cuda"):
        assert word not in out, word
    assert "VIRTUAL_ENV=/data/venvs/vllm-q38fn\n" in out and "tools.nc95_vllm:NC95ForCausalLM\n" in out


@pytest.mark.parametrize("setting,venv", [("auto", "vllm-q38fn-cuda"), ("cuda", "vllm-q38fn-cuda"), ("cpu", "vllm-q38fn")])
def test_on(setting, venv):
    r = launch(setting)
    assert r.returncode == 0, r.stderr
    assert f"VIRTUAL_ENV=/data/venvs/{venv}\n" in r.stdout and "nc95_vllm_images:NC95ImagesForCausalLM\n" in r.stdout
    assert " --mm-processor-cache-gb 0 " in r.stdout.splitlines()[-1]
    assert f"images on, encoder on the host (NC95_VLLM_VISION_DEVICE={setting})" in r.stdout
    assert "images 8.6 GB" in r.stdout
    assert "VIRTUAL_ENV=/data/venvs/vllm-q38fn\n" in launch(setting, NC95_VLLM_VENV="/data/venvs/vllm-q38fn").stdout


def test_another_value_stops_the_launch():
    r = launch("gpu")
    assert r.returncode == 2 and "auto, cuda, cpu or off" in r.stderr


def cases(setting, *args):
    r = launch(setting, "offline", str(NC95 / "tests" / "images_vllm_check.py"), *args)
    assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
    return {c["name"]: c for c in (json.loads(ln.split("CASE ", 1)[1]) for ln in r.stdout.splitlines() if "CASE " in ln)}


def test_a_launch_never_takes_the_other_ones_facts():
    """vLLM stores whether a class is multimodal on disk: text after images, images after text, each with its own"""
    for setting in ("cpu", None, "cpu", None):
        assert cases(setting, "config")["config"]["multimodal"] is (setting is not None), setting


def test_vllms_own_input_side():
    c = cases("cpu")
    assert c["config"]["multimodal"] and c["config"]["whole_images"]
    assert c["text"]["places"] == [] and c["text"]["own"] == 0
    assert c["one"]["places"] == [18 * 23] and c["one"]["left"] == 0 and c["one"]["own"] == 18 * 23
    assert c["same"]["numbers"] == c["one"]["numbers"]
    assert c["largest and two"]["places"] == [55 * 55, 55]
    assert c["uuid a"]["numbers"] != c["uuid b"]["numbers"], "two pictures with one client-given name"
    assert len(set(c["four"]["numbers"])) == 4
    assert all(c[n]["exact"] is True for n in ("one", "same", "largest and two", "uuid a", "uuid b", "four")), "pixels changed"
    assert "4 image" in c["five"]["text"]
    for name, word in (("nan", "finite"), ("ids", "[IMG]")):
        assert c[name]["refused"] == "VLLMValidationError" and word in c[name]["text"], c[name]


def test_without_images_vllm_and_the_guard_refuse_them():
    c = cases("off")
    assert c["text"]["own"] == 0 and "refused" in c["one"] and "refused" in c["ids"]
