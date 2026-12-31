# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""tools/nc95_vllm_serve.sh with NC95_VLLM_VISION_DEVICE, and vLLM's own input side behind it (images_vllm_check.py)."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from models.demos.blackhole.nc95.tools import nc95_vllm_vision as V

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


@pytest.mark.parametrize("setting", ["off", "OFF"])
def test_off_is_the_launch_without_images(setting):
    r = launch(setting)
    assert r.returncode == 0, r.stderr
    out = r.stdout.replace(f"NC95_VLLM_VISION_DEVICE={setting}\n", "")
    for word in ("VISION", "images on", ", images ", "Images", "mm-processor", "mm_processor", "media", "MEDIA", "vllm-q38fn-cuda"):
        assert word not in out, word
    assert "VIRTUAL_ENV=/data/venvs/vllm-q38fn\n" in out and "tools.nc95_vllm:NC95ForCausalLM\n" in out


@pytest.mark.parametrize("setting,venv", [(None, "vllm-q38fn-cuda"), ("auto", "vllm-q38fn-cuda"), ("cuda", "vllm-q38fn-cuda"), ("cpu", "vllm-q38fn")])
def test_on(setting, venv):
    r = launch(setting)
    assert r.returncode == 0, r.stderr
    assert f"VIRTUAL_ENV=/data/venvs/{venv}\n" in r.stdout and "nc95_vllm_images:NC95ImagesForCausalLM\n" in r.stdout
    assert " --mm-processor-cache-gb 0 " in r.stdout.splitlines()[-1]
    assert f"images on, encoder on the host (NC95_VLLM_VISION_DEVICE={setting or 'auto'})" in r.stdout
    assert f"NC95_VLLM_VISION_DEVICE={setting or 'auto'}\n" in r.stdout
    assert "images 17.2 GB" in r.stdout
    assert "VIRTUAL_ENV=/data/venvs/vllm-q38fn\n" in launch(setting, NC95_VLLM_VENV="/data/venvs/vllm-q38fn").stdout


BUDGETS = """
import json, os
from vllm.engine.arg_utils import EngineArgs
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.encoder_budget import MultiModalBudget
from vllm.usage.usage_lib import UsageContext
kw = json.loads(os.environ["NC95_VLLM_LLM_KWARGS"])
c = EngineArgs(model=kw["tokenizer"], **kw).create_engine_config(usage_context=UsageContext.OPENAI_API_SERVER)
s, b = c.scheduler_config, MultiModalBudget(c, MULTIMODAL_REGISTRY)
print("BUDGETS", json.dumps([s.enable_chunked_prefill, s.max_num_batched_tokens, s.max_num_scheduled_tokens, b.encoder_compute_budget, b.encoder_cache_size]))
"""


@pytest.mark.parametrize("paged", [1, 0])
def test_one_step_takes_the_pictures_of_a_whole_prompt(paged):
    """with NC95_KV_PAGED=0 the launcher left vLLM's 2048 tokens per step; the budget for pictures is made from it (3025, one
    large picture) before the plugin raises the 2048, so vLLM cut a prompt in front of its second large picture: the server ended"""
    r = launch("cpu", NC95_KV_PAGED=str(paged))
    assert r.returncode == 0, r.stderr
    serve = r.stdout.splitlines()[-1]
    n = int(re.search(r" --max-model-len (\d+) ", serve).group(1))
    kwargs = json.loads(next(x for x in r.stdout.splitlines() if x.startswith("NC95_VLLM_LLM_KWARGS=")).split("=", 1)[1])
    assert serve.count(f" --max-num-batched-tokens {n} ") == 1 and kwargs["max_num_batched_tokens"] == kwargs["max_model_len"] == n
    assert ("--enable-chunked-prefill" in serve) is ("enable_chunked_prefill" in kwargs) is bool(paged)
    r = launch("cpu", "offline", "-c", BUDGETS, NC95_KV_PAGED=str(paged))
    got = [x for x in r.stdout.splitlines() if x.startswith("BUDGETS ")]
    assert got, (r.stdout + r.stderr)[-2000:]
    assert json.loads(got[0].split(" ", 1)[1]) == [bool(paged), n, n, n, n]


def test_off_passes_on_what_the_caller_says_of_hosts():
    """images off: naming hosts changes nothing that the launcher makes"""
    a, b = launch("off"), launch("off", "env", "--allowed-media-domains", "a.example")
    a, b = (re.sub(r"[0-9.]+ GB", "_ GB", r.stdout) for r in (a, b))  # the host's free memory is in it
    assert a == b and "NC95_VLLM_LLM_KWARGS" in a


@pytest.mark.parametrize("given,ours", [
    ((), True), (("--allowed-media-domains", "a.example", "b.example"), False), (("--allowed-media-domains=a.example",), False),
    (("--allowed_media_domains", "a.example"), False), (("--allowed_media_domains=a.example",), False),
    (("--allowed-local-media-path", "/x"), True)])
def test_pictures_come_inside_the_request_unless_the_caller_names_hosts(given, ours):
    r = launch("cpu", "env", *given)
    assert r.returncode == 0, r.stderr
    serve = r.stdout.splitlines()[-1]
    kwargs = json.loads(next(x for x in r.stdout.splitlines() if x.startswith("NC95_VLLM_LLM_KWARGS=")).split("=", 1)[1])
    assert (f" --allowed-media-domains {V.NO_HOST} " in serve) is ours and ("media-domains" in serve) is ours
    assert kwargs.get("allowed_media_domains") == ([V.NO_HOST] if ours else None)
    assert ("no web addresses" in r.stdout) is ours
    assert "VLLM_MEDIA_URL_ALLOW_REDIRECTS=0\n" in r.stdout and f"VLLM_MEDIA_CONNECTOR={V.CONNECTOR}\n" in r.stdout


def test_the_callers_settings_of_vllm_stay():
    out = launch("cpu", VLLM_MEDIA_URL_ALLOW_REDIRECTS="1", VLLM_MEDIA_CONNECTOR="http").stdout
    assert "VLLM_MEDIA_URL_ALLOW_REDIRECTS=1\n" in out and "VLLM_MEDIA_CONNECTOR=http\n" in out


def test_vllm_takes_the_last_of_two_lists_of_hosts():
    """the caller's comes after the launcher's, should a spelling not be noticed (an abbreviation, for one)"""
    code = ("from vllm.engine.arg_utils import EngineArgs; from vllm.utils.argparse_utils import FlexibleArgumentParser as P; "
            "a = EngineArgs.add_cli_args(P()).parse_args(['--allowed-media-domains', 'none.invalid', '--allowed-media-dom', 'a', 'b']); "
            "print('HOSTS', a.allowed_media_domains)")
    r = launch("cpu", "offline", "-c", code)
    assert "HOSTS ['a', 'b']" in r.stdout, (r.stdout + r.stderr)[-2000:]


def test_no_address_is_followed():
    c = cases("cpu", "urls")
    for way in ("sync", "async"):
        assert c[f"data {way}"]["code"] == 200, c[f"data {way}"]
        for name in ("http", "https", "capitals", "space", "tool", "assistant", "system", "developer", "named by the client"):
            x = c[f"{name} {way}"]
            assert x["code"] == 400 and x["seen"] == [] and "data: URL" in x["text"] and "--allowed-media-domains HOST" in x["text"], x
        for name in ("file", "named, file"):
            assert c[f"{name} {way}"]["code"] == 400 and "read files" in c[f"{name} {way}"]["text"], c[f"{name} {way}"]
        # the listener does see who comes (twice: vLLM, then mistral_common for the number of tokens), and a redirect isn't followed
        assert c[f"named host {way}"]["code"] == 200 and c[f"named host {way}"]["seen"] == ["connection", "/a.png"] * 2
        assert c[f"redirect {way}"]["code"] == 400 and c[f"redirect {way}"]["seen"] == ["connection", "/away"]
        assert c[f"other host {way}"]["code"] == 400 and c[f"other host {way}"]["seen"] == []


def test_another_value_stops_the_launch():
    r = launch("gpu")
    assert r.returncode == 2 and "auto, cuda, cpu or off" in r.stderr


def test_the_server_follows_no_address_without_images():
    """The server renders with the async calls, and vLLM refuses pictures there before it loads any. Its sync calls (LLM in
    a script of one's own) load first and refuse then; that is vLLM's, and with images off the launcher changes nothing."""
    c = {k: x for k, x in cases("off", "urls").items() if k.endswith(" async")}
    assert len(c) > 10
    for name, x in c.items():
        assert x["code"] == 400 and x["seen"] == [], (name, x)


def cases(setting, *args):
    r = launch(setting, "offline", str(NC95 / "tests" / "images_vllm_check.py"), *args)
    assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
    return {c["name"]: c for c in (json.loads(ln.split("CASE ", 1)[1]) for ln in r.stdout.splitlines() if "CASE " in ln)}


def test_a_launch_never_takes_the_other_ones_facts():
    """vLLM stores whether a class is multimodal on disk: text after images, images after text, each with its own"""
    for setting in ("cpu", "off", "cpu", "off"):
        assert cases(setting, "config")["config"]["multimodal"] is (setting != "off"), setting


def test_vllms_own_input_side():
    c = cases("cpu")
    assert c["config"]["multimodal"] and c["config"]["whole_images"]
    assert c["limit"]["images"] == 32 == V.IMAGE_LIMIT
    assert c["text"]["places"] == [] and c["text"]["own"] == 0
    assert c["one"]["places"] == [18 * 23] and c["one"]["left"] == 0 and c["one"]["own"] == 18 * 23
    assert c["same"]["numbers"] == c["one"]["numbers"]
    assert c["largest and two"]["places"] == [55 * 55, 55]
    assert c["uuid a"]["numbers"] != c["uuid b"]["numbers"], "two pictures with one client-given name"
    assert len(set(c["four"]["numbers"])) == 4
    assert all(c[n]["exact"] is True for n in ("one", "same", "largest and two", "uuid a", "uuid b", "four")), "pixels changed"
    assert len(set(c["32"]["numbers"])) == 32 and "32 image" in c["33"]["text"]
    for name, word in (("nan", "finite"), ("ids", "[IMG]")):
        assert c[name]["refused"] == "VLLMValidationError" and word in c[name]["text"], c[name]


def test_without_images_vllm_and_the_guard_refuse_them():
    c = cases("off")
    assert c["text"]["own"] == 0 and "refused" in c["one"] and "refused" in c["ids"]
