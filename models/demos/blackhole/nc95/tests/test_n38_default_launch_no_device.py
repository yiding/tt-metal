# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N38 default launch (user 12-25: default): nc95_vllm_serve.sh's defaults are the
target set-up (paged pool 524,288 rows, 4 streams, expert cache K128 x 14 layers on 24 CPU threads, resident traces in
192 MB, chunked prefill, the pool-minus-reserve length); every value stays overridable; NC95_KV_PAGED=0 is the way back
to the earlier set-up (one stream, all experts resident, per-lane caches), byte for byte; the host memory preflight
(tools/nc95_vllm_core.host_memory). The model's own defaults stay off (tests, benches and references)."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from models.demos.blackhole.nc95.tools import nc95_vllm_core as core

SERVE = Path(__file__).resolve().parents[1] / "tools" / "nc95_vllm_serve.sh"
CHECKPOINT = os.environ.get("NC95_CHECKPOINT", "/data/models/NemoChonk-Nano-95B-A7B-Preview")
VENV = os.environ.get("NC95_VLLM_VENV", "/data/venvs/vllm-q38fn")
OWNED = ("NC95_EXPERT_CACHE", "NC95_EXPERT_CACHE_STREAM", "NC95_EXPERT_CACHE_CPU_THREADS", "NC95_EXPERT_CACHE_LAYERS",
         "NC95_EXPERT_CACHE_RESIDENT", "NC95_KV_PAGED", "NC95_KV_POOL_TOKENS", "NC95_TRACE_RESIDENT", "NC95_TRACE_MB",
         "NC95_VLLM_PREFIX_CACHE", "NC95_VLLM_PREFIX_BUDGET_GB", "NC95_VLLM_MAX_MODEL_LEN", "NC95_VLLM_MTP",
         "TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES")
# the explicit target set-up as the soak and the target runs launched it (validation/nc95-n38/soak/q_soak4.sh SENV)
TARGET = {"NC95_KV_PAGED": "1", "NC95_KV_POOL_TOKENS": "524288", "NC95_TRACE_RESIDENT": "1", "NC95_EXPERT_CACHE": "on",
          "NC95_EXPERT_CACHE_CPU_THREADS": "24"}
# what the launcher's header says fits with bf8 experts
BF8_FITS = {"NC95_KV_POOL_TOKENS": "131072", "NC95_EXPERT_CACHE": "71", "NC95_EXPERT_CACHE_LAYERS": "21", "NC95_VLLM_PREFIX_BUDGET_GB": "8"}
# the launcher's serve line without the pool before S3b (test_n54_serve_limits_no_device.SERVE_NOPOOL), VIEW for the view; since
# then only --max-num-batched-tokens came to it: the same number that the plugin raises vLLM's 2048 to
SERVE_NOPOOL = (
    "serve: vllm serve VIEW --config-format hf --tokenizer VIEW --tokenizer-mode mistral --max-model-len N_LEN "
    "--max-num-seqs N_SEQS --no-enable-prefix-caching --speculative-config "
    r"\{\"method\":\ \"mtp\"\,\ \"num_speculative_tokens\":\ 2\} --max-num-batched-tokens N_LEN --generation-config auto --reasoning-parser mistral "
    "--tool-call-parser mistral --enable-auto-tool-choice --host 127.0.0.1 --additional-config "
    r"\{\"tt\":\ \{\"l1_small_size\":\ 24576\,\ \"trace_region_size\":\ 67108864\,\ \"sample_on_device_mode\":\ "
    r"\"all\"\,\ \"worker_l1_size\":\ 1394752\}\}")


def _need_env():
    if not Path(CHECKPOINT).is_dir() or not Path(VENV, "activate-q38fn.sh").is_file():
        pytest.skip("the launcher needs the checkpoint and the vLLM venv")


def _base(extra: dict | None = None) -> dict:
    return {k: v for k, v in os.environ.items() if k not in OWNED} | (extra or {})


def _env_mode(extra: dict | None = None, *args: str):
    _need_env()
    p = subprocess.run(["bash", str(SERVE), "env", *args], env=_base(extra), capture_output=True, text=True,
                       timeout=180)
    assert p.returncode == 0, p.stderr[-2000:]
    lines = p.stdout.splitlines()
    envs = dict(x.split("=", 1) for x in lines[2:] if "=" in x and not x.startswith("serve:"))
    tt = json.loads(envs["NC95_VLLM_LLM_KWARGS"])["additional_config"]["tt"]
    return {"summary": lines[0], "mem": lines[1], "env": envs, "tt": tt,
            "serve": next(x for x in lines if x.startswith("serve:"))}


def _arg(line: str, flag: str) -> str:
    return re.search(re.escape(flag) + r" (\S+)", line).group(1)


def test_the_default_launch_is_the_target_set_up():
    d = _env_mode()
    e, tt, line = d["env"], d["tt"], d["serve"]
    assert e["NC95_KV_PAGED"] == "1" and e["NC95_KV_POOL_TOKENS"] == "524288" and e["NC95_TRACE_RESIDENT"] == "1"
    assert e["NC95_EXPERT_CACHE"] == "on" and e["NC95_EXPERT_CACHE_CPU_THREADS"] == "24"
    from models.demos.blackhole.nc95.tt import expert_cache as EC
    from models.demos.blackhole.nc95.tt import stream as ST

    cfg = EC.config_from_env({"NC95_EXPERT_CACHE": e["NC95_EXPERT_CACHE"]})
    assert cfg.slots == 128 and len(cfg.cached) == 14 and cfg.stream  # 50 %: K128 of 256 home experts per card
    assert int(e["TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES"]) == ST.pinned_cache_bytes(14)
    assert tt["trace_region_size"] == 192 << 20 and tt["num_command_queues"] == 2
    assert tt["decode_interleave_prefill_steps"] == tt["decode_interleave_decode_steps"] == 1
    assert _arg(line, "--max-num-seqs") == "4" and _arg(line, "--max-model-len") == "262080"
    assert core.default_max_model_len(524_288, 4, 2) == 262_080  # the pool less 4 reserves, capped at one stream
    assert "--enable-chunked-prefill" in line and _arg(line, "--long-prefill-token-threshold") == "8192"
    assert "max_num_seqs 4" in d["summary"] and "paged KV pool of 524288 rows" in d["summary"]
    assert "expert cache: 2 command queues" in d["summary"] and "CPU MoE 24 threads" in d["summary"]
    assert d["mem"].startswith(("ok host memory: need 110.9 GB", "short host memory: need 110.9 GB")) and "images 17.2 GB" in d["mem"]
    assert e["NC95_VLLM_VISION_DEVICE"] == "auto" and "images on" in d["summary"]  # user, 30 Dec: images on by default


def test_the_default_launch_equals_the_explicit_target_launch():
    """the soak's explicit settings and the bare launch give the same serve line, LLM kwargs and model settings"""
    a, b = _env_mode(), _env_mode(TARGET, "--max-num-seqs", "4")
    assert a["serve"] == b["serve"] and a["tt"] == b["tt"] and a["summary"] == b["summary"]
    keys = set(TARGET) | {"TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES", "NC95_VLLM_LLM_KWARGS", "NC95_VLLM_PREFIX_CACHE"}
    assert {k: a["env"].get(k) for k in keys} == {k: b["env"].get(k) for k in keys}


@pytest.mark.parametrize("seqs,n", [(1, 262080), (2, 131008)])
def test_the_way_back_is_the_earlier_launch_with_a_step_of_one_context(seqs, n):
    """NC95_KV_PAGED=0 (images off here: they came later): one stream by default, the expert cache off (unset), no pool size, no CPU threads; the serve
    line is the launcher's before S3b at 1 and 2 streams, and --max-num-batched-tokens"""
    d = _env_mode({"NC95_KV_PAGED": "0", "NC95_VLLM_VISION_DEVICE": "off"}, *(("--max-num-seqs", "2") if seqs == 2 else ()))
    view = _arg(d["serve"], "vllm serve")
    want = SERVE_NOPOOL.replace("VIEW", view).replace("N_LEN", str(n)).replace("N_SEQS", str(seqs))
    assert d["serve"] == want
    for k in ("NC95_EXPERT_CACHE", "NC95_EXPERT_CACHE_CPU_THREADS", "NC95_KV_POOL_TOKENS", "NC95_TRACE_RESIDENT",
              "TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES"):
        assert k not in d["env"], k
    assert "expert cache:" not in d["summary"] and "KV caches per lane" in d["summary"]
    assert d["mem"].startswith(("ok host memory: need 42.9 GB (prefix store 34.4 GB, process 8.6 GB)",
                                "short host memory: need 42.9 GB"))


def test_the_way_back_still_takes_the_cache_alone():
    d = _env_mode({"NC95_KV_PAGED": "0", "NC95_EXPERT_CACHE": "on"})
    assert _arg(d["serve"], "--max-num-seqs") == "1" and d["tt"]["num_command_queues"] == 2
    assert "--enable-chunked-prefill" not in d["serve"] and d["env"]["NC95_EXPERT_CACHE_CPU_THREADS"] == "24"


@pytest.mark.parametrize("extra,args,check", [
    ({"NC95_KV_POOL_TOKENS": "262144"}, (),
     lambda d: _arg(d["serve"], "--max-model-len") == str(core.default_max_model_len(262_144, 4, 2))),
    ({}, ("--max-num-seqs", "2"), lambda d: _arg(d["serve"], "--max-num-seqs") == "2"),
    ({}, ("--max-num-seqs", "1"), lambda d: _arg(d["serve"], "--max-num-seqs") == "1"),
    ({}, ("--max-model-len", "131072"), lambda d: _arg(d["serve"], "--max-model-len") == "131072"),
    ({"NC95_VLLM_MAX_MODEL_LEN": "200000"}, (), lambda d: _arg(d["serve"], "--max-model-len") == "200000"),
    ({"NC95_EXPERT_CACHE": "off"}, (),
     lambda d: "num_command_queues" not in d["tt"] and "NC95_EXPERT_CACHE_CPU_THREADS" not in d["env"]
     and "TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES" not in d["env"]),
    ({"NC95_EXPERT_CACHE": "85"}, (), lambda d: d["env"]["NC95_EXPERT_CACHE"] == "85" and d["tt"]["num_command_queues"] == 2),
    ({"NC95_EXPERT_CACHE_CPU_THREADS": "12"}, (),
     lambda d: d["env"]["NC95_EXPERT_CACHE_CPU_THREADS"] == "12" and "CPU MoE 12 threads" in d["summary"]),
    ({"NC95_TRACE_MB": "128"}, (), lambda d: d["tt"]["trace_region_size"] == 128 << 20),
    ({"TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES": "30000000000"}, (),
     lambda d: d["env"]["TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES"] == "30000000000"),
    ({"NC95_VLLM_PREFIX_BUDGET_GB": "8"}, (), lambda d: "prefix store 8.6 GB" in d["mem"]),
    ({"NC95_VLLM_PREFIX_CACHE": "0"}, (), lambda d: "prefix store" not in d["mem"]),
    ({"NC95_VLLM_MTP": "0"}, (),
     lambda d: _arg(d["serve"], "--max-num-seqs") == "1" and "--speculative-config" not in d["serve"]),
], ids=["pool", "seqs2", "seqs1", "len-arg", "len-env", "cache-off", "cache-k85", "threads", "trace", "pinned",
        "budget", "prefix-off", "mtp-off"])
def test_every_default_is_overridable(extra, args, check):
    d = _env_mode(extra, *args)
    assert check(d), (extra, args, d["summary"], d["mem"])


def test_mtp_off_with_more_than_one_stream_stays_refused():
    _need_env()
    p = subprocess.run(["bash", str(SERVE), "env", "--max-num-seqs", "2"], env=_base({"NC95_VLLM_MTP": "0"}),
                       capture_output=True, text=True, timeout=180)
    assert p.returncode == 2 and "runs the MTP lanes (NC95_VLLM_MTP=1)" in p.stderr


def test_bad_pool_switch_is_refused():
    _need_env()
    p = subprocess.run(["bash", str(SERVE), "env"], env=_base({"NC95_KV_PAGED": "yes"}), capture_output=True,
                       text=True, timeout=180)
    assert p.returncode == 2 and "NC95_KV_PAGED must be 0 or 1" in p.stderr


def _offline(extra: dict, tmp_path):
    """offline mode with a script that prints its LLM kwargs (no device work): the preflight runs before it"""
    _need_env()
    script = tmp_path / "show.py"
    script.write_text("import os\nprint('KW', os.environ['NC95_VLLM_LLM_KWARGS'])\n")
    return subprocess.run(["bash", str(SERVE), "offline", str(script)], env=_base(extra), capture_output=True,
                          text=True, timeout=180)


def test_offline_defaults_to_one_stream_on_the_target_set_up(tmp_path):
    p = _offline({}, tmp_path)
    assert p.returncode == 0, p.stderr[-2000:]
    kw = json.loads(p.stdout.split("KW ", 1)[1])
    assert kw["max_num_seqs"] == 1 and kw["enable_chunked_prefill"] and kw["additional_config"]["tt"]["num_command_queues"] == 2
    assert "max_num_seqs 1," in p.stderr and "host memory: need 110.9 GB" in p.stderr


def test_a_launch_short_of_host_memory_stops_before_it_runs(tmp_path):
    p = _offline({"NC95_VLLM_PREFIX_BUDGET_GB": "100000"}, tmp_path)  # a 100,000 GiB store cannot fit
    assert p.returncode == 2 and "KW" not in p.stdout
    assert "not enough free host memory for this launch: host memory: need" in p.stderr
    assert "NC95_VLLM_PREFIX_BUDGET_GB" in p.stderr and "NC95_KV_PAGED=0" in p.stderr
    d = _env_mode({"NC95_VLLM_PREFIX_BUDGET_GB": "100000"})  # env mode reports it and runs nothing
    assert d["mem"].startswith("short host memory: need")


# ------------------------------------------------------------------------------------- the preflight's numbers
def _meminfo(tmp_path, avail_kib: int) -> str:
    f = tmp_path / "meminfo"
    f.write_text(f"MemTotal:       263000000 kB\nMemFree:         1000000 kB\nMemAvailable:   {avail_kib} kB\n")
    return str(f)


def test_host_memory_parts_at_the_target_set_up(tmp_path):
    from models.demos.blackhole.nc95.tt import stream as ST

    env = {"NC95_EXPERT_CACHE": "on", "QWEN38_TP": "2"}
    h = core.host_memory(env, _meminfo(tmp_path, 200_000_000))
    img = ST.host_bytes_for(14, 2)
    assert img == 25_367_150_592
    assert h["parts"] == {"expert_images": img, "expert_page_cache": img, "prefix_store": 32 << 30,
                          "process": 8 << 30}
    assert h["need"] == 2 * img + (40 << 30) == 93_683_974_144 and h["available"] == 200_000_000 * 1024 and h["ok"]
    assert core.host_memory_line(h) == ("host memory: need 93.7 GB (expert images 25.4 GB, expert page cache 25.4 GB, "
                                        "prefix store 34.4 GB, process 8.6 GB), available 204.8 GB (MemAvailable)")
    short = core.host_memory(env, _meminfo(tmp_path, h["need"] // 1024 - 1))
    assert not short["ok"]


@pytest.mark.parametrize("env,parts", [
    ({}, {"prefix_store": 32 << 30, "process": 8 << 30}),
    ({"NC95_VLLM_PREFIX_CACHE": "0"}, {"process": 8 << 30}),
    ({"NC95_VLLM_PREFIX_CACHE": "strict", "NC95_VLLM_PREFIX_BUDGET_GB": "4"}, {"prefix_store": 4 << 30, "process": 8 << 30}),
    ({"NC95_EXPERT_CACHE": "on", "NC95_EXPERT_CACHE_STREAM": "0", "NC95_VLLM_PREFIX_CACHE": "0"}, {"process": 8 << 30}),
])
def test_host_memory_parts_follow_the_settings(tmp_path, env, parts):
    assert core.host_memory(env, _meminfo(tmp_path, 1 << 30))["parts"] == parts


def test_host_memory_layers_follow_the_cache_setting(tmp_path):
    from models.demos.blackhole.nc95.tt import stream as ST

    h = core.host_memory({"NC95_EXPERT_CACHE": "on", "NC95_EXPERT_CACHE_LAYERS": "6"}, _meminfo(tmp_path, 1 << 30))
    assert h["parts"]["expert_images"] == ST.host_bytes_for(6, 2)


def test_the_format_of_the_experts():
    """NC95_EXPERT_FORMAT: bf4 by default; bf8 changes the host memory and the pinned limit; anything else is refused by name"""
    fmt, pin = "NC95_EXPERT_FORMAT", "TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES"
    clean = {k: v for k, v in _base().items() if k != fmt}
    _need_env()
    for value in ("bf6", "BF8", "8"):
        p = subprocess.run(["bash", str(SERVE), "env"], env=clean | {fmt: value}, capture_output=True, text=True, timeout=180)
        assert p.returncode == 2 and f"{fmt} must be bf4 or bf8, got '{value}'" in p.stderr
    from models.demos.blackhole.nc95.tt import stream as ST

    a, b = _env_mode({fmt: ""}), _env_mode({fmt: "bf8"} | BF8_FITS)
    assert a["env"][fmt] == "bf4" and "trunk experts bf4" in a["summary"] and "trunk experts bf8" in b["summary"]
    assert int(a["env"][pin]) == ST.pinned_cache_bytes(14) and int(b["env"][pin]) == ST.pinned_cache_bytes(21, bits=8)
    assert "expert images 25.4 GB" in a["mem"] and "expert images 71.9 GB" in b["mem"]
    assert b["tt"]["trace_region_size"] == 192 << 20 and _arg(b["serve"], "--max-num-seqs") == "4"
