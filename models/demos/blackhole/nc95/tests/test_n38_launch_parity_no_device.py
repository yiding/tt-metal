# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N38 (T2, coordinator 12-25): the served open and the target tool's open must run with the same settings. T2's server
streamed on one command queue with tt-metal's 4 GiB pinned cache (the launcher passed neither; the model read a
missing queue count as 1), so every prompt pass took ~1.05 s longer than in T1.

- the launcher (nc95_vllm_serve.sh env) against tools/n38_target_run.open_settings for the target configuration, field
  by field: queues, pinned limit, trace region, L1 ring, residency, mode, pool, prefix cache, CPU threads. The one
  known difference is the prefix cache (the tool has none);
- with the cache off the launch is byte for byte what it was (no queue key, no pinned variable);
- the model refuses a streaming open with one queue or a pinned limit below the host images, and asks a mesh it did
  not open for its queue count.

    PYTHONPATH=$PWD python -m pytest models/demos/blackhole/nc95/tests/test_n38_launch_parity_no_device.py
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

SERVE = Path(__file__).resolve().parents[1] / "tools" / "nc95_vllm_serve.sh"
CHECKPOINT = os.environ.get("NC95_CHECKPOINT", "/data/models/NemoChonk-Nano-95B-A7B-Preview")
VENV = os.environ.get("NC95_VLLM_VENV", "/data/venvs/vllm-q38fn")
# the settings this comparison owns: removed from the caller's environment, then set per case
OWNED = ("NC95_EXPERT_CACHE", "NC95_EXPERT_CACHE_STREAM", "NC95_EXPERT_CACHE_CPU_THREADS", "NC95_KV_PAGED",
         "NC95_KV_POOL_TOKENS", "NC95_TRACE_RESIDENT", "NC95_TRACE_MB", "NC95_DSA_RT_WIDTH", "NC95_VLLM_PREFIX_CACHE",
         "NC95_KERNEL_CONFIG_EXTRA_KIB", "TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES")
TARGET = {"NC95_EXPERT_CACHE": "on", "NC95_KV_PAGED": "1", "NC95_KV_POOL_TOKENS": "524288", "NC95_TRACE_RESIDENT": "1",
          "NC95_DSA_RT_WIDTH": "2", "NC95_EXPERT_CACHE_CPU_THREADS": "24"}


def _env_mode(extra: dict, seqs: int):
    if not Path(CHECKPOINT).is_dir() or not Path(VENV, "activate-q38fn.sh").is_file():
        pytest.skip("the launcher's env mode needs the checkpoint and the vLLM venv")
    env = {k: v for k, v in os.environ.items() if k not in OWNED} | extra
    p = subprocess.run(["bash", str(SERVE), "env", "--max-num-seqs", str(seqs)], env=env, capture_output=True,
                       text=True, timeout=180)
    assert p.returncode == 0, p.stderr[-2000:]
    lines = p.stdout.splitlines()
    envs = dict(x.split("=", 1) for x in lines if "=" in x and not x.startswith(("serve:", "nc95 vLLM")))
    kw = json.loads(envs["NC95_VLLM_LLM_KWARGS"])
    return envs, kw["additional_config"]["tt"], next(x for x in lines if x.startswith("serve:")), lines[0]


def launcher_settings(envs: dict, tt: dict, seqs: int) -> dict:
    return {"cqs": tt.get("num_command_queues", 1),
            "pinned": int(envs.get("TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES", str(4 << 30)), 0),
            "trace_mb": tt["trace_region_size"] >> 20,
            "l1": {"worker_l1_size": tt["worker_l1_size"]} if "worker_l1_size" in tt else {},
            "resident": envs.get("NC95_TRACE_RESIDENT", "0") == "1", "rt_width": envs.get("NC95_DSA_RT_WIDTH"),
            "expert_cache": envs.get("NC95_EXPERT_CACHE"), "kv_paged": envs.get("NC95_KV_PAGED", "0") == "1",
            "pool": int(envs["NC95_KV_POOL_TOKENS"]) if "NC95_KV_POOL_TOKENS" in envs else None, "lanes": seqs,
            "prefix_cache": envs.get("NC95_VLLM_PREFIX_CACHE"), "cpu_threads": envs.get("NC95_EXPERT_CACHE_CPU_THREADS")}


def _tool_args(**kw):
    from models.demos.blackhole.nc95.tools import n38_target_run as TR

    a = SimpleNamespace(trace_mb=192, pool=TR.POOL, lanes=4)
    a.__dict__.update(kw)
    return a


@pytest.mark.parametrize("pinned", [None, "30000000000"])
def test_the_launcher_and_the_target_tool_open_the_same_way(pinned):
    from models.demos.blackhole.nc95.tools import n38_target_run as TR

    extra = dict(TARGET) | ({} if pinned is None else {"TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES": pinned})
    envs, tt, _, summary = _env_mode(extra, 4)
    served = launcher_settings(envs, tt, 4)
    tool = TR.open_settings(_tool_args(), extra)
    diff = {k for k in served if served[k] != tool[k]}
    assert diff == {"prefix_cache"}, {k: (served[k], tool[k]) for k in diff}  # the tool has no prefix cache
    assert served["cqs"] == 2 and served["trace_mb"] == 192 and served["resident"]
    from models.demos.blackhole.nc95.tt import stream as ST

    assert served["pinned"] == (int(pinned) if pinned else ST.pinned_cache_bytes(14)) >= ST.host_bytes_for(14, 2)
    assert "expert cache: 2 command queues" in summary


def test_the_pool_alone_gets_the_resident_traces_192_mb_region():
    """found 12-25: NC95_KV_PAGED=1 exported NC95_TRACE_RESIDENT=1 after the region was chosen, so a launch without an
    explicit NC95_TRACE_RESIDENT=1 recorded resident traces in 64 MB (T1 recorded 58.85 MB). Now the pool picks the
    192 MB region of resident traces; NC95_TRACE_MB still wins"""
    envs, tt, _, _ = _env_mode({"NC95_KV_PAGED": "1"}, 4)
    assert envs["NC95_TRACE_RESIDENT"] == "1" and tt["trace_region_size"] == 192 << 20
    envs, tt, _, _ = _env_mode({"NC95_KV_PAGED": "1", "NC95_TRACE_MB": "128"}, 4)
    assert tt["trace_region_size"] == 128 << 20
    _, tt, _, _ = _env_mode({"NC95_KV_PAGED": "0"}, 2)  # pool and cache off (the way back): 64 MB, as before
    assert tt["trace_region_size"] == 64 << 20


@pytest.mark.parametrize("seqs", [1, 2])
def test_with_the_cache_off_the_launch_is_unchanged(seqs):
    envs, tt, line, summary = _env_mode({"NC95_KV_PAGED": "0"}, seqs)  # the way back: pool and cache off
    assert "num_command_queues" not in tt and "num_command_queues" not in line
    assert "TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES" not in envs and "expert cache:" not in summary
    on = _env_mode({"NC95_KV_PAGED": "0", "NC95_EXPERT_CACHE": "on"}, seqs)
    q = r'\,\ \"num_command_queues\":\ 2'  # printf %q of the one added key
    assert on[2].count(q) == 1 and on[2].replace(q, "") == line  # nothing else in the serve line moves


def test_the_cache_launch_rule():
    from models.demos.blackhole.nc95.tools import nc95_vllm_core as core
    from models.demos.blackhole.nc95.tt import stream as ST

    assert core.cache_launch({}) == {"cqs": 1, "pinned": None}
    assert core.cache_launch({"NC95_EXPERT_CACHE": "on"}) == {"cqs": 2, "pinned": ST.pinned_cache_bytes(14)}
    assert core.cache_launch({"NC95_EXPERT_CACHE": "on", ST.PINNED_ENV: "5"})["pinned"] is None  # explicit wins
    assert core.cache_launch({"NC95_EXPERT_CACHE": "on", "NC95_EXPERT_CACHE_STREAM": "0"}) == {"cqs": 2, "pinned": None}


def test_a_streaming_open_refuses_one_queue_or_a_small_pinned_cache():
    from models.demos.blackhole.nc95.tt import stream as ST

    big = {ST.PINNED_ENV: str(ST.pinned_cache_bytes(14))}
    ST.require_stream_launch(2, 14, 2, big)
    with pytest.raises(ValueError, match="2 command queues.*num_command_queues"):
        ST.require_stream_launch(1, 14, 2, big)
    with pytest.raises(ValueError, match="pins 23.6 GiB.*is 4.0 GiB"):
        ST.require_stream_launch(2, 14, 2, {})  # tt-metal's default
    with pytest.raises(ValueError, match="TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES is 20.0 GiB"):
        ST.require_stream_launch(2, 14, 2, {ST.PINNED_ENV: str(20 << 30)})


def test_a_mesh_the_model_did_not_open_is_asked_for_its_queues(monkeypatch):
    """the vLLM plugin opens the mesh: no nc95_cqs; an event on cq 1 is refused by a one-queue mesh"""
    import ttnn

    from models.demos.blackhole.nc95.tt import cache_path as CP

    class Mesh:
        pass

    def record(mesh, cq_id=0):
        if cq_id >= mesh.queues:
            raise RuntimeError(f"TT_FATAL: cq_id {cq_id} is out of range")
        return ("ev", cq_id)

    monkeypatch.setattr(ttnn, "record_event", record)
    monkeypatch.setattr(ttnn, "event_synchronize", lambda ev: None)
    for q in (1, 2):
        m = Mesh()
        m.queues = q
        assert CP.mesh_cqs(m) == q and m.nc95_cqs == q
    opened = SimpleNamespace(nc95_cqs=2, queues=0)  # runtime.open_mesh's record is trusted (no probe)
    assert CP.mesh_cqs(opened) == 2


def test_the_open_logs_the_queues_and_the_stream_mode(monkeypatch):
    """T2 run 2: vLLM's abort shutdown killed the engine before the close-time "nc95 expert cache: {...}" line, so the
    queues and the stream mode are also logged at the end of the serving-open line
    ("...; nc95 expert cache open: {...}")"""
    from models.demos.blackhole.nc95.tools import nc95_vllm as NV
    from models.demos.blackhole.nc95.tt import stream as ST

    monkeypatch.setenv(ST.PINNED_ENV, "28991029248")
    cp = SimpleNamespace(mesh=SimpleNamespace(nc95_cqs=2), streamer=SimpleNamespace(cq=1, nonblocking=True))
    got = json.loads(NV.NC95DeviceBackend.expert_cache_launch(SimpleNamespace(m=SimpleNamespace(cache_path=cp))))
    assert got == {"cqs": 2, "stream": True, "upload_cq": 1, "nonblocking": True, "pinned_limit": 28991029248}
    cp.streamer = None
    got = json.loads(NV.NC95DeviceBackend.expert_cache_launch(SimpleNamespace(m=SimpleNamespace(cache_path=cp))))
    assert got["stream"] is False and got["upload_cq"] is None
    assert NV.NC95DeviceBackend.expert_cache_launch(SimpleNamespace(m=SimpleNamespace())) is None
