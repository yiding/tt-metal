# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""VS1 survey: decode ms/token of the hybrid chain while a host vision tower runs in another process.

Builds the server's chain (MTP off, device sampler, greedy) as ``vllm-cpu/ref_bench.py`` does, then for each case
starts ``qwen38_vision_host --loop-seconds`` (CPU or CUDA tower) in a subprocess, waits for its first timed forward,
decodes ``--tokens`` tokens and records the decode ms/token plus the tower's per-forward times during the decode.

usage (under tt-hw, QWEN38_TP=2): python -m ...tools.qwen38_vision_interference OUT.json [--tokens 384]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

CASES = [
    {"label": "baseline"},
    {"label": "cpu-448-bf16-t24", "device": "cpu", "side": 448, "threads": 24},
    {"label": "cpu-1024-bf16-t24", "device": "cpu", "side": 1024, "threads": 24},
    {"label": "cpu-1024-bf16-t12", "device": "cpu", "side": 1024, "threads": 12},
    {"label": "cpu-1024-bf16-t4", "device": "cpu", "side": 1024, "threads": 4},
    {"label": "cuda-1024-bf16", "device": "cuda:0", "side": 1024},
    {"label": "baseline-2"},
]
PROMPT_REQUESTS = "/data/q38fn-ws/validation/vllm-cpu/requests.json"
CPU_PYTHON = "/data/venvs/vllm-q38fn/bin/python"
CUDA_PYTHON = "/data/venvs/vllm-q38fn-cuda/bin/python"


def log(event, **kw):
    print(json.dumps({"t": round(time.time(), 3), "event": event, **kw}, default=str), flush=True)


def start_tower(case: dict, seconds: float) -> subprocess.Popen:
    python = CUDA_PYTHON if case["device"].startswith("cuda") else CPU_PYTHON
    command = [
        python, "-m", "models.demos.blackhole.qwen38_flash_next.tools.qwen38_vision_host",
        "--device", case["device"], "--dtype", "bf16", "--sizes", str(case["side"]),
        "--loop-seconds", str(seconds),
    ]
    if case.get("threads"):
        command += ["--threads", str(case["threads"])]
    env = dict(os.environ)
    env.pop("OMP_NUM_THREADS", None)  # the tower sets its own intra-op threads
    return subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--tokens", type=int, default=384)
    parser.add_argument("--cases", nargs="*", default=[])
    args = parser.parse_args()
    t0 = time.monotonic()

    from models.demos.blackhole.qwen38_flash_next.tools import hardware_profiles, runtime_admission
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chain_build import (
        Qwen38ChainConfig, build_chain, cache_layout, chain_plan, check_chain, open_chain_mesh, prepare_chain_cpu)
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatSession, resolve_route
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE

    profile_name = f"p150-x2-tp{TP_SIZE}"
    config = Qwen38ChainConfig(
        checkpoint=Path("/data/models/Qwen3.8-Flash-Next"),
        **cache_layout(Path("/data/models/qwen38-cache"), f"c32768-{profile_name}"),
        tp=TP_SIZE, allocated_context=32768, prefill_mode="chunked", sampling=True, device_sampler=True,
        mtp=None, verify_locks=False)
    plan = chain_plan(config)
    profile, _ = resolve_route(hardware_profiles.resolve_hardware_profile(profile_name))
    prepared = prepare_chain_cpu(config, physical_ids=profile.route, identity=runtime_admission.checkout_identity(),
                                 marker=lambda phase: log("phase", phase=phase))
    mesh, _ = open_chain_mesh(plan, profile, marker=lambda phase: log("phase", phase=phase))
    prompt = json.loads(Path(PROMPT_REQUESTS).read_text())[0]["prompt_token_ids"]
    report = {"tp": TP_SIZE, "tokens": args.tokens, "load_at_start": os.getloadavg(), "cases": []}
    chain = None
    try:
        chain = build_chain(plan, prepared, mesh, marker=lambda phase: log("phase", phase=phase))
        session = Qwen38ChatSession(chain, None, prefill_mode="chunked")
        check_chain(plan, chain, session)
        report["startup_seconds"] = round(time.monotonic() - t0, 1)
        log("ready", startup_seconds=report["startup_seconds"])
        session.complete(list(prompt), 32, stop_ids=())  # warm
        cases = [case for case in CASES if not args.cases or case["label"] in args.cases]
        for case in cases:
            tower, samples = None, []
            if "device" in case:
                tower = start_tower(case, seconds=args.tokens * 0.045 + 8)
                first = tower.stdout.readline()  # the first timed forward: weights loaded, warm
                log("tower_ready", case=case["label"], first=first.strip())
            load = os.getloadavg()
            started = time.time()
            completion = session.complete(list(prompt), args.tokens, stop_ids=())
            ended = time.time()
            if tower is not None:
                for line in tower.stdout:
                    if line.startswith("{"):
                        sample = json.loads(line).get("loop")
                        if sample and started <= sample[0] - sample[1] and sample[0] <= ended:
                            samples.append(sample[1])
                tower.wait()
            entry = {
                **case,
                "ms_per_token": round(1000 / completion.tokens_per_second, 3),
                "decode_s": round(completion.decode_seconds, 3),
                "ttft_s": round(completion.ttft_seconds, 4),
                "tower_forwards_inside": len(samples),
                "tower_median_s": round(sorted(samples)[len(samples) // 2], 4) if samples else None,
                "tower_samples_s": samples,
                "load": load,
                "tokens_head": list(completion.token_ids[:8]),
            }
            report["cases"].append(entry)
            log("case", **{k: v for k, v in entry.items() if k != "tower_samples_s"})
        report["load_at_end"] = os.getloadavg()
    finally:
        Path(args.out).write_text(json.dumps(report, indent=1))
        if chain is not None:
            chain.close()
        import ttnn

        ttnn.close_mesh_device(mesh)
        if TP_SIZE > 1:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    sys.exit(main())
