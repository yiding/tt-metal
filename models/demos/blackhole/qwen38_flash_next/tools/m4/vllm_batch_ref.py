# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""M4 W15: the chain-side references of the vLLM batch gates (lab note ``2026-11-22 - q38fn vllm batch``).

For each pair (A, B) of a spec file (``{"pairs": [{"name", "a": {"label", "ids", "seed"}, "b": {...}}]}``), on the
server's TP2 chain opened with ``Qwen38ChainLanes(2)`` (as ``m4.lanes_tp2_bench``, whose procedure this follows):

* the 1-row references: greedy and seeded sampled (T 0.7, top-p 0.8, top-k 20, the request's seed), ``ref_tokens``
  tokens each (``Qwen38ChatSession.complete``);
* the chain's B=2 lane run (W14a's ``Qwen38ChainLanes``: both requests imported at a shared residue after ``n_X``
  single-stream tokens, then ``lane_steps`` batched steps), greedy and sampled.

Writes OUT/refs.json: per request the 1-row tokens and the lane tokens (the lane's token k is the request's token
``n_X + k``).

usage: run.sh 2 OUT m4.vllm_batch_ref --spec spec.json [--ref-tokens 96] [--lane-steps 48]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

T0 = time.monotonic()
CHECKPOINT = Path("/data/models/Qwen3.8-Flash-Next")
CACHE_ROOT = Path("/data/models/qwen38-cache")


def log(event: str, **kw: Any) -> None:
    print(json.dumps({"since": round(time.monotonic() - T0, 1), "event": event, **kw}, default=str), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs="?", default="device")
    parser.add_argument("--out", required=True)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--ref-tokens", type=int, default=96)
    parser.add_argument("--lane-steps", type=int, default=48)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import ttnn

    from models.demos.blackhole.qwen38_flash_next.tools import hardware_profiles, runtime_admission
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_sampling as sampling_step
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chain_build import (
        Qwen38ChainConfig, build_chain, cache_layout, chain_plan, check_chain, open_chain_mesh, prepare_chain_cpu)
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chain_lanes import Qwen38ChainLanes
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatSession, resolve_route
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE
    from models.demos.blackhole.qwen38_flash_next.ttnn.sampling import Qwen38SamplingParameters

    spec = json.loads(Path(args.spec).read_text())
    profile_name = f"p150-x2-tp{TP_SIZE}"
    config = Qwen38ChainConfig(
        checkpoint=CHECKPOINT,
        **cache_layout(CACHE_ROOT, f"c{args.context}-{profile_name}"),
        tp=TP_SIZE, allocated_context=args.context, prefill_mode="chunked", sampling=True,
        device_sampler=True, mtp=None, verify_locks=False)  # fmt: skip
    plan = chain_plan(config)
    profile, _ = resolve_route(hardware_profiles.resolve_hardware_profile(profile_name))
    identity = runtime_admission.checkout_identity()
    report: dict[str, Any] = {"load_at_start": os.getloadavg(), "pairs": []}

    def save() -> None:
        (out / "refs.json").write_text(json.dumps(report, indent=1, default=str))

    def params(seed: int) -> Any:
        return Qwen38SamplingParameters(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=0.0, seed=seed)

    prepared = prepare_chain_cpu(config, physical_ids=profile.route, identity=identity, marker=lambda p: log(p))
    mesh, _ = open_chain_mesh(plan, profile, marker=lambda p: log(p))
    lanes = Qwen38ChainLanes(2, host_slots=4)
    chain = None
    try:
        chain = build_chain(plan, prepared, mesh, marker=lambda p: log(p), lanes=lanes)
        session = Qwen38ChatSession(chain, None, prefill_mode="chunked")
        check_chain(plan, chain, session)
        report["resident_expert_layers"] = len((chain.expert_residency or {}).get("resident", []))
        log("ready", resident=report["resident_expert_layers"])

        def lane_run(records, slots, count):
            for lane, (record, slot) in enumerate(zip(records, slots)):
                lanes.reimport(lane, slot, replace(record, produced=[], emitted=set(record.emitted)))
            lanes.begin()
            for _ in range(count):
                lanes.step()
            return [list(record.produced) for record in lanes.records]

        for pair in spec["pairs"]:
            requests = [pair["a"], pair["b"]]
            residue = len(requests[0]["ids"]) % 4
            extra = [1 + ((residue - len(r["ids"])) % 4) for r in requests]
            entry: dict[str, Any] = {"name": pair["name"], "n": extra, "load": os.getloadavg(), "requests": []}
            greedy_records, sampled_records = [], []
            for lane, (request_spec, n) in enumerate(zip(requests, extra)):
                ids = list(request_spec["ids"])
                session.reset()
                started = time.perf_counter()
                first = session.complete(ids, n, stop_ids=())
                prefill_s = time.perf_counter() - started
                lanes.import_from_chain(lane, session, slot=lane)
                greedy_records.append(lanes.records[lane])
                ref = session.complete(ids, args.ref_tokens, stop_ids=())
                if list(ref.token_ids[:n]) != list(first.token_ids):
                    raise RuntimeError(f"{pair['name']} lane {lane}: the import prefix differs from the reference")
                request = sampling_step.Qwen38SamplingRequest(params(int(request_spec["seed"])))
                first_s = session.complete(ids, n, stop_ids=(), sampling=request)
                lanes.import_from_chain(
                    lane, session, slot=2 + lane, request=request,
                    policy=session.sampling.device_policy_of(request), prompt_tokens=len(ids))  # fmt: skip
                sampled_records.append(lanes.records[lane])
                ref_s = session.complete(
                    ids, args.ref_tokens, stop_ids=(),
                    sampling=sampling_step.Qwen38SamplingRequest(params(int(request_spec["seed"]))))  # fmt: skip
                if list(ref_s.token_ids[:n]) != list(first_s.token_ids):
                    raise RuntimeError(f"{pair['name']} lane {lane}: the sampled import prefix differs")
                entry["requests"].append({
                    "label": request_spec["label"], "prompt_tokens": len(ids), "seed": request_spec["seed"],
                    "prefill_s": round(prefill_s, 2), "greedy_1row": list(ref.token_ids),
                    "sampled_1row": list(ref_s.token_ids), "greedy_tps": ref.tokens_per_second,
                })  # fmt: skip
                log("refs", pair=pair["name"], lane=lane, n=n)
            for mode, records, slots in (("greedy", greedy_records, [0, 1]), ("sampled", sampled_records, [2, 3])):
                produced = lane_run(records, slots, args.lane_steps)
                for lane, tokens in enumerate(produced):
                    request_entry = entry["requests"][lane]
                    request_entry[f"{mode}_lanes"] = tokens
                    want = request_entry[f"{mode}_1row"][extra[lane] : extra[lane] + len(tokens)]
                    request_entry[f"{mode}_lanes_equal_1row"] = tokens == want
                log("lanes", pair=pair["name"], mode=mode,
                    equal=[r[f"{mode}_lanes_equal_1row"] for r in entry["requests"]])  # fmt: skip
            report["pairs"].append(entry)
            save()
    except BaseException:
        import traceback

        report["error"] = traceback.format_exc()
        traceback.print_exc()
        sys.stdout.flush()
        raise
    finally:
        report["load_at_end"] = os.getloadavg()
        save()
        if chain is not None:
            chain.close()
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
