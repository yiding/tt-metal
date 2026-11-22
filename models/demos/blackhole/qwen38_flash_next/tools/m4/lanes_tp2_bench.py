# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""M4 W14a: B=2 batched decode lanes (MTP off) on the server's TP2 / TP1 chain: the per-lane token gate against
separate 1-row runs (greedy and seeded sampled), the aggregate decode rate against time-sliced batch 1, and the DRAM
/ residency report. Lab note: ``2026-11-22 - q38fn lanes tp2``.

The chain is the server's (``qwen38_chain_build``: chunked + streamed prefill, segmented decode traces, the device
sampler, MTP off) opened with ``tools/qwen38_chain_lanes.Qwen38ChainLanes(2)``: two flat per-lane caches of the full
context. For each pair of prompts (A, B):

1. per prompt X: a reset and its prefill plus ``n_X`` tokens (1 + the 0-3 that align its position with A's residue),
   the chain's generic state evicted into a host slot (``import``); the 1-row greedy reference: the same prompt again
   (the prompt-end snapshot restores it, no second prefill) for ``n_X + steps`` tokens. Then a seeded sampled request
   for ``n_X`` tokens (a second slot) and the 1-row sampled reference: a fresh request of the same seed for
   ``n_X + steps``;
2. the lanes, greedy: both greedy images into lanes 0 / 1, ``steps`` batched steps; lane u's tokens vs X_u's reference
   tokens past its first ``n_X``; then sampled the same way (lane u continues its request's uniform stream);
3. timing (ABBA): 1-row greedy decode of A and B (``timing_steps`` each), the lanes twice, the 1-row pair again.

usage: run.sh 2 OUT m4.lanes_tp2_bench --context 262144 --prompts prompts-262k.json \\
          --pair "code-2k@head=16@tail=1000,docs-2k@head=16@tail=1000" --pair ... [--steps 48] [--timing-steps 64]
A prompt spec is a label of the prompts file, optionally ``@head=H@tail=T`` (the first H and the last T tokens).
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
    print(json.dumps({"t": round(time.time(), 3), "since": round(time.monotonic() - T0, 1), "event": event, **kw},
                     default=str), flush=True)  # fmt: skip


def prompt_of(spec: str, prompts: dict[str, list[int]]) -> list[int]:
    label, *options = spec.split("@")
    ids = list(prompts[label])
    head = tail = None
    for option in options:
        key, value = option.split("=")
        if key == "head":
            head = int(value)
        elif key == "tail":
            tail = int(value)
        else:
            raise SystemExit(f"unknown prompt option {option!r}")
    if head is not None or tail is not None:
        ids = ids[: head or 0] + (ids[-tail:] if tail else [])
    return ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs="?", default="device")
    parser.add_argument("--out", required=True)
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--pair", action="append", required=True)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--timing-steps", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--lanes", type=int, default=2)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import ttnn

    from models.demos.blackhole.qwen38_flash_next.chat import Qwen38OfficialChatTemplate
    from models.demos.blackhole.qwen38_flash_next.tools import hardware_profiles, runtime_admission
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_sampling as sampling_step
    from models.demos.blackhole.qwen38_flash_next.tools.m4.m4_chain_bench import memory_view
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chain_build import (
        Qwen38ChainConfig, build_chain, cache_layout, chain_plan, check_chain, open_chain_mesh, prepare_chain_cpu)
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chain_lanes import Qwen38ChainLanes
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatSession, resolve_route
    from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE
    from models.demos.blackhole.qwen38_flash_next.ttnn.sampling import Qwen38SamplingParameters

    prompt_set = json.loads(Path(args.prompts).read_text())
    prompts = {p["label"]: p["prompt_token_ids"] for p in prompt_set["prompts"]}
    pairs = [[prompt_of(spec, prompts) for spec in pair.split(",")] for pair in args.pair]
    for pair, spec in zip(pairs, args.pair):
        if len(pair) != args.lanes:
            raise SystemExit(f"pair {spec!r} names {len(pair)} prompts for {args.lanes} lanes")
        if max(len(p) for p in pair) + 4 + max(args.steps, args.timing_steps) > args.context:
            raise SystemExit(f"pair {spec!r} does not fit the {args.context} context")

    profile_name = f"p150-x2-tp{TP_SIZE}"
    config = Qwen38ChainConfig(
        checkpoint=CHECKPOINT,
        **cache_layout(CACHE_ROOT, f"c{args.context}-{profile_name}"),
        tp=TP_SIZE, allocated_context=args.context, prefill_mode="chunked", sampling=True,
        device_sampler=True, mtp=None, verify_locks=False)  # fmt: skip
    plan = chain_plan(config)
    profile, _ = resolve_route(hardware_profiles.resolve_hardware_profile(profile_name))
    identity = runtime_admission.checkout_identity()
    phases: dict[str, float] = {}

    def marker(phase: str) -> None:
        phases[phase] = round(time.monotonic() - T0, 1)
        log("phase", phase=phase)

    report: dict[str, Any] = {
        "tp": TP_SIZE, "context": args.context, "lanes": args.lanes, "steps": args.steps,
        "timing_steps": args.timing_steps, "pairs_spec": args.pair, "lanes_as_decode": qsa_module.LANES_AS_DECODE,
        "env": {k: v for k, v in os.environ.items() if k.startswith(("QWEN38_", "TT_METAL_PINNED", "OMP_"))},
        "load_at_start": os.getloadavg(), "phases": phases, "pairs": [],
    }  # fmt: skip

    def save() -> None:
        (out / "bench.json").write_text(json.dumps(report, indent=1, default=str))

    def params(seed: int) -> Any:
        return Qwen38SamplingParameters(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=0.0, seed=seed)

    template = Qwen38OfficialChatTemplate(CHECKPOINT)
    prepared = prepare_chain_cpu(config, physical_ids=profile.route, identity=identity, marker=marker)
    mesh, _topology = open_chain_mesh(plan, profile, marker=marker)
    report["memory_after_mesh_open"] = memory_view(mesh)
    lanes = Qwen38ChainLanes(args.lanes, host_slots=2 * args.lanes)
    chain = None
    try:
        chain = build_chain(plan, prepared, mesh, marker=marker, lanes=lanes)
        session = Qwen38ChatSession(chain, template, prefill_mode="chunked")
        check_chain(plan, chain, session)
        report["startup_seconds"] = round(time.monotonic() - T0, 1)
        residency = chain.expert_residency or {}
        report["residency"] = residency
        report["resident_expert_layers"] = len(residency.get("resident", []))
        report["memory_after_open"] = memory_view(mesh)
        report["lanes_open"] = {
            "dram": lanes.dram, "timing": lanes.timing, "trace_dram_bytes_per_bank": lanes.trace_dram_bytes_per_bank,
            "layout": lanes.layout, "chain_decode_trace_dram_bytes_per_bank": chain.decode_trace_dram_bytes_per_bank,
        }  # fmt: skip
        log("ready", startup_seconds=report["startup_seconds"], resident=report["resident_expert_layers"],
            lanes=report["lanes_open"])  # fmt: skip
        save()
        steps = args.steps

        def lane_run(records, slots, count: int) -> tuple[list[list[int]], float]:
            for lane, (record, slot) in enumerate(zip(records, slots)):
                lanes.reimport(lane, slot, replace(record, produced=[], emitted=set(record.emitted)))
            lanes.begin()
            ttnn.synchronize_device(mesh)
            started = time.perf_counter()
            for _ in range(count):
                lanes.step()
            seconds = time.perf_counter() - started
            return [list(record.produced) for record in lanes.records], seconds

        for index, (pair, spec) in enumerate(zip(pairs, args.pair)):
            entry: dict[str, Any] = {"spec": spec, "prompt_tokens": [len(p) for p in pair], "load": os.getloadavg()}
            residue = len(pair[0]) % 4
            extra = [1 + ((residue - len(p)) % 4) for p in pair]  # n_X: P_X = len(X) + n_X - 1 = residue mod 4
            entry["n"] = extra
            greedy_records, sampled_records, refs_g, refs_s, r1 = [], [], [], [], []
            for lane, (prompt, n) in enumerate(zip(pair, extra)):
                session.reset()
                started = time.perf_counter()
                first = session.complete(prompt, n, stop_ids=())
                prefill_s = time.perf_counter() - started
                moved = lanes.import_from_chain(lane, session, slot=lane)
                greedy_records.append(lanes.records[lane])
                ref = session.complete(prompt, n + steps, stop_ids=())
                if list(ref.token_ids[:n]) != list(first.token_ids):
                    raise RuntimeError(f"pair {spec}: lane {lane}'s import prefix differs from its reference's")
                refs_g.append(list(ref.token_ids[n:]))
                seed = args.seed + 101 * index + lane
                request = sampling_step.Qwen38SamplingRequest(params(seed))
                first_s = session.complete(prompt, n, stop_ids=(), sampling=request)
                lanes.import_from_chain(
                    lane, session, slot=args.lanes + lane, request=request,
                    policy=session.sampling.device_policy_of(request), prompt_tokens=len(prompt))  # fmt: skip
                sampled_records.append(lanes.records[lane])
                ref_s = session.complete(
                    prompt, n + steps, stop_ids=(), sampling=sampling_step.Qwen38SamplingRequest(params(seed)))
                if list(ref_s.token_ids[:n]) != list(first_s.token_ids):
                    raise RuntimeError(f"pair {spec}: lane {lane}'s sampled prefix differs from its reference's")
                refs_s.append(list(ref_s.token_ids[n:]))
                # timing A: the 1-row greedy decode while this prompt's snapshot is fresh
                timing_a = session.complete(prompt, n + args.timing_steps, stop_ids=()).tokens_per_second
                r1.append({"timing_a_tps": timing_a, "prefill_s": round(prefill_s, 2), "move": moved, "position": greedy_records[-1].position,
                           "greedy_tps": ref.tokens_per_second, "sampled_tps": ref_s.tokens_per_second})  # fmt: skip
                log("imported", pair=spec, lane=lane, **r1[-1])
            entry["one_row"] = r1
            results = {}
            for mode, records, refs, slots in (
                ("greedy", greedy_records, refs_g, list(range(args.lanes))),
                ("sampled", sampled_records, refs_s, [args.lanes + lane for lane in range(args.lanes)]),
            ):
                produced, seconds = lane_run(records, slots, steps)
                lanes_result = []
                for lane, (got, want) in enumerate(zip(produced, refs)):
                    first_diff = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), None)
                    lanes_result.append({"equal": got == want, "first_diff": first_diff, "tokens": len(got),
                                         "got_head": got[:8], "want_head": want[:8]})  # fmt: skip
                results[mode] = {"lanes": lanes_result, "seconds": round(seconds, 3),
                                 "aggregate_tps": round(args.lanes * steps / seconds, 3)}  # fmt: skip
                log("gate", pair=spec, mode=mode, **results[mode])
                save()
            entry["gate"] = results
            # ABBA timing: 1-row A and B, the lanes twice, the 1-row pair again (greedy)
            timing: dict[str, Any] = {"load": os.getloadavg()}

            def one_row() -> list[float | None]:
                """The 1-row greedy rates again; a prompt past 64k other than the last imported one (whose prompt-end
                snapshot the session still holds) is skipped: its re-prefill costs minutes."""

                rates = []
                for lane, (prompt, n) in enumerate(zip(pair, extra)):
                    if len(prompt) > 65536 and lane != len(pair) - 1:
                        rates.append(None)
                        continue
                    completion = session.complete(prompt, n + args.timing_steps, stop_ids=())
                    rates.append(completion.tokens_per_second)
                return rates

            timing["one_row_a"] = [entry_r1["timing_a_tps"] for entry_r1 in r1]
            timing["lanes_b1"] = lane_run(greedy_records, list(range(args.lanes)), args.timing_steps)[1]
            timing["lanes_b2"] = lane_run(greedy_records, list(range(args.lanes)), args.timing_steps)[1]
            timing["one_row_a2"] = one_row()
            timing["load_end"] = os.getloadavg()
            per_conv = [
                sum(r for r in rates if r is not None) / sum(r is not None for r in rates)
                for rates in zip(timing["one_row_a"], timing["one_row_a2"])
            ]
            time_sliced = len(per_conv) / sum(1 / rate for rate in per_conv)  # one token per conversation in turn
            lane_tps = args.lanes * args.timing_steps / ((timing["lanes_b1"] + timing["lanes_b2"]) / 2)
            timing.update(one_row_tps=per_conv, time_sliced_tps=round(time_sliced, 3), lanes_tps=round(lane_tps, 3),
                          speedup=round(lane_tps / time_sliced, 3))  # fmt: skip
            entry["timing"] = timing
            log("timing", pair=spec, **timing)
            report["pairs"].append(entry)
            save()
        report["memory_at_end"] = memory_view(mesh)
    except BaseException:
        import traceback

        report["error"] = traceback.format_exc()
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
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
