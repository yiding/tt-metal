# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Hybrid (TP1 / TP2, CPU-offloaded routed experts) end-to-end validation against the CPU oracle.

Three subcommands:

``oracle``  (CPU only, no device; ``QWEN38_TP`` unset or 4): the TP4-shaped ``tt/model.py`` oracle (dummy physical
            ids) over one acceptance prompt: the fp32 logits of every prompt position (teacher forced), then
            ``--steps`` greedy tokens with each step's top-5 and top-2 margin. Its routed experts are the exact BF4
            values computed by the CPU BF4 kernel (``cpu.Qwen38CpuMoE`` over the BF4 group cache; ~1e-6 of the
            ``bfp4_round`` oracle, T5), so the oracle does not page the 360 GB checkpoint's experts in.
``device``  (hardware, ``QWEN38_TP`` = 1 or 2): the chat chain as the server opens it (eager decode, CPU offload,
            eager chunked prefill), then: teacher-forced full logits over the prompt, greedy continuations (teacher-forced
            and chunked prefill), a sampled request, prefill timings at given lengths, the decode time split and the
            acceptance replay. Writes ``device.json`` (+ ``device-logits.pt``).
``compare`` the two: per-position logits PCC and top-1 agreement, first greedy divergence and the oracle's margin there.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch

PACKAGE = "models.demos.blackhole.qwen38_flash_next"
CHECKPOINT = Path(os.environ.get("QWEN38_CHECKPOINT", "/data/models/Qwen3.8-Flash-Next"))
CACHE_ROOT = Path(os.environ.get("QWEN38_CACHE_ROOT", "/data/models/qwen38-cache"))
ACCEPTANCE = Path(__file__).resolve().parent / "acceptance" / "greedy-prompts.jsonl"


def _log(event: str, **values: Any) -> None:
    print(json.dumps({"t": round(time.time(), 3), "event": event, **values}, default=str), flush=True)


def acceptance_record(name: str) -> dict[str, Any]:
    for line in ACCEPTANCE.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["prompt"] == name:
            return record
    raise SystemExit(f"no acceptance record {name!r} in {ACCEPTANCE}")


def group_cache_root() -> Path:
    from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import BF4GroupCacheIdentity, Qwen38BF4GroupCache

    return Qwen38BF4GroupCache(CACHE_ROOT / "caches", BF4GroupCacheIdentity.for_ring(8)).root


# ---------------------------------------------------------------- oracle (CPU)


def run_oracle(args: argparse.Namespace) -> None:
    if os.environ.get("QWEN38_TP", "4") != "4":
        raise SystemExit("the oracle is TP4-shaped: run it with QWEN38_TP unset or 4")
    from models.demos.blackhole.qwen38_flash_next.cpu import Qwen38CpuMoE
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_reference_corpus import OracleRunner
    from models.demos.blackhole.qwen38_flash_next.tt import moe as tt_moe

    torch.set_num_threads(args.threads)
    record = acceptance_record(args.prompt)
    prompt = [int(token) for token in record["prompt_token_ids"]]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cpu = Qwen38CpuMoE(group_cache_root(), layers=range(48), threads=args.cpu_threads)
    original_routed = tt_moe.Qwen38MoE._routed

    def routed(self, flat, routing, *, owner=None):
        if owner is not None or not self.weights.prefix.startswith("model.language_model.layers."):
            return original_routed(self, flat, routing, owner=owner)
        layer = int(self.weights.prefix.split(".")[3])
        out_rows = []
        for start in range(0, flat.shape[0], 32):
            out_rows.append(
                cpu.routed(
                    layer,
                    flat[start : start + 32].contiguous(),
                    routing.indices[start : start + 32].contiguous(),
                    routing.scores[start : start + 32].to(torch.float32).contiguous(),
                )
            )
        return torch.cat(out_rows).to(flat.dtype)

    tt_moe.Qwen38MoE._routed = routed
    runner = OracleRunner(CHECKPOINT, experts="bf16", rss_limit_gib=200.0, kv="bf16")
    _log("oracle_start", prompt=args.prompt, prompt_tokens=len(prompt), steps=args.steps)
    started = time.monotonic()
    with torch.no_grad():
        hidden, state = runner.forward(torch.tensor([prompt], dtype=torch.long), None)
        prompt_logits = runner.logits(hidden)  # [prompt, V] fp32
    _log("oracle_prompt_done", seconds=round(time.monotonic() - started, 1))
    torch.save(prompt_logits.to(torch.float32), out / "oracle-prompt-logits.pt")
    steps = []
    logits = prompt_logits[-1]
    generated: list[int] = []
    step_logits = []  # logits after each generated token (positions len(prompt) .. ), fp16
    for step in range(args.steps):
        top = torch.topk(logits, 5)
        token = int(top.indices[0])
        steps.append(
            {
                "step": step,
                "token": token,
                "top5_ids": top.indices.tolist(),
                "top5_logits": [round(float(v), 5) for v in top.values],
                "margin": float(top.values[0] - top.values[1]),
            }
        )
        generated.append(token)
        step_started = time.monotonic()
        with torch.no_grad():
            hidden, state = runner.forward(torch.tensor([[token]], dtype=torch.long), state)
            logits = runner.logits(hidden)[-1]
        step_logits.append(logits.to(torch.float16))
        _log("oracle_step", step=step, token=token, margin=round(steps[-1]["margin"], 4),
             seconds=round(time.monotonic() - step_started, 2))
        (out / "oracle.json").write_text(
            json.dumps(
                {
                    "prompt": args.prompt,
                    "prompt_token_ids": prompt,
                    "record_generated_token_ids": record["generated_token_ids"],
                    "generated_token_ids": generated,
                    "steps": steps,
                    "oracle": runner.description | {"routed_experts": "cpu.Qwen38CpuMoE (exact BF4 values, fp32)"},
                    "seconds": round(time.monotonic() - started, 1),
                },
                indent=1,
            )
        )
    torch.save(torch.stack(step_logits), out / "oracle-step-logits.pt")
    _log("oracle_done", seconds=round(time.monotonic() - started, 1))


# ---------------------------------------------------------------- device (hardware)


class _HostTimers:
    """Wall time the host spends blocked in the device reads and writes of an eager decode (``ttnn.to_torch`` of the
    offloaded layers' readbacks, the event syncs) while active; restored on exit."""

    NAMES = ("to_torch", "event_synchronize", "copy_host_to_device_tensor")

    def __init__(self) -> None:
        import ttnn

        self.ttnn = ttnn
        self.ns = {name: 0 for name in self.NAMES}
        self.calls = {name: 0 for name in self.NAMES}
        self.originals: dict[str, Any] = {}

    def __enter__(self):
        for name in self.NAMES:
            original = getattr(self.ttnn, name)
            self.originals[name] = original

            def timed(*args, _original=original, _name=name, **kwargs):
                started = time.perf_counter_ns()
                try:
                    return _original(*args, **kwargs)
                finally:
                    self.ns[_name] += time.perf_counter_ns() - started
                    self.calls[_name] += 1

            setattr(self.ttnn, name, timed)
        return self

    def __exit__(self, *exc) -> None:
        for name, original in self.originals.items():
            setattr(self.ttnn, name, original)

    def summary(self, tokens: int) -> dict[str, Any]:
        return {name: {"ms_per_token": self.ns[name] / 1e6 / tokens, "calls_per_token": self.calls[name] / tokens}
                for name in self.NAMES}


def run_device(args: argparse.Namespace) -> None:
    import ttnn
    from models.demos.blackhole.qwen38_flash_next.chat import Qwen38OfficialChatTemplate
    from models.demos.blackhole.qwen38_flash_next.tools import hardware_profiles, runtime_admission
    from models.demos.blackhole.qwen38_flash_next.tools.live_decode_construction import prepare_live_decode
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_server import (
        load_acceptance_records,
        replay_acceptance,
        slab_records_admitted,
    )
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import (
        Qwen38ChatSession,
        construct_chain,
        hybrid_slab_rows,
        streamed_prefill_wanted,
        open_partition_b_mesh,
        resolve_route,
    )
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_sampling import Qwen38SamplingRequest
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE
    from models.demos.blackhole.qwen38_flash_next.ttnn.sampling import Qwen38SamplingParameters

    if TP_SIZE == 4:
        raise SystemExit("the device validation runs the hybrid TP1 / TP2 chain: set QWEN38_TP=1 or 2")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"tp": TP_SIZE, "env": {k: v for k, v in os.environ.items() if k.startswith("QWEN38_")}}

    def save() -> None:
        (out / "device.json").write_text(json.dumps(report, indent=1, default=str))

    def marker(phase: str) -> None:
        _log("phase", phase=phase)

    started = time.monotonic()
    profile_name = f"p150-x2-tp{TP_SIZE}"
    profile, _ = resolve_route(hardware_profiles.resolve_hardware_profile(profile_name))
    identity = runtime_admission.checkout_identity()
    label = f"c{args.allocated_context}-{profile_name}"
    caches = CACHE_ROOT / "caches" / label
    for path in (caches / "components", caches / "model-io", CACHE_ROOT / "caches" / "bf4-experts"):
        path.mkdir(parents=True, exist_ok=True)
    prepared = prepare_live_decode(
        checkpoint_root=CHECKPOINT,
        component_cache_root=caches / "components",
        routed_bf4_scratch_root=CACHE_ROOT / "caches" / "bf4-experts",
        model_io_cache_root=caches / "model-io",
        tt_metal_sha=identity["tt_metal_sha"],
        runtime_extension=Path(identity["extension"]),
        runtime_sha256=identity["extension_sha256"],
        allocated_context=args.allocated_context,
        physical_ids=profile.route,
        marker=marker,
    )
    template = Qwen38OfficialChatTemplate(CHECKPOINT)
    streamed = args.streamed and streamed_prefill_wanted()
    mesh, topology = open_partition_b_mesh(marker, profile, command_queues=2 if streamed else 1)
    report["topology"] = {k: topology[k] for k in ("canonical_logical_route", "canonical_device_node_route", "fabric_config")}
    chain = None
    streaming_slots: list = []
    try:
        open_started = time.monotonic()
        chain = construct_chain(
            prepared,
            mesh,
            marker=marker,
            chunked_prefill=True,
            sampling=True,
            long_chunks=args.long_chunks or streamed,
            # the server's TP1 / TP2 form: the streamed prefill with its slab forms (QWEN38_HYBRID_SLAB_ROWS)
            slab_rows=(hybrid_slab_rows() or None) if streamed else None,
            streamed_prefill_cq=1 if streamed else None,
        )
        report["startup"] = {
            "construct_and_open_seconds": round(time.monotonic() - open_started, 1),
            "chain_open_seconds": round(chain.open_seconds, 1),
            "since_process_start_seconds": round(time.monotonic() - started, 1),
        }
        report["residency"] = chain.expert_residency
        _log("chain_open", **report["startup"])
        save()
        session = Qwen38ChatSession(chain, template, prefill_mode="chunked")
        experts = chain.construction.builder.expert_streamer
        if args.allocate_streaming_slots:
            # what the streamed prefill will hold: two slot sets of one layer's groups per device, in the reserve
            from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import allocate_expert_slots
            from models.demos.blackhole.qwen38_flash_next.ttnn.hybrid import dram_free_bytes_per_device

            streaming_slots = [
                allocate_expert_slots(
                    mesh, chain.construction.builder.mesh_contract, experts=experts.cache.shard_experts
                )
                for _ in range(2)
            ]
            free, _banks, contiguous = dram_free_bytes_per_device(mesh)
            report["streaming_slots_allocated"] = {"free_bytes_per_device": free, "largest_contiguous_per_bank": contiguous}
            _log("streaming_slots_allocated", **report["streaming_slots_allocated"])
        record = acceptance_record(args.prompt)
        prompt = [int(token) for token in record["prompt_token_ids"]]

        if "teacher" in args.phases:
            tf_started = time.monotonic()
            # the prompt, then the record's greedy continuation (the oracle's own for the json record)
            forced = prompt + [int(t) for t in record["generated_token_ids"][: args.teacher_continuation]]
            # --teacher-from-prompt-end: the prompt prefilled (chunked: streamed past 512 rows), then the last prompt
            # token and the continuation teacher-forced with full logits
            first = len(prompt) - 1 if args.teacher_from_prompt_end else 0
            rows = session.teacher_force(
                forced,
                positions=list(range(first, len(forced))),
                prefill_mode="chunked" if args.teacher_from_prompt_end else "teacher_forced",
                full_logits=True,
            )
            torch.save({position: logits.to(torch.float16) for position, logits in rows.full_logits.items()},
                       out / "device-logits.pt")
            report["teacher_forced"] = {
                "positions": len(rows.full_logits),
                "seconds": round(time.monotonic() - tf_started, 1),
                "argmax": {position: token for position, (token, _row) in rows.rows.items()},
            }
            _log("teacher_forced_done", seconds=report["teacher_forced"]["seconds"])
            save()

        def greedy(name: str, mode: str, steps: int) -> None:
            session.reset()
            if experts.routed is not None:
                experts.routed.counters.reset()
            with _HostTimers() as timers:
                completion = session.complete(prompt, steps, stop_ids=(), prefill_mode=mode)
            tokens = max(1, len(completion.token_ids) - 1)
            entry = {
                "prefill_mode": completion.prefill_mode,
                "generated_token_ids": completion.token_ids,
                "prefill_seconds": completion.prefill_seconds,
                "ttft_seconds": completion.ttft_seconds,
                "decode_seconds": completion.decode_seconds,
                "tokens_per_second": completion.tokens_per_second,
                "ms_per_token": None if not completion.tokens_per_second else 1000 / completion.tokens_per_second,
            }
            if experts.routed is not None:
                entry["cpu_moe"] = experts.routed.counters.snapshot()
            entry["host_blocked"] = timers.summary(len(completion.token_ids) + len(prompt))
            report.setdefault("greedy", {})[name] = entry
            _log("greedy_done", name=name, ms_per_token=entry["ms_per_token"], prefill_s=completion.prefill_seconds)
            save()

        if "greedy" in args.phases:
            greedy("teacher_forced_prefill", "teacher_forced", args.steps)
            greedy("chunked_prefill", "chunked", args.steps)

        if "split" in args.phases:
            # The decode time split on a pure decode stretch: the prompt prefilled first (chunked), then N tokens.
            session.reset()
            first = session.complete(prompt, 1, stop_ids=(), prefill_mode="chunked")
            if experts.routed is not None:
                experts.routed.counters.reset()
            steps = args.split_steps
            with _HostTimers() as timers:
                decode_started = time.perf_counter_ns()
                completion = session.complete(prompt + first.token_ids, steps, stop_ids=())
                wall = (time.perf_counter_ns() - decode_started) / 1e6
            tokens = len(completion.token_ids)
            split = {
                "tokens": tokens,
                "wall_ms_per_token": wall / tokens,
                "decode_ms_per_token": 1000 / completion.tokens_per_second if completion.tokens_per_second else None,
                "host_blocked": timers.summary(tokens),
            }
            if experts.routed is not None:
                counters = experts.routed.counters
                split["cpu_moe_ms_per_token"] = counters.ns / 1e6 / tokens
                split["cpu_moe_calls_per_token"] = counters.calls / tokens
            report["decode_split"] = split
            _log("decode_split", **{k: v for k, v in split.items() if k != "host_blocked"})
            save()
            if args.profile_steps:
                # Where the eager step's host time goes: cProfile over a few more tokens.
                import cProfile
                import io
                import pstats

                profiler = cProfile.Profile()
                profiler.enable()
                completion = session.complete(
                    prompt + first.token_ids + completion.token_ids, args.profile_steps, stop_ids=()
                )
                profiler.disable()
                stream = io.StringIO()
                stats = pstats.Stats(profiler, stream=stream)
                stats.sort_stats("tottime").print_stats(40)
                stats.sort_stats("cumulative").print_stats(60)
                (out / "decode-profile.txt").write_text(stream.getvalue())
                stats.dump_stats(str(out / "decode-profile.pstats"))

        if "sampled" in args.phases:
            session.reset()
            request = Qwen38SamplingRequest(
                Qwen38SamplingParameters(temperature=0.7, top_p=0.95, top_k=20, presence_penalty=0.0, seed=1234)
            )
            completion = session.complete(prompt, 48, sampling=request)
            report["sampled"] = {
                "token_ids": completion.token_ids,
                "text": template.tokenizer.decode(completion.token_ids),
                "finish_reason": completion.finish_reason,
                "tokens_per_second": completion.tokens_per_second,
                "fallbacks": request.clocks.fallbacks,
            }
            _log("sampled_done", text=report["sampled"]["text"][:200])
            save()

        if "prefill" in args.phases:
            document = acceptance_record("document")["prompt_token_ids"]
            for length in args.prefill_lengths:
                tokens = (document * (length // len(document) + 1))[:length]
                session.reset()
                if experts.routed is not None:
                    experts.routed.counters.reset()
                completion = session.complete(tokens, 2, stop_ids=(), prefill_mode="chunked")
                entry = {
                    "prompt_tokens": length,
                    "prefill_seconds": completion.prefill_seconds,
                    "tokens_per_second": length / completion.prefill_seconds,
                    "chunks": completion.prefill_chunks,
                    "long_chunks": completion.prefill_long_chunks,
                    "forced": completion.prefill_forced_tokens,
                }
                if experts.routed is not None:
                    entry["cpu_moe"] = experts.routed.counters.snapshot()
                report.setdefault("prefill", []).append(entry)
                _log("prefill_done", **{k: v for k, v in entry.items()})
                save()

        if "acceptance" in args.phases:
            records = slab_records_admitted(load_acceptance_records(ACCEPTANCE), slab_rows=None)
            if args.acceptance_prompts:
                records = [r for r in records if r["prompt"] in args.acceptance_prompts]
            report["acceptance"] = replay_acceptance(session, records, require_gate=False)
            _log("acceptance_done", gate=report["acceptance"].get("gate"))
            save()
        if "devtime" in args.phases:
            report["device_time"] = device_time_probe(chain, experts)
            _log("device_time", **report["device_time"])
            save()
    finally:
        for w01, w2 in streaming_slots:
            for tensor in w01 + w2:
                ttnn.deallocate(tensor)
        if chain is not None:
            try:
                chain.close()
            except BaseException as error:  # noqa: BLE001
                _log("chain_close_failed", error=repr(error))
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
        report["total_seconds"] = round(time.monotonic() - started, 1)
        save()


def device_time_probe(chain, experts, replays: int = 10) -> dict[str, Any]:
    """Device time of the decode body without host dispatch: trace the HEAD (embedding + layer 0) and HEAD + the
    position derivation + layers 1..N-1 over the leading run of resident layers (no host I/O inside), replay each
    and time the replays. Run last: the replays move the device state and the host's GDN ring bookkeeping (the next
    request's reset restores both)."""

    import ttnn
    from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module
    from models.demos.blackhole.qwen38_flash_next.ttnn.model import PLE_CHECKPOINT_LAYER

    model, state, prepared, mesh = chain.built_target.model, chain.state, chain.prepared, chain.mesh
    resident = list(experts.plan.resident)
    upto = 0
    while upto < len(model.layers) and upto in resident:
        upto += 1

    def body(layers: int):
        head = model.forward_decode_generic_head(prepared, state)
        if layers == 1:
            return [head.residual]
        index_row = state.position.index_row()
        rope_index_row = state.position.rope_index_row(index_row)
        rope_block_start_row = state.position.rope_block_start_index_row(index_row)
        rope = model.rope_table.rows(rope_index_row, rope_block_start_row)
        for tensor in (index_row, rope_index_row, rope_block_start_row):
            ttnn.deallocate(tensor)
        qsa_position = qsa_module.derive_qsa_position_inputs(state.position.scalar, model.qsa_position_constants)
        residual = head.residual
        for index in range(1, layers):
            residual = model.layers[index].forward_decode_generic(
                residual,
                state.layers[index],
                prepared_ple=prepared.ple if index == PLE_CHECKPOINT_LAYER else None,
                rope=rope,
                qsa_position=qsa_position,
            )
        return [residual, rope, qsa_position]

    def timed(layers: int) -> float:
        ttnn.synchronize_device(mesh)
        trace_id = ttnn.begin_trace_capture(mesh, cq_id=0)
        outputs = body(layers)
        ttnn.end_trace_capture(mesh, trace_id, cq_id=0)
        for _ in range(2):
            ttnn.execute_trace(mesh, trace_id, cq_id=0, blocking=True)
        started = time.perf_counter_ns()
        for _ in range(replays):
            ttnn.execute_trace(mesh, trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        elapsed = (time.perf_counter_ns() - started) / 1e6 / replays
        ttnn.release_trace(mesh, trace_id)
        for output in outputs:
            if hasattr(output, "deallocate") and not isinstance(output, ttnn.Tensor):
                output.deallocate()
            else:
                ttnn.deallocate(output)
        return elapsed

    head_ms = timed(1)
    run_ms = timed(upto) if upto > 1 else head_ms
    qsa_in_run = sum(1 for index in range(upto) if index % 4 == 3)
    return {
        "head_ms": head_ms,
        "resident_run_layers": upto,
        "resident_run_ms": run_ms,
        "per_layer_ms": (run_ms - head_ms) / max(1, upto - 1),
        "qsa_layers_in_run": qsa_in_run,
        "note": "trace replays of the eager bodies (composed chains, fused kernels off); embedding in head_ms",
    }


# ---------------------------------------------------------------- compare


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.double().flatten() - a.double().mean()
    b = b.double().flatten() - b.double().mean()
    return float((a @ b) / (a.norm() * b.norm()))


def run_compare(args: argparse.Namespace) -> dict[str, Any]:
    oracle_dir, device_dir = Path(args.oracle), Path(args.device)
    oracle = json.loads((oracle_dir / "oracle.json").read_text())
    device = json.loads((device_dir / "device.json").read_text())
    report: dict[str, Any] = {"tp": device.get("tp"), "prompt": oracle["prompt"]}
    logits_path = device_dir / "device-logits.pt"
    if logits_path.exists():
        oracle_logits = torch.load(oracle_dir / "oracle-prompt-logits.pt")
        if (oracle_dir / "oracle-step-logits.pt").exists():
            oracle_logits = torch.cat([oracle_logits, torch.load(oracle_dir / "oracle-step-logits.pt").float()])
        device_logits = torch.load(logits_path)
        rows = []
        for position, row in sorted(device_logits.items()):
            reference = oracle_logits[position]
            actual = row.to(torch.float32)[: reference.shape[0]]
            rows.append(
                {
                    "position": position,
                    "pcc": pcc(actual, reference),
                    "top1_agree": int(actual.argmax()) == int(reference.argmax()),
                    "oracle_top1": int(reference.argmax()),
                    "device_top1": int(actual.argmax()),
                    "oracle_margin": float(torch.topk(reference, 2).values.diff().abs()),
                }
            )
        report["teacher_forced"] = {
            "positions": len(rows),
            "pcc_min": min(row["pcc"] for row in rows),
            "pcc_mean": sum(row["pcc"] for row in rows) / len(rows),
            "top1_agreement": sum(row["top1_agree"] for row in rows) / len(rows),
            "disagreements": [row for row in rows if not row["top1_agree"]],
        }
    margins = [step["margin"] for step in oracle["steps"]]
    for name, stream in device.get("greedy", {}).items():
        ids = stream["generated_token_ids"]
        reference = oracle["generated_token_ids"]
        compared = min(len(ids), len(reference))
        divergence = next((i for i in range(compared) if ids[i] != reference[i]), None)
        entry: dict[str, Any] = {"compared": compared, "first_divergence": divergence}
        if divergence is not None:
            step = oracle["steps"][divergence]
            entry["oracle_top2_margin_at_divergence"] = step["margin"]
            entry["oracle_top5_at_divergence"] = list(zip(step["top5_ids"], step["top5_logits"]))
            entry["device_token_at_divergence"] = ids[divergence]
            entry["device_token_oracle_rank"] = (
                step["top5_ids"].index(ids[divergence]) if ids[divergence] in step["top5_ids"] else None
            )
        record = oracle["record_generated_token_ids"]
        entry["record_first_divergence"] = next(
            (i for i in range(min(len(ids), len(record))) if ids[i] != record[i]), None
        )
        report.setdefault("greedy", {})[name] = entry
    record = oracle["record_generated_token_ids"]
    report["oracle_vs_record_first_divergence"] = next(
        (i for i in range(min(len(record), len(oracle["generated_token_ids"])))
         if record[i] != oracle["generated_token_ids"][i]),
        None,
    )
    report["oracle_min_margin_first_64"] = min(margins[:64]) if margins else None
    print(json.dumps(report, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))
    return report


def run_acceptance_margins(args: argparse.Namespace) -> dict[str, Any]:
    """Per acceptance record: the device stream's first divergence from the record and from the oracle's own greedy
    stream (``<oracle root>/oracle-<prompt>``), and the oracle's top-2 margin where the device leaves it."""

    device = json.loads((Path(args.device) / "device.json").read_text())
    rows = []
    for result in device["acceptance"]["prompts"]:
        name = result["prompt"]
        row: dict[str, Any] = {
            "prompt": name,
            "compared": result["compared_tokens"],
            "vs_record": result["divergence_index"],
        }
        oracle_path = Path(args.oracle_root) / f"oracle-{name}" / "oracle.json"
        if oracle_path.exists():
            oracle = json.loads(oracle_path.read_text())
            ids, reference = result["device_token_ids"], oracle["generated_token_ids"]
            compared = min(len(ids), len(reference))
            divergence = next((i for i in range(compared) if ids[i] != reference[i]), None)
            row["vs_oracle"] = divergence
            row["oracle_vs_record"] = next(
                (i for i in range(min(len(reference), len(oracle["record_generated_token_ids"])))
                 if reference[i] != oracle["record_generated_token_ids"][i]),
                None,
            )
            if divergence is not None:
                step = oracle["steps"][divergence]
                row["oracle_margin_at_divergence"] = round(step["margin"], 4)
                row["device_token_oracle_rank"] = (
                    step["top5_ids"].index(ids[divergence]) if ids[divergence] in step["top5_ids"] else None
                )
        rows.append(row)
    print(json.dumps(rows, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1))
    return {"rows": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    oracle = sub.add_parser("oracle")
    oracle.add_argument("--prompt", default="json")
    oracle.add_argument("--steps", type=int, default=96)
    oracle.add_argument("--out", required=True)
    oracle.add_argument("--threads", type=int, default=16, help="torch threads")
    oracle.add_argument("--cpu-threads", type=int, default=16, help="CPU BF4 kernel workers")
    device = sub.add_parser("device")
    device.add_argument("--out", required=True)
    device.add_argument("--prompt", default="json")
    device.add_argument("--steps", type=int, default=96)
    device.add_argument("--split-steps", type=int, default=64)
    device.add_argument("--teacher-continuation", type=int, default=0, help="generated tokens to teacher-force too")
    device.add_argument("--profile-steps", type=int, default=0, help="cProfile this many decode tokens after the split")
    device.add_argument("--allocated-context", type=int, default=32768)
    device.add_argument("--long-chunks", action="store_true")
    device.add_argument("--streamed", action="store_true", help="the server's chain: streamed prefill + slab forms")
    device.add_argument("--teacher-from-prompt-end", action="store_true")
    device.add_argument("--allocate-streaming-slots", action="store_true", help="hold the two streaming slot sets")
    device.add_argument("--prefill-lengths", type=int, nargs="*", default=[1024, 4096])
    device.add_argument("--acceptance-prompts", nargs="*", default=None)
    device.add_argument(
        "--phases",
        nargs="*",
        default=["teacher", "greedy", "split", "sampled", "prefill", "acceptance"],
        choices=["teacher", "greedy", "split", "sampled", "prefill", "acceptance", "devtime"],
    )
    compare = sub.add_parser("compare")
    compare.add_argument("--oracle", required=True)
    compare.add_argument("--device", required=True)
    compare.add_argument("--out", default=None)
    margins = sub.add_parser("acceptance-margins")
    margins.add_argument("--device", required=True)
    margins.add_argument("--oracle-root", required=True)
    margins.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    if args.command == "oracle":
        run_oracle(args)
    elif args.command == "device":
        run_device(args)
    elif args.command == "compare":
        run_compare(args)
    elif args.command == "acceptance-margins":
        run_acceptance_margins(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
