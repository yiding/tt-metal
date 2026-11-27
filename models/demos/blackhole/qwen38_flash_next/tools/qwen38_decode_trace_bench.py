# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Hybrid (TP1 / TP2) traced decode: correctness gates, timing breakdown, device time and a per-op device profile.

Opens the server's chain (streamed prefill + slab forms, sampling candidate row) at ``QWEN38_TP`` 1 or 2 and runs the
phases asked for (``--phases``):

* ``greedy``: the ``json`` acceptance record's prompt (chunked prefill), 96 greedy tokens vs the record's tokens;
* ``logits``: teacher-forced full logits of the record's prompt + continuation (``--teacher-steps``), saved to
  ``logits.pt`` for a bitwise comparison between a traced and an eager run (``compare``);
* ``breakdown``: a decode stretch after the prompt: wall ms / token, the replayer's host phases per token (enqueue,
  blocking readback reads, CPU routed sums, host images, writes) and the CPU MoE counters;
* ``devtime``: every residue's segments replayed back to back without servicing the cuts (stale routed sums: run last,
  the state is reset after) -> the device time of one decode step, and each segment alone (blocking);
* ``sampled``: a seeded sampled request (twice: identical); with ``--mtp`` the chain then also captures the candidate
  row and the split verify (the server's sampled MTP chain), so the other phases run on that chain;
* ``streamed``: long prompts (``--streamed-lengths``, the layer-major streamed prefill), tracked vs untracked
  (:func:`run_streamed`), logits (``--mtp``: token ids) saved to ``streamed-logits.pt``;
* ``repeat``: second-turn repeatability (:func:`run_repeat`): identical two-turn conversations after ``reset()``, the
  second turn extending the device-held prefix from an unaligned position (``--repeat-lengths``: the chunk driver
  below the streamed threshold, the streamed prefill above), must give identical tokens and bitwise logits (raises);
* ``cutoff``: the streamed cutoff's calibration sweep (:func:`run_cutoff`): per ``--cutoff-lengths`` prompt, the
  path the chain's runner takes by default, then the chunk driver (forced) and the streamed prefill (forced),
  ``--cutoff-reps`` each, timed (TTFT) and their tokens compared; prints the recommended ``QWEN38_STREAM_MIN_ROWS``;
* ``profile``: one decode step per residue under the tt-metal device profiler (needs ``TT_METAL_DEVICE_PROFILER=1
  TT_METAL_PROFILER_MID_RUN_DUMP=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1`` at process start): per-program device
  durations of the replayed segments, mapped to the ttnn op names recorded while the traces were captured.

Run under the hardware lock (``/data/q38fn-ws/validation/run-device.sh``-style environment), e.g.::

    QWEN38_TP=2 python -m models.demos.blackhole.qwen38_flash_next.tools.qwen38_decode_trace_bench device \\
        --out DIR --phases greedy breakdown devtime
    python -m ...qwen38_decode_trace_bench compare --a DIR_TRACED --b DIR_EAGER
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

CHECKPOINT = Path(os.environ.get("QWEN38_CHECKPOINT", "/data/models/Qwen3.8-Flash-Next"))
CACHE_ROOT = Path(os.environ.get("QWEN38_CACHE_ROOT", "/data/models/qwen38-cache"))
ACCEPTANCE = Path(__file__).resolve().parent / "acceptance" / "greedy-prompts.jsonl"


def _log(event: str, **values: Any) -> None:
    print(json.dumps({"t": round(time.time(), 3), "event": event, **values}, default=str), flush=True)


def acceptance_record(name: str) -> dict[str, Any]:
    for line in ACCEPTANCE.read_text().splitlines():
        record = json.loads(line)
        if record["prompt"] == name:
            return record
    raise KeyError(name)


class OpNameRecorder:
    """While active: every ttnn operation call's name with the device operation ids it consumed (the programs'
    runtime ids in the device profiler), in call order."""

    def __init__(self) -> None:
        import ttnn

        self.ttnn = ttnn
        self.entries: list[tuple[str, int, int]] = []
        self._original = None

    def __enter__(self):
        from ttnn import decorators

        cls = decorators.FastOperation
        original = cls.__call__
        recorder = self
        get_id = self.ttnn._ttnn.get_device_operation_id

        def call(operation, *args, **kwargs):
            before = get_id()
            try:
                return original(operation, *args, **kwargs)
            finally:
                recorder.entries.append((operation.python_fully_qualified_name, before, get_id(), _call_site()))

        self._original = original
        cls.__call__ = call
        return self

    def __exit__(self, *exc) -> None:
        from ttnn import decorators

        decorators.FastOperation.__call__ = self._original

    def names_by_runtime_id(self) -> dict[int, tuple[str, str]]:
        """runtime id -> (ttnn op, model call site); nested ops are recorded first, so the innermost name wins."""

        names: dict[int, tuple[str, str]] = {}
        for name, before, after, site in self.entries:
            for runtime_id in range(before, after):  # fetch-and-increment: the op used before .. after - 1
                names.setdefault(runtime_id, (name, site))
        return names


def _call_site() -> str:
    """The innermost model frame (``ttnn/<module>.py:<function>``, fused kernels as ``fused/<name>``) of the call."""

    frame = sys._getframe(2)
    while frame is not None:
        path = frame.f_code.co_filename
        marker = "qwen38_flash_next/ttnn/"
        if marker in path:
            module = path.split(marker, 1)[1].removesuffix(".py").removesuffix("/__init__")
            return f"{module}:{frame.f_code.co_name}"
        frame = frame.f_back
    return "?"


def run_device(args: argparse.Namespace) -> None:
    import ttnn
    from models.demos.blackhole.qwen38_flash_next.chat import Qwen38OfficialChatTemplate
    from models.demos.blackhole.qwen38_flash_next.tools import hardware_profiles, runtime_admission
    from models.demos.blackhole.qwen38_flash_next.tools.live_decode_construction import prepare_live_decode
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import (
        Qwen38ChatSession,
        construct_chain,
        hybrid_slab_rows,
        open_partition_b_mesh,
        resolve_route,
        streamed_prefill_wanted,
    )
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_sampling import Qwen38SamplingRequest
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE
    from models.demos.blackhole.qwen38_flash_next.ttnn.sampling import Qwen38SamplingParameters

    if TP_SIZE == 4:
        raise SystemExit("the hybrid traced decode runs at QWEN38_TP=1 or 2")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "tp": TP_SIZE,
        "env": {
            k: v for k, v in os.environ.items() if k.startswith(("QWEN38_", "TT_METAL_PROFILER", "TT_METAL_DEVICE"))
        },
        "load_before": os.getloadavg(),
    }

    def save() -> None:
        (out / "bench.json").write_text(json.dumps(report, indent=1, default=str))

    started = time.monotonic()
    profile_name = f"p150-x2-tp{TP_SIZE}"
    profile, _ = resolve_route(hardware_profiles.resolve_hardware_profile(profile_name))
    identity = runtime_admission.checkout_identity()
    caches = CACHE_ROOT / "caches" / f"c{args.allocated_context}-{profile_name}"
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
        marker=lambda phase: _log("phase", phase=phase),
    )
    template = Qwen38OfficialChatTemplate(CHECKPOINT)
    streamed = not args.no_streamed and streamed_prefill_wanted()
    mesh, _topology = open_partition_b_mesh(lambda phase: None, profile, command_queues=2 if streamed else 1)
    chain = None
    mtp_sampled = bool(args.mtp) and "sampled" in args.phases
    names = OpNameRecorder() if "profile" in args.phases else None
    try:
        open_started = time.monotonic()
        if names is not None:
            names.__enter__()
        try:
            chain = construct_chain(
                prepared,
                mesh,
                marker=lambda phase: _log("phase", phase=phase),
                chunked_prefill=True,
                # the MTP chain: greedy drafting (U6's long-prompt configuration), unless the sampled phase is asked
                # for: then the candidate row and the split verify (the server's sampled MTP chain)
                sampling=not args.mtp or mtp_sampled,
                mtp=args.mtp or None,
                mtp_sampled=mtp_sampled,
                long_chunks=True,
                slab_rows=(hybrid_slab_rows() or None) if streamed else None,
                streamed_prefill_cq=1 if streamed else None,
            )
        finally:
            if names is not None:
                names.__exit__()
        report["startup"] = {
            "chain_open_seconds": round(chain.open_seconds, 2),
            "construct_and_open_seconds": round(time.monotonic() - open_started, 1),
            "since_process_start_seconds": round(time.monotonic() - started, 1),
            "segmented": chain.segmented,
            "segment_capture_ms": chain.segment_capture_ms,
            "decode_trace_dram_bytes_per_bank": chain.decode_trace_dram_bytes_per_bank,
            "program_cache_entries": chain.program_cache_entries,
        }
        report["residency"] = chain.expert_residency
        report["chunk_pipeline"] = getattr(chain, "chunk_pipeline", None)
        _log("chain_open", **report["startup"])
        save()
        session = Qwen38ChatSession(chain, template, prefill_mode="chunked")
        experts = chain.construction.builder.expert_streamer
        replayer = chain.segment_replayer
        record = acceptance_record("json")
        prompt = [int(token) for token in record["prompt_token_ids"]]
        expected = [int(token) for token in record["generated_token_ids"]]

        if "greedy" in args.phases:
            session.reset()
            completion = session.complete(prompt, 96, stop_ids=(), prefill_mode="chunked")
            agree = 0
            for got, want in zip(completion.token_ids, expected):
                if got != want:
                    break
                agree += 1
            report["greedy"] = {
                "tokens": completion.token_ids,
                "agree_with_record": agree,
                "ms_per_token": None if not completion.tokens_per_second else 1000 / completion.tokens_per_second,
                "prefill_seconds": completion.prefill_seconds,
            }
            _log("greedy", agree=agree, ms_per_token=report["greedy"]["ms_per_token"])
            save()

        if "logits" in args.phases:
            forced = prompt + expected[: args.teacher_steps]
            rows = session.teacher_force(
                forced, positions=list(range(len(forced))), prefill_mode="teacher_forced", full_logits=True
            )
            torch.save({p: logits for p, logits in rows.full_logits.items()}, out / "logits.pt")
            report["logits"] = {
                "positions": len(rows.full_logits),
                "argmax": {position: token for position, (token, _row) in rows.rows.items()},
                "seconds": rows.seconds,
            }
            _log("logits", positions=len(rows.full_logits))
            save()

        if "prefill" in args.phases:
            # short prompts (below the streamed threshold): the pass-major chunk driver (32 / 128-row chunks), then
            # the last prompt token forced with its full logits (saved for the traced / eager comparison)
            document = [int(token) for token in acceptance_record("document")["prompt_token_ids"]]
            entries = []
            saved = {}
            server_runner = getattr(chain, "prefill_runner", None)
            forced_runner = None
            if args.chunk_force and getattr(server_runner, "streamer", None) is not None:
                # U20: lengths at or above the streamed threshold run the pass-major chunk driver too
                from models.demos.blackhole.qwen38_flash_next.ttnn.streamed_prefill import streamed_prefill_runner

                forced_runner = streamed_prefill_runner(server_runner.streamer, min_rows=1 << 30)
                forced_runner.pass_costs = server_runner.pass_costs
            for length in args.prefill_lengths:
                tokens = (document * (length // len(document) + 1))[:length]
                if forced_runner is not None:
                    chain.prefill_runner = forced_runner if length >= server_runner.min_rows else server_runner
                if experts.routed is not None:
                    experts.routed.counters.reset()
                rows = session.teacher_force(tokens, positions=[length - 1], prefill_mode="chunked", full_logits=True)
                saved[length] = rows.full_logits[length - 1]
                entry = {
                    "prompt_tokens": length,
                    "seconds": rows.seconds,
                    "tokens_per_second": length / rows.seconds if rows.seconds else None,
                    "chunks": rows.chunks,
                    "forced": rows.forced_tokens,
                    "argmax": rows.rows[length - 1][0],
                    "load": os.getloadavg(),
                }
                if experts.routed is not None:
                    entry["cpu_moe_ms"] = experts.routed.counters.ns / 1e6
                entries.append(entry)
                _log("prefill", **entry)
            if forced_runner is not None:
                chain.prefill_runner = server_runner
            torch.save(saved, out / "prefill-logits.pt")
            report["prefill"] = entries
            from models.demos.blackhole.qwen38_flash_next.tools.qwen38_prefill_driver import Qwen38ChunkPrefill

            report["chunk_driver_runs"] = dict(Qwen38ChunkPrefill.runs)
            save()

        if "streamed" in args.phases:
            report["streamed"] = run_streamed(args, session, chain, out)
            save()

        if "cutoff" in args.phases:
            report["cutoff"] = run_cutoff(args, session, chain, out)
            save()

        if "repeat" in args.phases:
            report["repeat"] = run_repeat(args, session, chain, out)
            from models.demos.blackhole.qwen38_flash_next.tools.qwen38_prefill_driver import Qwen38ChunkPrefill

            report["chunk_driver_runs"] = dict(Qwen38ChunkPrefill.runs)
            save()
            if not report["repeat"]["identical"]:
                raise AssertionError(f"second turns after reset() differ: {report['repeat']['differences']}")

        if "breakdown" in args.phases:
            session.reset()
            first = session.complete(prompt, 1, stop_ids=(), prefill_mode="chunked")
            if experts.routed is not None:
                experts.routed.counters.reset()
            if replayer is not None:
                replayer.counters.reset()
            load = os.getloadavg()
            decode_started = time.perf_counter_ns()
            completion = session.complete(prompt + first.token_ids, args.steps, stop_ids=())
            wall = (time.perf_counter_ns() - decode_started) / 1e6
            tokens = len(completion.token_ids)
            entry: dict[str, Any] = {
                "tokens": tokens,
                "load": load,
                "wall_ms_per_token": wall / tokens,
                "decode_ms_per_token": 1000 / completion.tokens_per_second if completion.tokens_per_second else None,
            }
            if experts.routed is not None:
                entry["cpu_moe_ms_per_token"] = experts.routed.counters.ns / 1e6 / tokens
                entry["cpu_moe_calls_per_token"] = experts.routed.counters.calls / tokens
            if replayer is not None:
                entry["replayer_per_token"] = replayer.counters.per(tokens)
            report["breakdown"] = entry
            _log("breakdown", **{k: v for k, v in entry.items()})
            save()

        if "sampled" in args.phases:
            texts = []
            for _ in range(2):
                session.reset()
                request = Qwen38SamplingRequest(
                    Qwen38SamplingParameters(temperature=0.7, top_p=0.95, top_k=20, presence_penalty=0.0, seed=1234)
                )
                completion = session.complete(prompt, 48, sampling=request)
                texts.append(completion.token_ids)
            report["sampled"] = {
                "token_ids": texts[0],
                "identical": texts[0] == texts[1],
                "text": template.tokenizer.decode(texts[0]),
                "fallbacks": request.clocks.fallbacks,
                "ms_per_token": None if not completion.tokens_per_second else 1000 / completion.tokens_per_second,
                "mtp": getattr(completion, "mtp", None),
            }
            _log("sampled", identical=texts[0] == texts[1], text=report["sampled"]["text"][:120])
            save()

        if "profile" in args.phases:
            report["profile"] = device_profile(chain, names, session, prompt, out)
            profile = report["profile"]
            _log(
                "profile",
                per_step_ms=profile["per_step_total"] / 1e6,
                programs_per_step=profile["programs_per_step"],
                named_fraction=profile["named_fraction"],
                top=profile["top"][:10],
            )
            save()

        if "devtime" in args.phases:
            report["devtime"] = device_time(chain, session, prompt, replays=args.replays)
            _log("devtime", **{k: v for k, v in report["devtime"].items() if k != "segments"})
            save()
    finally:
        if chain is not None:
            try:
                chain.close()
            except BaseException as error:  # noqa: BLE001
                _log("chain_close_failed", error=repr(error))
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
        report["total_seconds"] = round(time.monotonic() - started, 1)
        report["load_after"] = os.getloadavg()
        save()


def device_time(chain, session, prompt, *, replays: int) -> dict[str, Any]:
    """Each residue's segments back to back (no cut serviced: the host_routed_input keep their last sums), then each
    segment alone with a blocking replay. Leaves the state garbage: the session is reset after."""

    import ttnn

    mesh = chain.mesh
    session.reset()
    session.complete(prompt, 2, stop_ids=(), prefill_mode="chunked")  # a real position, written caches
    ttnn.synchronize_device(mesh)
    result: dict[str, Any] = {"replays": replays}
    steps = []
    for capture in chain.segment_captures:
        trace_ids = capture.trace.trace_ids
        for trace_id in trace_ids:  # one untimed pass
            ttnn._ttnn_execute_trace(mesh, trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        started = time.perf_counter_ns()
        for _ in range(replays):
            for trace_id in trace_ids:
                ttnn._ttnn_execute_trace(mesh, trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        steps.append((time.perf_counter_ns() - started) / 1e6 / replays)
    result["step_ms_per_residue"] = steps
    result["step_ms"] = sum(steps) / len(steps)
    capture = chain.segment_captures[0]
    per_segment = []
    for index, trace_id in enumerate(capture.trace.trace_ids):
        samples = []
        for _ in range(max(3, replays // 4)):
            started = time.perf_counter_ns()
            ttnn._ttnn_execute_trace(mesh, trace_id, cq_id=0, blocking=True)
            samples.append((time.perf_counter_ns() - started) / 1e6)
        cut = capture.trace.cuts[index] if index < len(capture.trace.cuts) else None
        per_segment.append(
            {
                "segment": index,
                "ends_at": None if cut is None else cut.label,
                "blocking_ms_median": sorted(samples)[len(samples) // 2],
            }
        )
    result["segments"] = per_segment
    # an empty-ish blocking replay's floor: the last segment of a step is mostly the epilogue
    session.reset()
    return result


# The profiler reports per-device program ids: (base program id << 10) | device id, the top bit set for host-fallback
# ops (tt-metal EncodePerDeviceProgramID); the base id is the device operation id the recorder sees.
PROFILER_DEVICE_ID_BITS = 10
PROFILER_OP_ID_MASK = (1 << 31) - 1
PROFILER_ANALYSIS = "DEVICE KERNEL DURATION [ns]"


def base_program_id(runtime_id: int) -> int:
    return (runtime_id & PROFILER_OP_ID_MASK) >> PROFILER_DEVICE_ID_BITS


def device_profile(chain, names: OpNameRecorder | None, session, prompt, out: Path) -> dict[str, Any]:
    """One decode step per residue (cuts serviced, so the step is real) with the device profiler read after each
    segment; per-program max-over-chips device duration mapped to the op recorded at capture."""

    import ttnn

    if os.environ.get("TT_METAL_DEVICE_PROFILER") != "1":
        raise SystemExit(
            "profile needs TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1 "
            "TT_METAL_PROFILER_CPP_POST_PROCESS=1 at process start"
        )
    mesh = chain.mesh
    session.reset()
    session.complete(prompt, 2, stop_ids=(), prefill_mode="chunked")
    ttnn.synchronize_device(mesh)
    ttnn.ReadDeviceProfiler(mesh)  # drop what the prefill left
    runtime_names = names.names_by_runtime_id() if names is not None else {}
    programs: list[dict[str, Any]] = []
    replayer = chain.segment_replayer
    for residue in range(len(chain.segment_captures)):
        capture = chain.segment_captures[residue]
        trace = capture.trace
        cursor = 0
        while cursor < trace.segments:
            # one segment, its cut serviced (a pause is the PLE row: the row stays, the step is still well formed)
            ttnn._ttnn_execute_trace(mesh, trace.trace_ids[cursor], cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            ttnn.ReadDeviceProfiler(mesh)
            for chip, entries in (ttnn.get_latest_programs_perf_data() or {}).items():
                for program in entries:
                    uid = program.program_execution_uid
                    for analysis, value in program.program_analyses_results.items():
                        programs.append(
                            {
                                "residue": residue,
                                "segment": cursor,
                                "chip": int(chip),
                                "runtime_id": int(uid.runtime_id),
                                "trace_id": int(uid.trace_id),
                                "analysis": analysis,
                                "duration": int(value.duration),
                                "cores": int(program.core_count),
                            }
                        )
            if cursor < len(trace.cuts) and trace.cuts[cursor].kind == "host-routed":
                replayer.service_host_routed(trace.cuts[cursor])
            cursor += 1
    session.reset()
    (out / "profile-programs.json").write_text(json.dumps(programs))
    seen = {base_program_id(entry["runtime_id"]) for entry in programs}
    (out / "profile-names.json").write_text(
        json.dumps({str(op): runtime_names[op] for op in sorted(seen) if op in runtime_names})
    )
    return analyze_profile(programs, runtime_names, residues=len(chain.segment_captures))


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(torch.int32) if tensor.dtype == torch.float32 else tensor


def _pad_modes(args: argparse.Namespace) -> tuple[str, ...]:
    """The streamed prefill planner's modes to run (``--prefill-pad``): ``on`` (the runner's cost table: padded long
    passes) and / or ``off`` (the chunked driver's plan)."""

    return ("on", "off") if args.prefill_pad == "both" else (args.prefill_pad,)


def _set_pad_mode(chain, mode: str, costs) -> None:
    chain.prefill_runner.pass_costs = costs if mode == "on" else None


def _logit_difference(a: torch.Tensor, b: torch.Tensor) -> dict[str, Any]:
    """Max / mean abs difference, KL(a || b) and the argmax of two full logits rows (a: the reference)."""

    a, b = a.float().reshape(-1), b.float().reshape(-1)
    log_a, log_b = torch.log_softmax(a, dim=-1), torch.log_softmax(b, dim=-1)
    return {
        "max_abs": float((a - b).abs().max()),
        "mean_abs": float((a - b).abs().mean()),
        "kl": float((log_a.exp() * (log_a - log_b)).sum()),
        "argmax_equal": int(a.argmax()) == int(b.argmax()),
        "top20_overlap": len(set(a.topk(20).indices.tolist()) & set(b.topk(20).indices.tolist())),
        "bitwise": torch.equal(_bits(a.contiguous()), _bits(b.contiguous())),
    }


def _streamed_measure(args: argparse.Namespace, session, chain, tokens: list[int]) -> tuple[dict, Any]:
    """One long prompt: teacher-forced at its last token (the full logits row: the comparison value), or on a chain
    without the candidate row (the MTP chain) ``complete`` of ``--streamed-steps`` tokens (their ids).  With
    ``--streamed-greedy N`` the sampling chain also generates N greedy tokens after the prompt (untimed)."""

    length = len(tokens)
    if chain.sampling is not None:
        rows = session.teacher_force(tokens, positions=[length - 1], prefill_mode="chunked", full_logits=True)
        timing = {"seconds": rows.seconds, "argmax": rows.rows[length - 1][0]}
        stats = chain.prefill_runner.last_stats
        if args.streamed_greedy:
            completion = session.complete(tokens, args.streamed_greedy, stop_ids=(), prefill_mode="chunked")
            timing["greedy_token_ids"] = list(completion.token_ids)
            if completion.mtp is not None:
                # the MTP pass loop's counters: equal drafts / acceptance mean the MTP layer's prefilled KV agrees (D2)
                timing["greedy_mtp"] = completion.mtp
            chain.prefill_runner.last_stats = stats  # the teacher-forced prefill's statistics
        return timing, rows.full_logits[length - 1]
    session.reset()
    completion = session.complete(tokens, args.streamed_steps, stop_ids=(), prefill_mode="chunked")
    timing = {
        "seconds": completion.ttft_seconds,  # the prefill and the first pass
        "prefill_seconds": completion.prefill_seconds,
        "token_ids": completion.token_ids,
        "mtp": completion.mtp,
    }
    return timing, torch.tensor(completion.token_ids, dtype=torch.int64)


def _streamed_entry(chain, timing: dict, length: int, mode: str, rep: int, load, layer_types: dict[int, str]) -> dict:
    stats = chain.prefill_runner.last_stats
    entry: dict[str, Any] = {
        "prompt_tokens": length,
        "mode": mode,
        "rep": rep,
        **timing,
        "load": load,
        "scope": chain.last_prefill_scope,
    }
    if stats is not None:
        enqueue: dict[str, float] = defaultdict(float)
        counts: dict[str, int] = defaultdict(int)
        for timing in stats.layers:
            kind = layer_types.get(timing.layer_index, "MTP")
            enqueue[kind] += timing.enqueue_ms
            counts[kind] += 1
        entry["streamed"] = stats.summary()
        entry["enqueue_ms_by_type"] = {kind: round(value, 1) for kind, value in enqueue.items()}
        entry["enqueue_ms_per_layer"] = {kind: round(enqueue[kind] / counts[kind], 1) for kind in enqueue}
    return entry


def run_streamed(args: argparse.Namespace, session, chain, out: Path) -> dict[str, Any]:
    """Long prompts (``--streamed-lengths``, the layer-major streamed prefill) teacher-forced at their last token:
    wall seconds (prefill + the forced last token: the time to first token), the streamed statistics and the host
    enqueue per layer type (an MTP chain, ``--mtp``: ``complete`` of ``--streamed-steps`` tokens, its time to first
    token; the token ids compared).  On a chain with traces, alternating ``tracked`` (``chain.streamed_prefill_tracked``: the
    trace allocation tracker's per-buffer accounting) and ``untracked`` (the untracked eager scope), ``--streamed-reps``
    each, all bitwise compared; the eager chain runs one mode (``eager``: no traces).  With ``QWEN38_BENCH_PYSPY`` (a
    py-spy binary) one extra run per mode is sampled (``--native``) to ``pyspy-<mode>.txt`` (not timed)."""

    import subprocess

    document = [int(token) for token in acceptance_record("document")["prompt_token_ids"]]
    model = chain.built_target.model
    layer_types = {layer.layer_index: layer.layer_type.name for layer in model.layers}
    modes = ("tracked", "untracked") if chain.trace_ids() else ("eager",)
    default = chain.streamed_prefill_tracked
    costs = chain.prefill_runner.pass_costs
    entries, saved, bitwise = [], {}, True
    pad_saved: dict[tuple[int, str], Any] = {}
    pad_greedy: dict[tuple[int, str], list[int]] = {}
    pyspy = os.environ.get("QWEN38_BENCH_PYSPY")
    try:
        for length in args.streamed_lengths:
            tokens = (document * (length // len(document) + 1))[:length]
            for rep in range(args.streamed_reps):
                for mode in modes:
                    for pad in _pad_modes(args):
                        _set_pad_mode(chain, pad, costs)
                        chain.streamed_prefill_tracked = mode == "tracked"
                        load = os.getloadavg()
                        timing, value = _streamed_measure(args, session, chain, tokens)
                        if (length, pad) not in pad_saved:
                            pad_saved[length, pad] = value
                            pad_greedy[length, pad] = timing.get("greedy_token_ids") or timing.get("token_ids")
                            if pad == _pad_modes(args)[0]:
                                saved[length] = value
                        elif not torch.equal(_bits(value), _bits(pad_saved[length, pad])):
                            bitwise = False
                        entry = _streamed_entry(chain, timing, length, mode, rep, load, layer_types)
                        entry["pad"] = pad
                        entries.append(entry)
                        _log("streamed", **entry)
            _set_pad_mode(chain, "on", costs)
            if pyspy:
                for mode in modes:
                    chain.streamed_prefill_tracked = mode == "tracked"
                    seconds = max(entry["seconds"] for entry in entries if entry["mode"] == mode)
                    target = out / f"pyspy-{mode}-{length}.txt"
                    command = f"{pyspy} record --native --pid {os.getpid()} --rate 50 --format raw".split()
                    command += ["--duration", str(max(2, int(seconds * 0.8))), "--output", str(target)]
                    sampler = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    time.sleep(1.0)
                    timing, _value = _streamed_measure(args, session, chain, tokens)
                    sampler.wait(timeout=120)
                    entry = _streamed_entry(chain, timing, length, mode, -1, os.getloadavg(), layer_types)
                    entry["pyspy"] = str(target)
                    entries.append(entry)
                    _log("streamed_pyspy", **entry)
        if args.streamed_continuation:
            continuation = _streamed_continuation(args, session, chain, document, modes, layer_types, entries)
            torch.save(continuation, out / "continuation-tokens.pt")
    finally:
        chain.streamed_prefill_tracked = default
        chain.prefill_runner.pass_costs = costs
    torch.save(saved, out / "streamed-logits.pt")
    summary: dict[str, Any] = {"entries": entries, "bitwise_across_modes_and_reps": bitwise}
    for length in args.streamed_lengths:
        for mode in modes:
            for pad in _pad_modes(args):
                times = [
                    e["seconds"]
                    for e in entries
                    if (e["prompt_tokens"], e["mode"], e.get("pad")) == (length, mode, pad) and e["rep"] >= 0
                ]
                if times:
                    key = f"{mode}_{length}_seconds" + ("" if args.prefill_pad != "both" else f"_pad_{pad}")
                    summary[key] = {"min": min(times), "mean": sum(times) / len(times)}
    if args.prefill_pad == "both":
        # the padded plan against the chunked driver's plan, per length (the MTP chain: its token ids only)
        torch.save({f"{length}-{pad}": value for (length, pad), value in pad_saved.items()}, out / "pad-ab.pt")
        comparison = {}
        for length in args.streamed_lengths:
            off, on = pad_saved[length, "off"], pad_saved[length, "on"]
            item: dict[str, Any] = {
                "tokens_off": pad_greedy[length, "off"],
                "tokens_on": pad_greedy[length, "on"],
            }
            item["tokens_equal"] = item["tokens_off"] == item["tokens_on"]
            if off.dtype.is_floating_point:
                item.update(_logit_difference(off, on))
            comparison[length] = item
            _log("pad_ab", length=length, **item)
        summary["pad_ab"] = comparison
    return summary


def run_cutoff(args: argparse.Namespace, session, chain, out: Path) -> dict[str, Any]:
    """The streamed cutoff's calibration sweep (U21, docs/PREFILL.md).  Per ``--cutoff-lengths`` L (the document
    prompt's first L tokens from position 0: L rows, no alignment steps): one run through the chain's own runner
    (``default``: which path the effective cutoff picks, and its tokens), then ``--cutoff-reps`` x (the chunk driver
    forced, the streamed prefill forced), each timed like the ``streamed`` phase (the sampling chain: teacher-forced
    at the last token, prefill + forced token; the MTP chain: ``complete`` of ``--streamed-steps`` tokens, its TTFT).
    The tokens (argmax / generated ids) of every run are compared with the default run's.  The minimum per path and
    length gives ``streamed_prefill.recommend_stream_min_rows``: the suggested ``QWEN38_STREAM_MIN_ROWS`` for this host
    (logged as ``cutoff_recommendation``).  Run on a quiet host: the chunk driver's CPU experts feel the load."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.streamed_prefill import (
        recommend_stream_min_rows,
        streamed_prefill_runner,
    )

    server_runner = getattr(chain, "prefill_runner", None)
    if getattr(server_runner, "streamer", None) is None:
        raise SystemExit("the cutoff phase needs the streamed prefill (TP1 / TP2 without --no-streamed)")
    forced = {}
    for path, rows in (("chunk", 1 << 30), ("streamed", 0)):
        forced[path] = streamed_prefill_runner(server_runner.streamer, min_rows=rows)
        forced[path].pass_costs = server_runner.pass_costs
    document = [int(token) for token in acceptance_record("document")["prompt_token_ids"]]
    cutoff = server_runner.cutoff
    entries: list[dict[str, Any]] = []
    lengths: dict[int, dict[str, Any]] = {}

    def tokens_of(timing: dict) -> list[int]:
        return list(timing.get("token_ids") or timing.get("greedy_token_ids") or [timing.get("argmax")])

    try:
        for length in args.cutoff_lengths:
            tokens = (document * (length // len(document) + 1))[:length]
            runs = [("default", server_runner, 0)]
            runs += [(path, forced[path], rep) for rep in range(args.cutoff_reps) for path in ("chunk", "streamed")]
            reference, best = None, {}
            item: dict[str, Any] = {"tokens_equal": True}
            for path, runner, rep in runs:
                chain.prefill_runner = runner
                load = os.getloadavg()
                timing, _value = _streamed_measure(args, session, chain, tokens)
                took = "chunk" if runner.last_stats is None else "streamed"
                got = tokens_of(timing)
                if reference is None:
                    reference = got
                    item["default_path"] = took
                    item["default_tokens"] = got
                elif got != reference:
                    item["tokens_equal"] = False
                    item.setdefault("differing", []).append({"path": path, "rep": rep, "tokens": got})
                entry = {
                    "prompt_tokens": length,
                    "path": path,
                    "took": took,
                    "rep": rep,
                    "seconds": timing["seconds"],
                    "load": load,
                }
                entries.append(entry)
                _log("cutoff", **entry, tokens=got)
                if path != "default":
                    best[path] = min(best.get(path, float("inf")), timing["seconds"])
            item.update({f"{path}_seconds": seconds for path, seconds in best.items()})
            lengths[length] = item
    finally:
        chain.prefill_runner = server_runner
    if args.cutoff_reps > 0:
        rows, note = recommend_stream_min_rows(
            {length: item["chunk_seconds"] for length, item in lengths.items()},
            {length: item["streamed_seconds"] for length, item in lengths.items()},
        )
    else:  # --cutoff-reps 0: the default path per length only
        rows, note = None, "no timed runs (--cutoff-reps 0)"
    summary = {
        "effective_cutoff": {"rows": cutoff.rows, "source": cutoff.source},
        "lengths": lengths,
        "entries": entries,
        "tokens_equal": all(item["tokens_equal"] for item in lengths.values()),
        "recommended_stream_min_rows": rows,
        "note": note,
    }
    _log(
        "cutoff_recommendation",
        recommended=rows,
        note=note,
        effective=cutoff.rows,
        source=cutoff.source,
        table={length: (item.get("chunk_seconds"), item.get("streamed_seconds")) for length, item in lengths.items()},
        default_paths={length: item["default_path"] for length, item in lengths.items()},
    )
    print(f"recommended QWEN38_STREAM_MIN_ROWS={rows}  ({note}; effective now {cutoff.rows}, {cutoff.source})")
    return summary


def run_repeat(args: argparse.Namespace, session, chain, out: Path) -> dict[str, Any]:
    """Identical requests after ``session.reset()`` give identical results.  Per ``--repeat-lengths`` L,
    ``--repeat-runs`` conversations: reset, a first request of the document's first ``--repeat-head`` tokens (one
    token generated), then a second request extending it (the device-held prefix reused, so the prefill starts at an
    unaligned position) by L document tokens, ``--repeat-steps`` tokens generated.  Every run's tokens and, on a
    chain with the sampling tail, the full logits of the second prompt's last token must equal the first run's,
    bitwise.  On a traced chain the runs alternate tracked / untracked streamed prefill (the eager chain: eager).  The
    first run's logits per length are saved to ``repeat-logits.pt`` (the traced / eager comparison: ``compare``).

    2026-11-19: the second turn depended on the requests before it -- the 128-row chunks and slabs of a prefill from
    P % 128 != 0 wrote their compressed QSA index rows over earlier blocks and left their own blocks to the previous
    request's values (the planners now lead with 32-row chunks up to P % 128 == 0: ``lead_in_rows``)."""

    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import RESIDUE_CLASSES

    document = [int(token) for token in acceptance_record("document")["prompt_token_ids"]]
    head = document[: args.repeat_head]
    modes = ("tracked", "untracked") if chain.trace_ids() else ("eager",)
    default = chain.streamed_prefill_tracked
    entries: list[dict[str, Any]] = []
    differences: list[dict[str, Any]] = []
    saved: dict[int, torch.Tensor] = {}
    try:
        for length in args.repeat_lengths:
            tokens = (document * (length // len(document) + 1))[:length]
            reference = None
            for run in range(args.repeat_runs):
                mode = modes[run % len(modes)]
                chain.streamed_prefill_tracked = mode == "tracked"
                session.reset()
                first = session.complete(head, 1, stop_ids=(), prefill_mode="chunked")
                prompt = head + first.token_ids + tokens
                load = os.getloadavg()
                second = session.complete(prompt, 1, stop_ids=(), prefill_mode="chunked")
                logits = None
                if session.sampling is not None:
                    logits = session.sampling.read_full_logits((len(prompt) - 1) % RESIDUE_CLASSES)
                generated = list(second.token_ids)
                if args.repeat_steps > 1 and len(generated) == 1:
                    more = session.complete(prompt + generated, args.repeat_steps - 1, stop_ids=())
                    generated += list(more.token_ids)
                entry = {
                    "length": length,
                    "run": run,
                    "mode": mode,
                    "load": load,
                    "first": first.token_ids,
                    "prefix_reused": second.prefix_reused,
                    "prefill_tokens": second.prefill_tokens,
                    "prefill_seconds": round(second.prefill_seconds, 3),
                    "ttft_seconds": round(second.ttft_seconds, 3),
                    "forced": second.prefill_forced_tokens,
                    "chunks": second.prefill_chunks,
                    "long_chunks": second.prefill_long_chunks,
                    "slabs": second.prefill_slabs,
                    "tokens": generated,
                }
                if reference is None:
                    reference = (first.token_ids, generated, logits)
                    if logits is not None:
                        saved[length] = logits
                else:
                    same_tokens = (first.token_ids, generated) == reference[:2]
                    same_logits = logits is None or torch.equal(_bits(logits), _bits(reference[2]))
                    entry["identical"] = same_tokens and same_logits
                    if not entry["identical"]:
                        difference = {"length": length, "run": run, "mode": mode, "tokens_equal": same_tokens}
                        if logits is not None:
                            difference["max_abs_logit_difference"] = float((logits - reference[2]).abs().max())
                        differences.append(difference)
                entries.append(entry)
                _log("repeat", **entry)
    finally:
        chain.streamed_prefill_tracked = default
    torch.save(saved, out / "repeat-logits.pt")
    summary = {"identical": not differences, "differences": differences, "entries": entries}
    _log("repeat_summary", identical=not differences, differences=differences)
    return summary


def _streamed_continuation(args, session, chain, document, modes, layer_types, entries) -> dict[int, torch.Tensor]:
    """A second turn: ``--streamed-continuation`` prompt tokens and one generated token, then the long prompt from
    that unaligned position (the device-held prefix reused): the streamed path's alignment steps are forced decode
    steps (trace replays), run before the untracked scope.  Per run (``--streamed-continuation-modes``, default each
    mode once): the time to first token and the tokens, saved per run index for the traced / eager comparison and
    compared across runs (``streamed_continuation_runs``: one distinct sequence; the ``repeat`` phase is the gate)."""

    length = args.streamed_lengths[0]
    head = document[: args.streamed_continuation]
    tokens = (document * (length // len(document) + 1))[:length]
    seen: dict[str, list[int]] = {}
    order = [mode.strip() for mode in args.streamed_continuation_modes.split(",") if mode.strip()]
    order = order or ["tracked", "untracked"]
    if any(mode not in ("tracked", "untracked", "eager") for mode in order):
        raise ValueError(f"--streamed-continuation-modes: tracked / untracked / eager, got {order}")
    order = [mode if mode in modes else modes[0] for mode in order]  # the eager chain: as many runs, all eager
    costs = chain.prefill_runner.pass_costs
    runs = [(mode, pad) for mode in order for pad in _pad_modes(args)]
    logits_by_pad: dict[str, Any] = {}
    for index, (mode, pad) in enumerate(runs):
        _set_pad_mode(chain, pad, costs)
        chain.streamed_prefill_tracked = mode == "tracked"
        session.reset()
        first = session.complete(head, 1, stop_ids=(), prefill_mode="chunked")
        load = os.getloadavg()
        prompt = head + first.token_ids + tokens
        steps = 1 if session.sampling is not None else args.streamed_steps
        second = session.complete(prompt, steps, stop_ids=(), prefill_mode="chunked")
        stats = chain.prefill_runner.last_stats
        generated = list(second.token_ids)
        if session.sampling is not None:
            from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import RESIDUE_CLASSES

            # the prompt's last row's full logits (the padded vs unpadded comparison), then the rest of the tokens
            logits_by_pad.setdefault(pad, session.sampling.read_full_logits((len(prompt) - 1) % RESIDUE_CLASSES))
            if args.streamed_steps > 1 and len(generated) == 1:
                generated += list(
                    session.complete(prompt + generated, args.streamed_steps - 1, stop_ids=()).token_ids
                )
        timing = {
            "seconds": second.ttft_seconds,
            "prefill_seconds": second.prefill_seconds,
            "prefix_reused": second.prefix_reused,
            "prefill_tokens": second.prefill_tokens,
            "token_ids": generated,
        }
        chain.prefill_runner.last_stats = stats  # the second turn's prefill
        entry = _streamed_entry(chain, timing, length, f"{mode}-continuation", index, load, layer_types)
        entry["pad"] = pad
        entry["stats_plan"] = None if stats is None else list(stats.pass_rows)
        entries.append(entry)
        _log("streamed_continuation", **entry)
        seen[f"{index}:{mode}:{pad}"] = generated
    chain.prefill_runner.pass_costs = costs
    _log("streamed_continuation_runs", distinct=len({tuple(ids) for ids in seen.values()}), tokens=seen)
    if len(logits_by_pad) == 2:
        _log("pad_ab_continuation", **_logit_difference(logits_by_pad["off"], logits_by_pad["on"]))
    return {index: torch.tensor(ids, dtype=torch.int64) for index, ids in enumerate(seen.values())}


def analyze_profile(programs: list[dict[str, Any]], runtime_names: dict[int, tuple[str, str]], *, residues: int):
    """Per program (one device operation of one replayed segment): the max over chips of the kernel duration, mapped
    to the ttnn op and model call site recorded at capture; ranked per decode step."""

    by_program: dict[tuple, dict[str, Any]] = {}
    analyses = sorted({entry["analysis"] for entry in programs})
    preferred = PROFILER_ANALYSIS if PROFILER_ANALYSIS in analyses else (analyses[0] if analyses else None)
    for entry in programs:
        if entry["analysis"] != preferred:
            continue
        op = base_program_id(entry["runtime_id"])
        key = (entry["residue"], entry["segment"], op)
        name, site = runtime_names.get(op, ("?", "?"))
        slot = by_program.setdefault(key, {"duration": 0, "name": name, "site": site, "segment": entry["segment"]})
        slot["duration"] = max(slot["duration"], entry["duration"])
    residues = max(1, residues)

    def ranked(key_of) -> list[dict[str, Any]]:
        totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for slot in by_program.values():
            totals[key_of(slot)][0] += slot["duration"]
            totals[key_of(slot)][1] += 1
        rows = sorted(totals.items(), key=lambda item: -item[1][0])
        grand = sum(total for total, _count in totals.values())
        return [
            {
                "key": key,
                "per_step": total / residues,
                "share": total / grand if grand else 0.0,
                "calls_per_step": count / residues,
            }
            for key, (total, count) in rows
        ]

    by_op = ranked(lambda slot: slot["name"])
    return {
        "analysis": preferred,
        "analyses": analyses,
        "units": "as the profiler reports (Blackhole device timestamps: ns)",
        "per_step_total": sum(row["per_step"] for row in by_op),
        "programs_per_step": sum(row["calls_per_step"] for row in by_op),
        "top": by_op,
        "by_site": ranked(lambda slot: slot["site"]),
        "by_site_op": ranked(lambda slot: f"{slot['site']} {slot['name']}"),
        "by_segment": ranked(lambda slot: f"segment {slot['segment']:03d}"),
        "named_fraction": (
            sum(1 for slot in by_program.values() if slot["name"] != "?") / len(by_program) if by_program else 0.0
        ),
    }


def run_analyze(args: argparse.Namespace) -> None:
    directory = Path(args.dir)
    programs = json.loads((directory / "profile-programs.json").read_text())
    names_path = directory / "profile-names.json"
    names = (
        {int(op): tuple(value) for op, value in json.loads(names_path.read_text()).items()}
        if names_path.exists()
        else {}
    )
    result = analyze_profile(programs, names, residues=args.residues)
    (directory / "profile-analysis.json").write_text(json.dumps(result, indent=1))
    print(
        f"{result['analysis']}: {result['per_step_total'] / 1e6:.2f} ms / step, "
        f"{result['programs_per_step']:.0f} programs / step, named {result['named_fraction']:.3f}"
    )
    for title in ("top", "by_site", "by_site_op"):
        print(f"\n{title}")
        for row in result[title][: args.top]:
            print(
                f"  {row['per_step'] / 1e3:9.1f} us  {100 * row['share']:5.1f} %  {row['calls_per_step']:7.1f}  {row['key']}"
            )


def run_compare(args: argparse.Namespace) -> None:
    a = torch.load(Path(args.a) / args.file)
    b = torch.load(Path(args.b) / args.file)
    positions = sorted(set(a) & set(b))
    bitwise = 0
    worst = (0.0, None)
    for position in positions:
        left, right = a[position], b[position]
        if torch.equal(
            left.view(torch.int32) if left.dtype == torch.float32 else left,
            right.view(torch.int32) if right.dtype == torch.float32 else right,
        ):
            bitwise += 1
        else:
            difference = float((left.float() - right.float()).abs().max())
            if difference > worst[0]:
                worst = (difference, position)
    print(
        json.dumps(
            {"positions": len(positions), "bitwise_equal": bitwise, "max_abs_difference": worst[0], "at": worst[1]}
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    device = sub.add_parser("device")
    device.add_argument("--out", required=True)
    device.add_argument(
        "--phases",
        nargs="*",
        default=["greedy", "breakdown", "devtime"],
        choices=[
            "greedy",
            "logits",
            "prefill",
            "breakdown",
            "devtime",
            "sampled",
            "profile",
            "streamed",
            "cutoff",
            "repeat",
        ],
    )
    device.add_argument("--repeat-head", type=int, default=37, help="the first request's prompt tokens (repeat)")
    device.add_argument(
        "--repeat-lengths", type=int, nargs="*", default=[300, 4096], help="the second request's added tokens (repeat)"
    )
    device.add_argument("--repeat-runs", type=int, default=3)
    device.add_argument("--repeat-steps", type=int, default=8, help="tokens generated by the second request (repeat)")
    device.add_argument("--prefill-lengths", type=int, nargs="*", default=[128, 300, 509])
    device.add_argument(
        "--chunk-force",
        action="store_true",
        help="prefill lengths at or above the streamed threshold run the chunk driver too (U20's forced 1000)",
    )
    device.add_argument(
        "--cutoff-lengths",
        type=int,
        nargs="*",
        default=[512, 700, 1000, 1500, 2048],
        help="cutoff phase: the prompt lengths swept (chunk driver vs streamed)",
    )
    device.add_argument("--cutoff-reps", type=int, default=2, help="cutoff phase: timed runs per path and length")
    device.add_argument("--steps", type=int, default=64)
    device.add_argument("--teacher-steps", type=int, default=32)
    device.add_argument("--replays", type=int, default=8)
    device.add_argument("--allocated-context", type=int, default=32768)
    device.add_argument("--no-streamed", action="store_true", help="no streamed prefill / slab forms")
    device.add_argument("--streamed-lengths", type=int, nargs="*", default=[4096])
    device.add_argument("--streamed-reps", type=int, default=2)
    device.add_argument("--streamed-steps", type=int, default=8, help="tokens generated per long prompt (MTP chain)")
    device.add_argument(
        "--streamed-continuation", type=int, default=37, help="a second turn's long prompt after N tokens (0: none)"
    )
    device.add_argument(
        "--streamed-continuation-modes",
        default="",
        help="the continuation's runs in order, e.g. untracked,tracked,tracked (default: tracked,untracked; every run is "
        "eager on the eager chain)",
    )
    device.add_argument(
        "--mtp",
        type=int,
        default=0,
        help="open the MTP chain (k drafts; greedy, no candidate row; with the sampled phase also the candidate row "
        "and the split verify)",
    )
    device.add_argument(
        "--prefill-pad",
        choices=("on", "off", "both"),
        default="on",
        help="the streamed prefill planner: on (padded long passes, the runner's cost table), off (the chunked "
        "driver's plan) or both (each prompt under both, compared: pad_ab)",
    )
    device.add_argument(
        "--streamed-greedy", type=int, default=0, help="greedy tokens after each long prompt (sampling chain; untimed)"
    )
    analyze = sub.add_parser("analyze", help="re-rank a device --phases profile run's saved programs and names")
    analyze.add_argument("--dir", required=True)
    analyze.add_argument("--residues", type=int, default=4)
    analyze.add_argument("--top", type=int, default=25)
    compare = sub.add_parser("compare")
    compare.add_argument("--a", required=True)
    compare.add_argument("--b", required=True)
    compare.add_argument("--file", default="logits.pt", help="logits.pt (teacher-forced) or prefill-logits.pt")
    args = parser.parse_args(argv)
    if args.command == "device":
        run_device(args)
    elif args.command == "analyze":
        run_analyze(args)
    else:
        run_compare(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
