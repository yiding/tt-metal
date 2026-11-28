# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""W31 (perf profile 3): the B=2 lanes decode step's serial structure on the paged pool (MTP off), measurement only.

Opens the server's TP2 chain with ``Qwen38ChainLanes(2)`` (as ``lanes_tp2_bench``), and per ``--pair``:

1. per prompt: its prefill plus the 0-3 alignment tokens, the paged import into its lane; the 1-row decode of the
   first prompt (``--one-row-steps`` tokens: wall and the replayer's host phases per token, for the B=1 comparison at
   the same residency);
2. the lanes: ``--warm-steps`` steps, then ``--steps`` timed steps with a host timeline per step: each segment
   enqueue, each host-routed cut's read (waits for the device), CPU routed sum, host image and write, and the step's
   tail (token readback, next inputs);
3. ``devtime``: the lanes' segments of one residue replayed back to back without servicing their cuts (the device time
   of a B=2 step with no host in it) and each segment alone (blocking); the same for the 1-row chain. The lane state
   is stale afterwards: the lanes are released.

``--profile`` (device profiler environment as ``qwen38_tp2_profile --profile``): the ttnn calls are recorded during
the open (``names.json``) and the profiler is read once per step (before each trace's first segment), so a read window
is one step as it really ran; ``qwen38_tp2_profile analyze --dir OUT`` and ``validation/perf-prof/timeline.py`` read it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

T0 = time.monotonic()
CHECKPOINT = Path("/data/models/Qwen3.8-Flash-Next")
CACHE_ROOT = Path("/data/models/qwen38-cache")


def log(event: str, **kw: Any) -> None:
    print(json.dumps({"t": round(time.time(), 3), "since": round(time.monotonic() - T0, 1), "event": event, **kw},
                     default=str), flush=True)  # fmt: skip


class _TimedRouted:
    """The cut's routed callable (a bound function) timed per layer, by rows with the distinct experts it reads."""

    class Counters:
        def __init__(self) -> None:
            self.per_layer_ns: dict[int, int] = {}

        def reset(self) -> None:
            self.per_layer_ns.clear()

    def __init__(self, inner, by_rows_cls) -> None:
        self.inner = inner
        self.counters = self.Counters()
        self.table: dict[int, list[int]] = {}
        self.pending: list = []
        self.summary = lambda expert_bytes: by_rows_cls.summary(self, expert_bytes)
        self.record = lambda rows, elapsed, indices: by_rows_cls.record(self, rows, elapsed, indices)
        self.clear = lambda: by_rows_cls.clear(self)

    def __call__(self, layer, hidden, indices, scores, out=None):
        started = time.perf_counter_ns()
        result = self.inner(layer, hidden, indices, scores) if out is None else self.inner(
            layer, hidden, indices, scores, out=out)
        elapsed = time.perf_counter_ns() - started
        self.record(int(hidden.shape[0]), elapsed, indices)  # D12: distinct experts counted at summary time
        self.counters.per_layer_ns[int(layer)] = self.counters.per_layer_ns.get(int(layer), 0) + elapsed
        return result

    def packed(self, layer, bits, rows, out, during=None):
        """The replayer's no-unpack cut (D11), recorded like a call."""

        from models.demos.blackhole.qwen38_flash_next.ttnn.hybrid import packed_host_routed
        from models.demos.blackhole.qwen38_flash_next.ttnn.moe import HIDDEN_SIZE, TOP_K

        started = time.perf_counter_ns()
        result = packed_host_routed(self.inner, layer, bits, rows, out, during=during)
        elapsed = time.perf_counter_ns() - started
        # D13: only a copy of the ids in the cut; the distinct count is folded in at summary time (as ``record``)
        self.record(int(rows), elapsed, bits.reshape(int(rows), -1)[:, HIDDEN_SIZE + TOP_K : HIDDEN_SIZE + 2 * TOP_K])
        self.counters.per_layer_ns[int(layer)] = self.counters.per_layer_ns.get(int(layer), 0) + elapsed
        return result


def main() -> None:
    from models.demos.blackhole.qwen38_flash_next.ttnn import segments

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs="?", default="device")
    parser.add_argument("--out", required=True)
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--pair", action="append", required=True)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--warm-steps", type=int, default=4)
    parser.add_argument("--one-row-steps", type=int, default=32)
    parser.add_argument("--replays", type=int, default=8)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--read-every", type=int, default=100000)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import ttnn

    from models.demos.blackhole.qwen38_flash_next.chat import Qwen38OfficialChatTemplate
    from models.demos.blackhole.qwen38_flash_next.tools import hardware_profiles, runtime_admission
    from models.demos.blackhole.qwen38_flash_next.tools.m4.lanes_tp2_bench import prompt_of
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chain_build import (
        Qwen38ChainConfig, build_chain, cache_layout, chain_plan, check_chain, open_chain_mesh, prepare_chain_cpu)
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chain_lanes import Qwen38ChainLanes
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatSession, resolve_route
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_tp2_profile import (
        CallRecorder, DeviceProfileCollector, RoutedByRows, device_time)
    from models.demos.blackhole.qwen38_flash_next.ttnn import hybrid as hybrid_module
    from models.demos.blackhole.qwen38_flash_next.ttnn import qsa_paged
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE

    if args.profile and os.environ.get("TT_METAL_DEVICE_PROFILER") != "1":
        raise SystemExit("--profile needs the device profiler environment at process start")
    prompt_set = json.loads(Path(args.prompts).read_text())
    prompts = {p["label"]: p["prompt_token_ids"] for p in prompt_set["prompts"]}
    pairs = [[prompt_of(spec, prompts) for spec in pair.split(",")] for pair in args.pair]
    if not qsa_paged.paged_from_env():
        raise SystemExit("the lanes timeline runs on the paged pool (QWEN38_QSA_PAGED unset or 1)")
    page_size = qsa_paged.page_size_from_env()
    tail_rows = 4 + args.warm_steps + args.steps + args.one_row_steps + 64

    def blocks(rows: int) -> int:
        return -(-rows // page_size)

    need = max([sum(blocks(len(p) + tail_rows) for p in pair) for pair in pairs] + [blocks(args.context)])
    os.environ[qsa_paged.POOL_PAGES_ENV] = str(need + 1)

    profile_name = f"p150-x2-tp{TP_SIZE}"
    config = Qwen38ChainConfig(
        checkpoint=CHECKPOINT, **cache_layout(CACHE_ROOT, f"c{args.context}-{profile_name}"),
        tp=TP_SIZE, allocated_context=args.context, prefill_mode="chunked", sampling=True,
        device_sampler=True, mtp=None, verify_locks=False)  # fmt: skip
    plan = chain_plan(config)
    profile, _ = resolve_route(hardware_profiles.resolve_hardware_profile(profile_name))
    identity = runtime_admission.checkout_identity()
    report: dict[str, Any] = {
        "tp": TP_SIZE, "context": args.context, "args": vars(args), "load_start": os.getloadavg(),
        "env": {k: v for k, v in os.environ.items() if k.startswith(("QWEN38_", "TT_METAL_", "OMP_"))},
        "pool_pages": need + 1, "pairs": [],
    }  # fmt: skip

    def save() -> None:
        (out / "profile.json").write_text(json.dumps(report, indent=1, default=str))

    template = Qwen38OfficialChatTemplate(CHECKPOINT)
    prepared = prepare_chain_cpu(config, physical_ids=profile.route, identity=identity,
                                 marker=lambda phase: log("phase", phase=phase))  # fmt: skip
    mesh, _topology = open_chain_mesh(plan, profile, marker=lambda phase: None)
    lanes = Qwen38ChainLanes(2, host_slots=0)
    chain = None
    recorder = CallRecorder() if args.profile else None
    collector = None
    try:
        if recorder is not None:
            recorder.__enter__()
        chain = build_chain(plan, prepared, mesh, marker=lambda phase: log("phase", phase=phase), lanes=lanes)
        session = Qwen38ChatSession(chain, template, prefill_mode="chunked")
        check_chain(plan, chain, session)
        report["residency"] = chain.expert_residency or {}
        report["resident_expert_layers"] = len(report["residency"].get("resident", []))
        report["lanes_layout"] = lanes.layout
        report["startup_seconds"] = round(time.monotonic() - T0, 1)
        log("ready", resident=report["resident_expert_layers"], layout=lanes.layout)
        save()
        model = chain.built_target.model
        allocator = qsa_paged.Qwen38QSABlockAllocator(model.paged_chain.paging)
        replayer = chain.segment_replayer
        if replayer.cut_trace is not None:  # D13: QWEN38_CUT_TRACE=1
            cpu_engine = getattr(chain.construction.builder.expert_streamer, "cpu", None)
            replayer.cut_trace_kernel = lambda: getattr(cpu_engine, "last_call_ns", (0, 0))
        # the cuts hold the routed callable captured at the open: wrap it there (by rows, distinct experts)
        routed = None
        for capture in list(chain.segment_captures) + list(lanes.captures):
            for cut in capture.trace.cuts:
                if cut.kind == "host-routed":
                    if routed is None:
                        routed = _TimedRouted(cut.routed, RoutedByRows)
                    cut.routed = routed
        expert_bytes = hybrid_module.EXPERT_GROUP_BYTES * hybrid_module.EXPERT_GROUPS // 512 * TP_SIZE
        if args.profile:
            collector = DeviceProfileCollector(mesh, out, args.read_every)
            collector.per_step = True
            collector.hook_replayer(replayer)
            recorder.on_top_level = collector.eager_hook

        # the host timeline: wraps on top of the collector's (a profiled run's step-boundary read lands in the first
        # enqueue of a step; take host timings from an unprofiled run)
        clock = time.perf_counter_ns
        events: list[tuple] = []
        segment_of: dict[int, int] = {}
        original_enqueue = replayer._enqueue
        original_service = replayer.service_host_routed

        def enqueue(trace_id) -> None:
            started = clock()
            original_enqueue(trace_id)
            events.append(("enqueue", segment_of.get(int(trace_id)), started, clock()))

        def service(cut, **kwargs) -> None:
            counters = replayer.counters
            before = (counters.read_ns, counters.routed_ns, counters.image_ns, counters.write_ns)
            started = clock()
            original_service(cut, **kwargs)
            ended = clock()
            after = (counters.read_ns, counters.routed_ns, counters.image_ns, counters.write_ns)
            events.append(("cut", int(cut.layer), started, ended, int(cut.rows), *(b - a for a, b in zip(before, after))))

        replayer._enqueue = enqueue
        replayer.service_host_routed = service

        def activate(phase: str) -> None:
            if collector is None:
                return
            ttnn.synchronize_device(mesh)
            ttnn.ReadDeviceProfiler(mesh)  # drop what ran unprofiled
            collector.dirty = collector.pending = False
            collector.last_id = None
            collector.phase = phase
            collector.active = True

        def deactivate() -> None:
            if collector is None:
                return
            collector.flush("phase-end")
            collector.active = False

        def step_summary(step_events, wall_ns) -> dict[str, Any]:
            enq = sum(e[3] - e[2] for e in step_events if e[0] == "enqueue")
            cuts = [e for e in step_events if e[0] == "cut"]
            return {
                "wall_ms": wall_ns / 1e6,
                "enqueue_ms": enq / 1e6,
                "cuts": len(cuts),
                "read_ms": sum(c[5] for c in cuts) / 1e6,
                "routed_ms": sum(c[6] for c in cuts) / 1e6,
                "image_ms": sum(c[7] for c in cuts) / 1e6,
                "write_ms": sum(c[8] for c in cuts) / 1e6,
            }

        def mean_of(rows: list[dict[str, Any]]) -> dict[str, float]:
            return {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in rows[0]} if rows else {}

        for index, (pair, spec) in enumerate(zip(pairs, args.pair)):
            entry: dict[str, Any] = {"spec": spec, "prompt_tokens": [len(p) for p in pair], "load": os.getloadavg()}
            residue = len(pair[0]) % 4
            extra = [1 + ((residue - len(p)) % 4) for p in pair]
            ids = [allocator.claim(len(p) + tail_rows) for p in pair]
            # 1-row reference timing on prompt A (same residency, same process), then the imports
            model.paged_chain.write(ids[0])
            session.reset()
            first = session.complete(pair[0], extra[0], stop_ids=())
            for capture in chain.segment_captures:
                for number, trace_id in enumerate(capture.trace.trace_ids):
                    segment_of[int(trace_id)] = number
            replayer.counters.reset()
            if replayer.cut_trace is not None:
                replayer.cut_trace.clear()
            routed.clear()
            routed.counters.reset()
            events.clear()
            activate(f"one-row-{index}")
            started = clock()
            completion = session.complete(pair[0], extra[0] + args.one_row_steps, stop_ids=())
            wall = clock() - started
            deactivate()
            produced = len(completion.token_ids) - extra[0]
            entry["one_row"] = {
                "tokens_per_second": completion.tokens_per_second,
                "decode_ms_per_token": 1000 / completion.tokens_per_second if completion.tokens_per_second else None,
                "replayer_per_token": {k: round(v, 4) for k, v in replayer.counters.per(max(1, produced)).items()},
                "cpu_moe_by_rows": routed.summary(expert_bytes),
                "wall_ms_including_prompt_restore": wall / 1e6,
            }
            if replayer.cut_trace is not None:
                entry["one_row"]["cut_trace"] = segments.cut_trace_summary(replayer.cut_trace)
            log("one_row", pair=spec, **{k: v for k, v in entry["one_row"].items() if k != "cpu_moe_by_rows"})
            # import both conversations
            imports = []
            for lane, (prompt, n) in enumerate(zip(pair, extra)):
                model.paged_chain.write(ids[lane])
                session.reset()
                started = clock()
                session.complete(prompt, n, stop_ids=())
                prefill_s = (clock() - started) / 1e9
                moved = lanes.import_from_chain(lane, session, block_ids=ids[lane])
                imports.append({"prefill_s": round(prefill_s, 2), "move": moved, "position": lanes.records[lane].position})
            entry["imports"] = imports
            for capture in lanes.captures:
                for number, trace_id in enumerate(capture.trace.trace_ids):
                    segment_of[int(trace_id)] = number
            lanes.begin()
            ttnn.synchronize_device(mesh)
            for _ in range(args.warm_steps):
                lanes.step()
            ttnn.synchronize_device(mesh)
            replayer.counters.reset()
            if replayer.cut_trace is not None:
                replayer.cut_trace.clear()
            routed.clear()
            routed.counters.reset()
            activate(f"lanes-{index}")
            steps = []
            timeline = []
            for _ in range(args.steps):
                events.clear()
                started = clock()
                lanes.step()
                ended = clock()
                summary = step_summary(events, ended - started)
                last_replay_event = max(e[3] for e in events)
                summary["tail_ms"] = (ended - last_replay_event) / 1e6
                steps.append(summary)
                timeline.append([(e[0], e[1], round((e[2] - started) / 1e3, 1), round((e[3] - started) / 1e3, 1),
                                  *e[4:]) for e in events])  # fmt: skip
            deactivate()
            ttnn.synchronize_device(mesh)
            entry["lanes_mean"] = mean_of(steps)
            entry["lanes_steps"] = steps
            entry["lanes_tok_s"] = round(2000 / entry["lanes_mean"]["wall_ms"], 2)
            if replayer.cut_trace is not None:
                entry["cut_trace_lanes"] = segments.cut_trace_summary(replayer.cut_trace)
            entry["cpu_moe_by_rows_lanes"] = routed.summary(expert_bytes)
            entry["cpu_moe_per_layer_ms"] = {
                str(layer): round(ns / 1e6 / args.steps, 4)
                for layer, ns in sorted(routed.counters.per_layer_ns.items())
            }
            (out / f"timeline-{index}.json").write_text(json.dumps(timeline))
            log("lanes", pair=spec, tok_s=entry["lanes_tok_s"], **entry["lanes_mean"])
            # device time of a lane step with no host work (stale state afterwards)
            trace = lanes.captures[lanes.ring].trace
            # a greedy step: the candidate row's on-demand segment (D5) does not run
            tail = lanes.captures[lanes.ring].tail_cursor
            step_ids = trace.trace_ids if tail is None else trace.trace_ids[:tail]
            for trace_id in step_ids:
                ttnn._ttnn_execute_trace(mesh, trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            started = clock()
            for _ in range(args.replays):
                for trace_id in step_ids:
                    ttnn._ttnn_execute_trace(mesh, trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            lane_dev = (clock() - started) / 1e6 / args.replays
            per_segment = []
            for number, trace_id in enumerate(trace.trace_ids):
                samples = []
                for _ in range(5):
                    begun = clock()
                    ttnn._ttnn_execute_trace(mesh, trace_id, cq_id=0, blocking=True)
                    samples.append((clock() - begun) / 1e6)
                cut = trace.cuts[number] if number < len(trace.cuts) else None
                per_segment.append({"segment": number, "kind": None if cut is None else cut.kind,
                                    "layer": None if cut is None or cut.layer is None else int(cut.layer),  # the candidate pause: no layer
                                    "blocking_ms_median": sorted(samples)[2]})  # fmt: skip
            entry["lanes_devtime"] = {"step_ms": lane_dev, "segments": per_segment}
            log("lanes_devtime", pair=spec, step_ms=lane_dev)
            for lane in range(2):
                lanes.release_lane(lane)
            model.paged_chain.write(ids[0])
            one = device_time(chain, session, pair[0], replays=args.replays)
            entry["one_row_devtime"] = one
            log("one_row_devtime", pair=spec, step_ms=one["step_ms"])
            for block_ids in ids:
                allocator.release(block_ids)
            report["pairs"].append(entry)
            save()
    except BaseException:
        import traceback

        report["error"] = traceback.format_exc()
        traceback.print_exc()
        raise
    finally:
        if collector is not None:
            try:
                collector.flush("end")
            except BaseException as error:  # noqa: BLE001
                log("profiler_final_read_failed", error=repr(error))
            collector.active = False
            report["profiler"] = {"reads": collector.reads, "programs": collector.programs}
            collector.close()
        if recorder is not None:
            recorder.__exit__()
            (out / "names.json").write_text(json.dumps({str(k): v for k, v in recorder.names.items()}))
        report["load_end"] = os.getloadavg()
        save()
        if chain is not None:
            chain.close()
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    sys.exit(main())
