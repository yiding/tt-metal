# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Hybrid (TP1 / TP2) performance profile on the server's chain: decode (MTP off / on), the short-prompt chunk
prefill and the streamed (layer-major) prefill.

``device`` opens the chain the TP2 server opens (streamed prefill on a second queue, the default slab forms, the
128-row chunks, sampling; ``--mtp K``: the MTP chain with the split verify, as ``--mtp K --sampling``) and runs the
``--phases``:

* ``decode``: the ``json`` prompt, one token, then ``--steps`` tokens (MTP: the pass loop) timed: wall ms / token, the
  segment replayer's host phases, every host-routed cut on its own (read / CPU routed / host image / write, by layer),
  the CPU MoE by row count, the MTP pass loop's host segments; then (``devtime``) one decode step's segments replayed
  back to back without servicing their cuts (the device time of a step with no host in it);
* ``chunk``: short prompts (``--chunk-lengths``, below the streamed threshold: the pass-major driver on the chunk
  traces, CPU experts for the offloaded layers): time to first token, the replayer's host phases, the CPU MoE;
* ``streamed``: long prompts (``--streamed-lengths``): time to first token and the streamed statistics (per layer
  enqueue, upload host time, upload bandwidth), ``--streamed-reps`` times, then once in the runner's profile mode
  (synchronized around every layer and upload: the isolated device time of each layer and of each upload).

With the device profiler on (``TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1
TT_METAL_PROFILER_CPP_POST_PROCESS=1 TT_METAL_PROFILER_TRACE_TRACKING=1`` at process start) the same phases run
profiled instead (``--profile``): every ttnn call is recorded (op, model call site, decoder layer) while the chain
opens (the traces' programs) and while the phases run (eager programs); each replayed segment is followed by a
synchronize and a profiler read, and eager bodies are read every ``--read-every`` device operations. Every program's
start / end / duration per chip goes to ``programs.jsonl`` with the phase, trace label and segment it ran in.
Wall times of a profiled run are distorted (a synchronize per segment); take wall times from a run without it.

``analyze --dir DIR`` turns ``programs.jsonl`` + ``names.json`` + ``profile.json`` into per-phase tables
(``analysis.json``): kernel time by category, call site, op, layer and layer class (GDN / QSA / MTP; the MoE part
split resident / host-routed or streamed), CCL, and each read window's device span and idle gaps.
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

CHECKPOINT = Path(os.environ.get("QWEN38_CHECKPOINT", "/data/models/Qwen3.8-Flash-Next"))
CACHE_ROOT = Path(os.environ.get("QWEN38_CACHE_ROOT", "/data/models/qwen38-cache"))
ACCEPTANCE = Path(__file__).resolve().parent / "acceptance" / "greedy-prompts.jsonl"
MARKER = "qwen38_flash_next/ttnn/"
# Generic helper modules: a call site inside them is attributed to their caller.
PASS_THROUGH_MODULES = ("fused/program", "fused/registry", "contracts")
# Generic helper functions in model modules: attributed to their caller (the prefill slab linear serves the GDN / QSA
# projections, the router, the shared expert and the gated-residual low-rank linears alike).
PASS_THROUGH_FUNCTIONS = ("decode_matmul:prefill_linear",)
PROFILER_ANALYSIS = "DEVICE KERNEL DURATION [ns]"
PROFILER_DEVICE_ID_BITS = 10
PROFILER_OP_ID_MASK = (1 << 31) - 1
GLITCH_NS = 1_000_000_000  # a single-chip program record above 1 s is a profiler glitch


def _log(event: str, **values: Any) -> None:
    print(json.dumps({"t": round(time.time(), 3), "event": event, **values}, default=str), flush=True)


LONG_PROMPTS: Path | None = None  # --long-prompts: a tools/m4/make_long_prompts.py file; its labels are prompt names


def acceptance_record(name: str) -> dict[str, Any]:
    if LONG_PROMPTS is not None:
        for record in json.loads(LONG_PROMPTS.read_text()):
            if record["label"] == name:
                return record
    for line in ACCEPTANCE.read_text().splitlines():
        record = json.loads(line)
        if record["prompt"] == name:
            return record
    raise KeyError(name)


def base_program_id(runtime_id: int) -> int:
    return (runtime_id & PROFILER_OP_ID_MASK) >> PROFILER_DEVICE_ID_BITS


# ----------------------------------------------------------------------------------------------------- call recording


def call_context(frame) -> tuple[str, str, str | None, str | None]:
    """(site, innermost model frame, fused kernel module, decoder layer "ns:index:TYPE") of a ttnn call's frame."""

    site = inner = fused = layer = None
    while frame is not None:
        path = frame.f_code.co_filename
        if MARKER in path:
            module = path.split(MARKER, 1)[1].removesuffix(".py").removesuffix("/__init__")
            name = f"{module}:{frame.f_code.co_name}"
            if inner is None:
                inner = name
            if site is None and not module.startswith(PASS_THROUGH_MODULES) and name not in PASS_THROUGH_FUNCTIONS:
                site = name
            if fused is None and module.startswith("fused/") and not module.startswith(PASS_THROUGH_MODULES):
                fused = module.split("/")[1]
            if layer is None:
                # the decoder layer: a method's ``self`` or a body function's ``layer`` (the MTP verify / draft walks)
                owner = frame.f_locals.get("self")
                if owner is None or type(owner).__name__ != "Qwen38TTNNDecoderLayer":
                    owner = frame.f_locals.get("layer")
                if owner is not None and type(owner).__name__ == "Qwen38TTNNDecoderLayer":
                    layer_type = getattr(owner.layer_type, "name", str(owner.layer_type))
                    layer = f"{getattr(owner.namespace, 'value', owner.namespace)}:{owner.layer_index}:{layer_type}"
        frame = frame.f_back
    return site or inner or "?", inner or "?", fused, layer


SHAPE_OPS = ("linear", "matmul", "sdpa", "moe_compute")  # ops whose operand shapes / dtypes the recorder keeps


def operand_shapes(args, kwargs) -> list:
    """[(padded shape, dtype)] of a call's tensor operands (positional, then keyword), for FLOP / byte estimates."""

    out = []
    for value in list(args) + list(kwargs.values()):
        shape = getattr(value, "padded_shape", None)
        if shape is None:
            continue
        try:
            out.append([[int(v) for v in shape], str(getattr(value, "dtype", "?")).rsplit(".", 1)[-1]])
        except Exception:  # noqa: BLE001
            continue
    return out


class CallRecorder:
    """While active: every top-level ttnn operation's name, call context and the device operation ids it used (the
    programs' runtime ids in the device profiler). ``on_top_level`` runs after each top-level call (the eager reads)."""

    def __init__(self) -> None:
        import ttnn

        self.ttnn = ttnn
        self.names: dict[int, tuple] = {}
        self.depth = 0
        self.on_top_level = None
        self._original = None

    def __enter__(self):
        from ttnn import decorators

        cls = decorators.FastOperation
        original = cls.__call__
        recorder = self
        get_id = self.ttnn._ttnn.get_device_operation_id

        def call(operation, *args, **kwargs):
            before = get_id()
            recorder.depth += 1
            try:
                return original(operation, *args, **kwargs)
            finally:
                recorder.depth -= 1
                after = get_id()
                if after > before:
                    context = None
                    for runtime_id in range(before, after):
                        if runtime_id not in recorder.names:  # nested ops record first: the innermost name wins
                            if context is None:
                                context = (operation.python_fully_qualified_name, *call_context(sys._getframe(1)))
                                if any(word in context[0] for word in SHAPE_OPS):
                                    context = (*context, operand_shapes(args, kwargs))
                            recorder.names[runtime_id] = context
                if recorder.depth == 0 and recorder.on_top_level is not None:
                    recorder.on_top_level(after)

        self._original = original
        cls.__call__ = call
        return self

    def __exit__(self, *exc) -> None:
        from ttnn import decorators

        decorators.FastOperation.__call__ = self._original
        self._original = None


class DeviceProfileCollector:
    """Reads the device profiler after every replayed segment (hooked into the segment replayer) and every
    ``read_every`` eager device operations, and appends each program's per-chip timing to ``programs.jsonl``."""

    def __init__(self, mesh, out: Path, read_every: int) -> None:
        import ttnn

        self.ttnn = ttnn
        self.mesh = mesh
        # the originals: the replay loop's guard rebinds ttnn.synchronize_device (a profiled run synchronizes anyway)
        self.synchronize = ttnn.synchronize_device
        self.read_profiler = ttnn.ReadDeviceProfiler
        self.latest = ttnn.get_latest_programs_perf_data
        self.file = open(out / "programs.jsonl", "w")
        self.read_every = int(read_every)
        self.phase = "open"
        self.reads = 0
        self.programs = 0
        self.last_id = None
        self.trace_labels: dict[int, tuple[str, int]] = {}
        self.read_ns = 0
        self.active = False
        self.dirty = False
        self.seen: set[tuple] = set()
        # per_step (W31, --read-at-step): read only before a trace's segment 0 is enqueued (once per decode step), so
        # a read window is one whole step as it really ran (host-routed cuts, dispatch gaps) instead of one segment
        self.per_step = False
        self.pending = False
        self.on_phase = None

    def set_phase(self, phase: str) -> None:
        if self.dirty or self.pending:
            self.flush("phase-change")
        self.phase = phase
        if self.on_phase is not None:
            self.on_phase()  # e.g. the call names so far (a run stopped by its guard keeps them)

    def flush(self, window: str, label: str | None = None, segment: int | None = None) -> None:
        if not self.active:
            return
        started = time.perf_counter_ns()
        self.dirty = False
        self.pending = False
        self.synchronize(self.mesh)
        self.read_profiler(self.mesh)
        self.reads += 1
        count = 0
        for chip, entries in (self.latest() or {}).items():
            for program in entries:
                uid = program.program_execution_uid
                result = program.program_analyses_results.get(PROFILER_ANALYSIS)
                if result is None:
                    continue
                key = (int(chip), int(uid.runtime_id), int(uid.trace_id), int(uid.trace_id_counter), int(result.start_timestamp))
                if key in self.seen:  # a chip without new programs repeats its previous read's set
                    continue
                self.seen.add(key)
                trace_id = int(uid.trace_id)
                known = self.trace_labels.get(trace_id)
                record = {
                    "r": self.reads,
                    "p": self.phase,
                    "w": window,
                    "c": int(chip),
                    "id": base_program_id(int(uid.runtime_id)),
                    "t": trace_id if trace_id < (1 << 63) else None,
                    "n": int(uid.trace_id_counter) if int(uid.trace_id_counter) < (1 << 63) else None,
                    "s": int(result.start_timestamp),
                    "e": int(result.end_timestamp),
                    "d": int(result.duration),
                    "k": int(program.core_count),
                }
                if known is not None:
                    record["L"], record["g"] = known
                elif label is not None:
                    record["L"], record["g"] = label, segment
                self.file.write(json.dumps(record) + "\n")
                count += 1
        self.programs += count
        self.read_ns += time.perf_counter_ns() - started

    def eager_hook(self, current_id: int) -> None:
        if not self.active:
            return
        self.dirty = True
        if self.last_id is None:
            self.last_id = current_id
        if current_id - self.last_id >= self.read_every:
            self.flush("eager")
            self.last_id = current_id

    def hook_replayer(self, replayer) -> None:
        """Wrap the replayer: each segment enqueue is followed by a synchronize and a profiler read."""

        collector = self
        original_run = replayer.run
        original_enqueue = replayer._enqueue

        def run(trace, start=0, **kwargs):
            for index, trace_id in enumerate(trace.trace_ids):
                collector.trace_labels[int(trace_id)] = (trace.label, index)
            return original_run(trace, start, **kwargs)

        def enqueue(trace_id):
            if collector.per_step:
                label, segment = collector.trace_labels.get(int(trace_id), ("?", None))
                if segment == 0 and (collector.dirty or collector.pending):
                    collector.flush("step")
                original_enqueue(trace_id)
                collector.pending = collector.active
                collector.last_id = None
                return
            if collector.dirty:
                collector.flush("eager-before-replay")  # eager programs before the segment: their own window
            original_enqueue(trace_id)
            label, segment = collector.trace_labels.get(int(trace_id), ("?", None))
            collector.flush("segment", label, segment)
            collector.last_id = None

        replayer.run = run
        replayer._enqueue = enqueue

    def close(self) -> None:
        self.file.close()


# ------------------------------------------------------------------------------------------------- host-side timing


def segments_cut_trace_summary(records):
    from models.demos.blackhole.qwen38_flash_next.ttnn.segments import cut_trace_summary

    return cut_trace_summary(records)


class CutRecorder:
    """Per host-routed cut: the replayer's read / routed / image / write deltas with the cut's layer and rows."""

    def __init__(self, replayer) -> None:
        self.replayer = replayer
        self.cuts: list[tuple[int, int, int, int, int, int]] = []
        original = replayer.service_host_routed

        def service(cut, *, read_cq_id=None):
            counters = replayer.counters
            before = (counters.read_ns, counters.routed_ns, counters.image_ns, counters.write_ns)
            original(cut, read_cq_id=read_cq_id)
            after = (counters.read_ns, counters.routed_ns, counters.image_ns, counters.write_ns)
            self.cuts.append((int(cut.layer), int(cut.rows), *(b - a for a, b in zip(before, after))))

        replayer.service_host_routed = service

    def reset(self) -> None:
        self.cuts.clear()

    def summary(self, units: int) -> dict[str, Any]:
        units = max(1, units)
        by_layer: dict[int, list[float]] = defaultdict(lambda: [0, 0, 0, 0, 0])
        by_rows: dict[int, list[float]] = defaultdict(lambda: [0, 0, 0, 0, 0])
        for layer, rows, read, routed, image, write in self.cuts:
            for table, key in ((by_layer, layer), (by_rows, rows)):
                entry = table[key]
                entry[0] += 1
                entry[1] += read
                entry[2] += routed
                entry[3] += image
                entry[4] += write

        def rows_of(table):
            return {
                str(key): {
                    "cuts": count,
                    "read_us_per_cut": round(read / count / 1e3, 1),
                    "routed_us_per_cut": round(routed / count / 1e3, 1),
                    "image_us_per_cut": round(image / count / 1e3, 1),
                    "write_us_per_cut": round(write / count / 1e3, 1),
                }
                for key, (count, read, routed, image, write) in sorted(table.items())
            }

        total = [sum(cut[i] for cut in self.cuts) for i in range(2, 6)]
        return {
            "cuts": len(self.cuts),
            "per_unit_ms": {
                name: round(value / 1e6 / units, 3) for name, value in zip(("read", "routed", "image", "write"), total)
            },
            "by_layer": rows_of(by_layer),
            "by_rows": rows_of(by_rows),
        }


class RoutedByRows:
    """The CPU MoE per call by row count, with the distinct experts each call reads (bytes from host memory)."""

    def __init__(self, inner, defer=None) -> None:
        self.inner = inner
        # D43: the replayer's ``defer``: the packed cut's record (an ids copy) runs after the next segment's enqueue,
        # as the serve's own cut bookkeeping does, so the tool's cuts cost what the serve's do
        self.defer = defer
        self.counters = inner.counters
        self.table: dict[int, list[int]] = {}
        # D12: the distinct-expert count (``unique()``, ~20-25 us) used to run inside the cut, on the critical path
        # (D11: it inflated each cut's "routed" time and the walls). Only a copy of the indices is taken in the cut;
        # the count is folded in at ``summary`` / ``clear``.
        self.pending: list[tuple[int, Any]] = []

    def record(self, rows: int, elapsed: int, indices) -> None:
        entry = self.table.setdefault(rows, [0, 0, 0])
        entry[0] += 1
        entry[1] += elapsed
        self.pending.append((rows, indices.detach().clone()))

    def fold(self) -> None:
        for rows, indices in self.pending:
            self.table[rows][2] += int(indices.reshape(-1).unique().numel())
        self.pending.clear()

    def clear(self) -> None:
        self.table.clear()
        self.pending.clear()

    def __call__(self, layer, hidden, indices, scores, out=None):
        started = time.perf_counter_ns()
        result = self.inner(layer, hidden, indices, scores, out=out)
        elapsed = time.perf_counter_ns() - started
        self.record(int(hidden.shape[0]), elapsed, indices)
        return result

    def packed(self, layer, bits, rows, out, during=None):
        """The replayer's no-unpack cut (D11), recorded like a call."""

        from models.demos.blackhole.qwen38_flash_next.ttnn.hybrid import packed_host_routed
        from models.demos.blackhole.qwen38_flash_next.ttnn.moe import HIDDEN_SIZE, TOP_K

        started = time.perf_counter_ns()
        result = packed_host_routed(self.inner, layer, bits, rows, out, during=during)
        elapsed = time.perf_counter_ns() - started

        def record() -> None:
            # D13: only a copy of the ids in the cut; the distinct count is folded in at summary time (as ``record``)
            self.record(int(rows), elapsed, bits.reshape(int(rows), -1)[:, HIDDEN_SIZE + TOP_K : HIDDEN_SIZE + 2 * TOP_K])

        if self.defer is None:
            record()
        else:
            self.defer(record)
        return result

    def summary(self, expert_bytes: int) -> dict[str, Any]:
        RoutedByRows.fold(self)
        return {
            str(rows): {
                "calls": calls,
                "ms_per_call": round(ns / 1e6 / calls, 4),
                "distinct_experts_per_call": round(distinct / calls, 2),
                "host_gb_read_per_call": round(distinct / calls * expert_bytes / 1e9, 4),
                "gb_per_s_while_computing": round(distinct * expert_bytes / ns, 1) if ns else None,
            }
            for rows, (calls, ns, distinct) in sorted(self.table.items())
        }


class NoRouted:
    """RoutedByRows' counters for an owner with no host-routed experts (all resident)."""

    class _Counters:
        per_layer_ns: dict[int, int] = {}

        def reset(self) -> None:
            return None

        def snapshot(self) -> dict[str, Any]:
            return {}

    def __init__(self) -> None:
        self.counters = NoRouted._Counters()

    def clear(self) -> None:
        return None

    def summary(self, expert_bytes: int) -> dict[str, Any]:
        return {}


class PhaseTimer:
    """Wall time of named host calls (wrapped in place): the MTP request's fixed pieces (prompt tail step, snapshot,
    the mode switches, the bootstrap pass, the settle). Nested wraps each count their own time."""

    def __init__(self) -> None:
        self.ns: dict[str, int] = defaultdict(int)
        self.calls: dict[str, int] = defaultdict(int)

    def wrap(self, owner: Any, attribute: str, label: str) -> None:
        original = getattr(owner, attribute)

        def timed(*args, **kwargs):
            started = time.perf_counter_ns()
            try:
                return original(*args, **kwargs)
            finally:
                self.ns[label] += time.perf_counter_ns() - started
                self.calls[label] += 1

        setattr(owner, attribute, timed)

    def reset(self) -> None:
        self.ns.clear()
        self.calls.clear()

    def summary(self) -> dict[str, Any]:
        return {label: {"ms": round(ns / 1e6, 3), "calls": self.calls[label]} for label, ns in sorted(self.ns.items())}


class CpuSampler:
    """/proc/stat CPU busy share and this process's threads' CPU time between ``start`` and ``stop``."""

    @staticmethod
    def _stat() -> tuple[int, int]:
        fields = [int(value) for value in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
        idle = fields[3] + fields[4]
        return sum(fields), idle

    def start(self) -> None:
        self.wall = time.perf_counter()
        self.total, self.idle = self._stat()
        self.process = os.times()

    def stop(self) -> dict[str, Any]:
        wall = time.perf_counter() - self.wall
        total, idle = self._stat()
        process = os.times()
        busy = (total - self.total) - (idle - self.idle)
        cpu_seconds = (process.user - self.process.user) + (process.system - self.process.system)
        return {
            "wall_s": round(wall, 3),
            "machine_busy_share": round(busy / max(1, total - self.total), 3),
            "process_cpu_s": round(cpu_seconds, 3),
            "process_cores_busy": round(cpu_seconds / wall, 2) if wall else None,
        }


# ---------------------------------------------------------------------------------------------------------- phases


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
    )
    from models.demos.blackhole.qwen38_flash_next.ttnn import hybrid as hybrid_module
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE

    if TP_SIZE == 4:
        raise SystemExit("the hybrid profile runs at QWEN38_TP=1 or 2")
    profiled = args.profile
    if profiled and os.environ.get("TT_METAL_DEVICE_PROFILER") != "1":
        raise SystemExit("--profile needs TT_METAL_DEVICE_PROFILER=1 (and MID_RUN_DUMP / CPP_POST_PROCESS) at start")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "tp": TP_SIZE,
        "mtp": args.mtp,
        "profiled": profiled,
        "args": vars(args),
        "env": {k: v for k, v in os.environ.items() if k.startswith(("QWEN38_", "TT_METAL_", "OMP_"))},
        "load_start": os.getloadavg(),
    }

    def save() -> None:
        (out / "profile.json").write_text(json.dumps(report, indent=1, default=str))

    started = time.monotonic()
    profile_name = f"p150-x2-tp{TP_SIZE}"
    profile, _ = resolve_route(hardware_profiles.resolve_hardware_profile(profile_name))
    identity = runtime_admission.checkout_identity()
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chain_build import cache_layout

    # the launcher's layout for the active model (the first model's paths unchanged)
    layout = cache_layout(CACHE_ROOT, f"c{args.allocated_context}-{profile_name}")
    prepared = prepare_live_decode(
        checkpoint_root=CHECKPOINT,
        component_cache_root=layout["component_cache_root"],
        routed_bf4_scratch_root=layout["routed_bf4_scratch_root"],
        model_io_cache_root=layout["model_io_cache_root"],
        tt_metal_sha=identity["tt_metal_sha"],
        runtime_extension=Path(identity["extension"]),
        runtime_sha256=identity["extension_sha256"],
        allocated_context=args.allocated_context,
        physical_ids=profile.route,
        marker=lambda phase: _log("phase", phase=phase),
    )
    from models.demos.blackhole.qwen38_flash_next.config import DIMS

    # the chat template is pinned for the first model; the prefill / decode phases here run on token ids
    template = Qwen38OfficialChatTemplate(CHECKPOINT) if DIMS.manifest.reference_dims else None
    # --chunks-only: the chain without the streamed prefill, slabs or 128-row chunks (32-row chunk traces only)
    mesh, _topology = open_partition_b_mesh(lambda phase: None, profile, command_queues=1 if args.chunks_only else 2)
    chain = None
    recorder = CallRecorder() if profiled else None
    collector = None
    try:
        if recorder is not None:
            recorder.__enter__()
        open_started = time.monotonic()
        mtp = args.mtp or None
        # the server's chain: `--sampling` (the launcher's default), `--mtp K` (split verify, early PLE rows, host
        # sampler), the streamed prefill on cq 1 with the default slab forms, the 128-row chunks
        chain = construct_chain(
            prepared,
            mesh,
            marker=lambda phase: _log("phase", phase=phase),
            chunked_prefill=True,
            sampling=True,
            long_chunks=not args.chunks_only,
            slab_rows=None if args.chunks_only else (hybrid_slab_rows() or None),
            mtp=mtp,
            device_sampler=mtp is None,
            mtp_sampled=mtp is not None,
            mtp_ple_early=mtp is not None,
            streamed_prefill_cq=None if args.chunks_only else 1,
        )
        report["startup"] = {
            "chain_open_seconds": round(chain.open_seconds, 2),
            "construct_and_open_seconds": round(time.monotonic() - open_started, 1),
            "since_process_start_seconds": round(time.monotonic() - started, 1),
            "program_cache_entries": chain.program_cache_entries,
        }
        report["residency"] = chain.expert_residency
        _log("chain_open", **report["startup"], resident=chain.expert_residency.get("resident"))
        save()
        session = Qwen38ChatSession(chain, template, prefill_mode="chunked")
        experts = chain.construction.builder.expert_streamer
        replayer = chain.segment_replayer
        if replayer.cut_trace is not None:  # D13: QWEN38_CUT_TRACE=1
            cpu_engine = getattr(experts, "cpu", None)
            replayer.cut_trace_kernel = lambda: getattr(cpu_engine, "last_call_ns", (0, 0))
        cut_recorder = CutRecorder(replayer)
        if getattr(experts, "routed", None) is not None:
            routed = RoutedByRows(experts.routed, defer=getattr(replayer, "defer", None))
            experts.routed = routed
        else:
            routed = NoRouted()  # the all-resident experts (ttnn/resident_experts.py): no CPU MoE
        expert_bytes = hybrid_module.EXPERT_GROUP_BYTES * hybrid_module.EXPERT_GROUPS // 512 * TP_SIZE
        report["expert_bytes_host"] = expert_bytes
        pass_segments: dict[str, int] = {}
        pass_marks: list[tuple[int, int]] = []  # (perf_counter_ns at each pass record, the pass's timed segments)
        if chain.mtp is not None:
            record_pass = chain.mtp.record

            def record(pass_record):
                for name, value in pass_record.segments_ns.items():
                    pass_segments[name] = pass_segments.get(name, 0) + value
                pass_marks.append((time.perf_counter_ns(), sum(pass_record.segments_ns.values())))
                return record_pass(pass_record)

            chain.mtp.record = record
        phase_timer = PhaseTimer()
        if chain.mtp is not None:
            from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2

            for owner, attribute, label in (
                (session, "_prefill", "prompt_tail_prefill"),
                (session, "_forced_step", "forced_step"),
                (chain, "capture_prompt_snapshot", "snapshot_capture"),
                (chain, "mtp_enter", "mtp_enter"),
                (mtp_v2, "enter_verify_mode", "enter_verify_mode"),
                (mtp_v2.Qwen38TTNNMTPChain, "bootstrap", "bootstrap"),
                (session, "_mtp_settle", "settle"),
                (mtp_v2, "leave_verify_mode", "leave_verify_mode"),
            ):
                phase_timer.wrap(owner, attribute, label)
        if profiled:
            collector = DeviceProfileCollector(mesh, out, args.read_every)
            collector.per_step = args.read_at_step
            collector.hook_replayer(replayer)
            recorder.on_top_level = collector.eager_hook
            collector.on_phase = lambda: (out / "names.json").write_text(
                json.dumps({str(k): v for k, v in recorder.names.items()})
            )
            ttnn.synchronize_device(mesh)
            ttnn.ReadDeviceProfiler(mesh)  # drop the open's programs
            collector.active = True

        def reset_counters() -> None:
            routed.counters.reset()
            routed.clear()
            replayer.counters.reset()
            if replayer.cut_trace is not None:
                replayer.cut_trace.clear()
            cut_recorder.reset()
            pass_segments.clear()
            pass_marks.clear()
            phase_timer.reset()

        def host_summary(units: int) -> dict[str, Any]:
            return {
                "replayer_per_unit": {k: round(v, 4) for k, v in replayer.counters.per(units).items()},
                "cuts": cut_recorder.summary(units),
                "cpu_moe": routed.counters.snapshot(),
                "cpu_moe_per_layer_ms": {
                    str(layer): round(ns / 1e6 / max(1, units), 4)
                    for layer, ns in sorted(routed.counters.per_layer_ns.items())
                },
                "cpu_moe_by_rows": routed.summary(expert_bytes),
                **(
                    {"cut_trace": segments_cut_trace_summary(replayer.cut_trace)}
                    if replayer.cut_trace is not None
                    else {}
                ),
            }

        if args.document is not None:
            document = [int(token) for token in json.loads(args.document.read_text())]
        else:
            document = [int(token) for token in acceptance_record("document")["prompt_token_ids"]]

        if "decode" in args.phases:
            runs = []
            jobs = [(name, rep, None) for name in args.prompts for rep in range(1 if profiled else args.decode_reps)]
            # --sampled-seeds: the same prompts again as seeded sampled requests (the card's non-thinking profile)
            jobs += [(name, 0, seed) for seed in args.sampled_seeds for name in (args.sampled_prompts or args.prompts)]
            for name, rep, seed in jobs:
                sampling = None
                if seed is not None:
                    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_sampling import (
                        Qwen38SamplingParameters,
                        Qwen38SamplingRequest,
                    )

                    sampling = Qwen38SamplingRequest(Qwen38SamplingParameters.official_non_thinking(seed=seed))
                prompt = [int(token) for token in acceptance_record(name)["prompt_token_ids"]]
                if collector is not None:
                    collector.set_phase(f"decode-prefill-{name}")
                    if args.unprofiled_prefill:
                        collector.active = False
                session.reset()
                first = session.complete(prompt, 1, stop_ids=(), prefill_mode="chunked")
                if collector is not None and args.unprofiled_prefill:
                    # drop the prefill's records (a long prompt overflows the profiler buffers anyway)
                    ttnn.synchronize_device(mesh)
                    ttnn.ReadDeviceProfiler(mesh)
                    collector.dirty = False
                    collector.last_id = None
                    collector.active = True
                reset_counters()
                if collector is not None:
                    collector.set_phase(f"decode-{name}")
                sampler = CpuSampler()
                load = os.getloadavg()
                sampler.start()
                wall_started = time.perf_counter_ns()
                completion = session.complete(
                    prompt + first.token_ids,
                    args.steps if not profiled else args.profile_steps,
                    stop_ids=(),
                    sampling=sampling,
                )
                wall_ended = time.perf_counter_ns()
                wall_ms = (wall_ended - wall_started) / 1e6
                cpu = sampler.stop()
                tokens = len(completion.token_ids)
                entry: dict[str, Any] = {
                    "prompt": name,
                    "rep": rep,
                    "seed": seed,
                    "tokens": tokens,
                    "load": load,
                    "wall_ms_per_token": wall_ms / tokens,
                    "decode_ms_per_token": 1000 / completion.tokens_per_second if completion.tokens_per_second else None,
                    "mtp": completion.mtp,
                    "cpu": cpu,
                    "first_token": list(first.token_ids),
                    "token_ids": list(completion.token_ids),
                    **host_summary(tokens),
                }
                if sampling is not None:
                    probabilities = sampling.mtp.acceptance_probabilities
                    entry["sampled_drafting"] = {
                        "verdict": sampling.mtp_drafting,
                        "passes": sampling.mtp.passes,
                        "accepted_drafts": sampling.mtp.accepted_drafts,
                        "acceptance_probability_mean": (
                            sum(probabilities) / len(probabilities) if probabilities else None
                        ),
                        "acceptance_probabilities": len(probabilities),
                    }
                if phase_timer.ns:
                    entry["request_phases"] = phase_timer.summary()
                if pass_segments:
                    passes = (completion.mtp or {}).get("passes") or 1
                    entry["pass_segments_ms_per_pass"] = {
                        name: round(value / 1e6 / passes, 3) for name, value in sorted(pass_segments.items())
                    }
                if len(pass_marks) >= 2:
                    # the wall split by pass records: the request's start (prompt tail, mode switch, the bootstrap
                    # pass), each later pass's interval and its part outside the pass's timed segments, the settle
                    intervals = [b[0] - a[0] for a, b in zip(pass_marks, pass_marks[1:])]
                    untimed = [interval - mark[1] for interval, mark in zip(intervals, pass_marks[1:])]

                    def median_ms(values):
                        return round(sorted(values)[len(values) // 2] / 1e6, 3)

                    entry["pass_timeline_ms"] = {
                        "start_to_first_record": round((pass_marks[0][0] - wall_started) / 1e6, 3),
                        "first_pass_segments": round(pass_marks[0][1] / 1e6, 3),
                        "later_passes": len(intervals),
                        "interval_mean": round(sum(intervals) / len(intervals) / 1e6, 3),
                        "interval_median": median_ms(intervals),
                        "untimed_mean": round(sum(untimed) / len(untimed) / 1e6, 3),
                        "untimed_median": median_ms(untimed),
                        "last_record_to_end": round((wall_ended - pass_marks[-1][0]) / 1e6, 3),
                    }
                runs.append(entry)
                _log("decode", **{k: entry[k] for k in ("prompt", "rep", "seed", "tokens", "wall_ms_per_token", "mtp", "cpu")})
            report["decode"] = runs
            save()
            if args.cprofile_decode and not profiled:
                # one more decode of the first prompt under cProfile: where the host time of the loop goes (cProfile
                # inflates Python-heavy parts; use it to rank, not to time)
                import cProfile
                import io
                import pstats

                prompt = [int(token) for token in acceptance_record(args.prompts[0])["prompt_token_ids"]]
                session.reset()
                first = session.complete(prompt, 1, stop_ids=(), prefill_mode="chunked")
                profiler = cProfile.Profile()
                wall_started = time.perf_counter_ns()
                profiler.enable()
                completion = session.complete(prompt + first.token_ids, args.steps, stop_ids=())
                profiler.disable()
                wall_ms = (time.perf_counter_ns() - wall_started) / 1e6
                listing = {}
                for key in ("tottime", "cumulative"):
                    buffer = io.StringIO()
                    pstats.Stats(profiler, stream=buffer).sort_stats(key).print_stats(args.cprofile_top)
                    listing[key] = buffer.getvalue()
                report["decode_cprofile"] = {
                    "prompt": args.prompts[0],
                    "tokens": len(completion.token_ids),
                    "mtp": completion.mtp,
                    "wall_ms": round(wall_ms, 2),
                    **listing,
                }
                (out / "decode_cprofile.txt").write_text(listing["tottime"] + "\n\n" + listing["cumulative"])
                profiler.dump_stats(str(out / "decode_cprofile.pstats"))
                _log("decode_cprofile", wall_ms=round(wall_ms, 2), tokens=len(completion.token_ids))
                save()
            if not profiled and "devtime" in args.phases:
                for index, name in enumerate(args.prompts if args.devtime_all_prompts else args.prompts[:1]):
                    prompt = [int(token) for token in acceptance_record(name)["prompt_token_ids"]]
                    key = "devtime" if index == 0 else f"devtime-{name}"
                    report[key] = device_time(chain, session, prompt, replays=args.replays)
                    report[key]["prompt"] = name
                    _log("devtime", **{k: v for k, v in report[key].items() if k not in ("segments", "mtp")})
                    save()

        if "chunk" in args.phases:
            entries = []
            server_runner = chain.prefill_runner
            forced_runner = None
            if args.chunk_force and getattr(server_runner, "streamer", None) is not None:
                # the pass-major chunk driver at every length (the server streams from ``min_rows`` rows): a second
                # runner over the same streamer with an unreachable threshold, swapped in for the chunk phase only
                from models.demos.blackhole.qwen38_flash_next.ttnn.streamed_prefill import streamed_prefill_runner

                forced_runner = streamed_prefill_runner(server_runner.streamer, min_rows=1 << 30)
                forced_runner.pass_costs = server_runner.pass_costs
            for length in args.chunk_lengths:
                tokens = (document * (length // len(document) + 1))[:length]
                chain.prefill_runner = (
                    forced_runner if forced_runner is not None and length >= server_runner.min_rows else server_runner
                )
                for rep in range(1 if profiled else args.chunk_reps):
                    session.reset()
                    reset_counters()
                    if collector is not None:
                        collector.set_phase(f"chunk-{length}")
                    sampler = CpuSampler()
                    load = os.getloadavg()
                    sampler.start()
                    completion = session.complete(tokens, 1, stop_ids=(), prefill_mode="chunked")
                    cpu = sampler.stop()
                    entry = {
                        "prompt_tokens": length,
                        "rep": rep,
                        "load": load,
                        "ttft_seconds": completion.ttft_seconds,
                        "prefill_seconds": completion.prefill_seconds,
                        "chunks_32": completion.prefill_chunks,
                        "chunks_128": completion.prefill_long_chunks,
                        "slabs": completion.prefill_slabs,
                        "pipelined": getattr(completion, "prefill_pipelined", False),
                        "forced": completion.prefill_forced_tokens,
                        "streamed": getattr(chain.prefill_runner, "last_stats", None) is not None,
                        "cpu": cpu,
                        **host_summary(1),
                    }
                    entries.append(entry)
                    _log("chunk", **{k: entry[k] for k in ("prompt_tokens", "rep", "ttft_seconds", "chunks_32", "chunks_128", "cpu")})
            chain.prefill_runner = server_runner
            report["chunk"] = entries
            save()

        if "streamed" in args.phases:
            report["streamed"] = run_streamed(args, session, chain, document, collector, profiled)
            save()
    finally:
        if collector is not None:
            try:
                collector.flush("end")
            except BaseException as error:  # noqa: BLE001
                _log("profiler_final_read_failed", error=repr(error))
            collector.active = False
            report["profiler"] = {
                "reads": collector.reads,
                "programs": collector.programs,
                "read_seconds": round(collector.read_ns / 1e9, 1),
            }
            collector.close()
        if recorder is not None:
            recorder.__exit__()
            (out / "names.json").write_text(json.dumps({str(k): v for k, v in recorder.names.items()}))
        if chain is not None:
            try:
                chain.close()
            except BaseException as error:  # noqa: BLE001
                _log("chain_close_failed", error=repr(error))
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
        report["total_seconds"] = round(time.monotonic() - started, 1)
        report["load_end"] = os.getloadavg()
        save()


def device_time(chain, session, prompt, *, replays: int) -> dict[str, Any]:
    """A decode step's segments (each residue's) back to back without servicing the cuts: the device time of a step
    with no host work in it; then each segment alone, blocking. Leaves stale routed sums: the session is reset."""

    import ttnn

    mesh = chain.mesh
    session.reset()
    session.complete(prompt, 2, stop_ids=(), prefill_mode="chunked")
    ttnn.synchronize_device(mesh)
    result: dict[str, Any] = {"replays": replays}
    steps = []
    for capture in chain.segment_captures:
        trace_ids = capture.trace.trace_ids
        for trace_id in trace_ids:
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
        for _ in range(max(3, replays // 2)):
            begun = time.perf_counter_ns()
            ttnn._ttnn_execute_trace(mesh, trace_id, cq_id=0, blocking=True)
            samples.append((time.perf_counter_ns() - begun) / 1e6)
        cut = capture.trace.cuts[index] if index < len(capture.trace.cuts) else None
        per_segment.append(
            {"segment": index, "ends_at": None if cut is None else cut.label, "blocking_ms_median": sorted(samples)[len(samples) // 2]}
        )
    result["segments"] = per_segment
    if chain.mtp is not None:
        # the MTP bodies' segments back to back (verify: the fused greedy form; draft): their device time per pass
        mtp_times = {}
        for name in ("verify", "draft", "commit"):
            handle = _mtp_handle(chain.mtp, name)
            if handle is None:
                continue
            trace_ids = list(handle.trace_ids)
            for trace_id in trace_ids:
                ttnn._ttnn_execute_trace(mesh, trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            begun = time.perf_counter_ns()
            for _ in range(replays):
                for trace_id in trace_ids:
                    ttnn._ttnn_execute_trace(mesh, trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            mtp_times[name] = {"segments": len(trace_ids), "ms": (time.perf_counter_ns() - begun) / 1e6 / replays}
        result["mtp"] = mtp_times
    session.reset()
    return result


def _mtp_handle(mtp, name: str):
    """The MTP chain's segmented handle of a body (``verify`` = the fused greedy verify ``verify_first``), or None."""

    traces = getattr(mtp, "traces", None)
    attribute = {"verify": "verify_first", "draft": "draft", "commit": "commit"}[name]
    value = getattr(traces, attribute, None)
    return value if hasattr(value, "trace_ids") else None


def run_streamed(args, session, chain, document, collector, profiled) -> list[dict[str, Any]]:
    """Long prompts through the streamed prefill: TTFT (``complete`` of one token) and the runner's statistics,
    ``--streamed-reps`` times; then (not profiled) once in the runner's profile mode."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import streamed_prefill as streamed_module

    model = chain.built_target.model
    layer_types = {layer.layer_index: layer.layer_type.name for layer in model.layers}
    entries = []

    def one(length: int, rep, mode: str) -> dict[str, Any]:
        tokens = (document * (length // len(document) + 1))[:length]
        session.reset()
        if collector is not None:
            collector.set_phase(f"streamed-{length}")
        sampler = CpuSampler()
        load = os.getloadavg()
        sampler.start()
        completion = session.complete(tokens, 1, stop_ids=(), prefill_mode="chunked")
        cpu = sampler.stop()
        stats = chain.prefill_runner.last_stats
        entry: dict[str, Any] = {
            "prompt_tokens": length,
            "rep": rep,
            "mode": mode,
            "load": load,
            "ttft_seconds": completion.ttft_seconds,
            "prefill_seconds": completion.prefill_seconds,
            "cpu": cpu,
            "scope": chain.last_prefill_scope,
        }
        if stats is not None:
            entry["summary"] = stats.summary()
            entry["layers"] = [
                [t.layer_index, layer_types.get(t.layer_index, "MTP"), t.resident, round(t.enqueue_ms, 3),
                 round(t.upload_ms, 3), None if t.device_ms is None else round(t.device_ms, 3)]
                for t in stats.layers
            ]
            entry["uploads"] = [
                [u.namespace, u.layer_index, u.slot_set, u.bytes_per_device, round(u.host_ms, 3)]
                for u in chain.prefill_runner.streamer.uploads
            ] if hasattr(chain.prefill_runner.streamer, "uploads") else None
        _log("streamed", **{k: v for k, v in entry.items() if k not in ("layers", "uploads", "scope")})
        return entry

    def at_offset(offset: int, rows: int) -> dict[str, Any]:
        """A ``rows``-row extension prefilled at position ~``offset``: the first ``offset`` tokens are prefilled with
        the profiler's reads off (their records dropped), then the extension runs as a prompt that extends the
        committed ids (the streamed prefill from that position). Wall and runner stats are the extension's only."""

        import ttnn

        stream = (document * ((offset + rows) // len(document) + 2))
        session.reset()
        if collector is not None:
            collector.set_phase(f"offset-warm-{offset}")
            collector.active = False
        warm_started = time.monotonic()
        session.complete(stream[:offset], 1, stop_ids=(), prefill_mode="chunked")
        ttnn.synchronize_device(chain.mesh)
        warm_seconds = time.monotonic() - warm_started
        if collector is not None:
            ttnn.ReadDeviceProfiler(chain.mesh)  # drop the warm prefill's programs
            collector.last_id = None
            collector.dirty = False
            collector.active = True
            collector.set_phase(f"streamed-at{offset}-{rows}")
        committed = list(session.committed)
        tokens = committed + stream[len(committed) : len(committed) + rows]
        # the next device operation id: the profiler keeps 21 bits of it, so the analysis unwraps the phase's
        # program ids against this anchor after a long warm prefill
        first_op_id = int(ttnn._ttnn.get_device_operation_id())
        sampler = CpuSampler()
        load = os.getloadavg()
        sampler.start()
        completion = session.complete(tokens, 1, stop_ids=(), prefill_mode="chunked")
        cpu = sampler.stop()
        stats = chain.prefill_runner.last_stats
        entry: dict[str, Any] = {
            "prompt_tokens": len(tokens), "offset": len(committed), "rows": len(tokens) - len(committed),
            "mode": "offset", "load": load, "warm_seconds": round(warm_seconds, 2), "first_op_id": first_op_id,
            "ttft_seconds": completion.ttft_seconds, "prefill_seconds": completion.prefill_seconds, "cpu": cpu,
            "scope": chain.last_prefill_scope,
        }
        if stats is not None:
            entry["summary"] = stats.summary()
            entry["layers"] = [
                [t.layer_index, layer_types.get(t.layer_index, "MTP"), t.resident, round(t.enqueue_ms, 3),
                 round(t.upload_ms, 3), None if t.device_ms is None else round(t.device_ms, 3)]
                for t in stats.layers
            ]
        _log("streamed_offset", **{k: v for k, v in entry.items() if k not in ("layers", "scope")})
        return entry

    for length in args.streamed_lengths:
        for rep in range(1 if profiled else args.streamed_reps):
            entries.append(one(length, rep, "normal"))
    for offset in args.streamed_offsets:
        entries.append(at_offset(offset, args.offset_rows))
    if not profiled and args.streamed_isolated:
        # the runner's profile mode: a synchronize around every layer and every upload (isolated device times)
        original_init = streamed_module.Qwen38StreamedPrefill.__init__

        def init(self, *a, **kw):
            kw["profile"] = True
            original_init(self, *a, **kw)

        streamed_module.Qwen38StreamedPrefill.__init__ = init
        try:
            for length in args.streamed_lengths:
                entries.append(one(length, 0, "isolated"))
        finally:
            streamed_module.Qwen38StreamedPrefill.__init__ = original_init
    return entries


# --------------------------------------------------------------------------------------------------------- analysis

CCL_OPS = ("all_gather", "reduce_scatter", "all_reduce", "all_to_all", "all_broadcast", "point_to_point")
DATA_MOVEMENT_OPS = (
    "to_memory_config", "to_layout", "concat", "slice", "reshape", "typecast", "copy", "move", "pad", "transpose",
    "permute", "interleaved_to_sharded", "sharded_to_interleaved", "tilize", "untilize", "repeat", "fill", "clone",
    "embedding", "gather", "scatter", "update_cache", "fill_cache", "paged", "indexed_fill", "view", "split",
)


def op_category(op: str, site: str, fused: str | None) -> str:
    short = op.rsplit(".", 1)[-1]
    if fused is not None or short == "generic_op":
        return f"fused:{fused or site.split(':')[0]}"
    if short in ("linear", "matmul"):
        return "linear"
    if "moe_compute" in op:
        return "moe_compute"
    if "rms_norm" in short or "layer_norm" in short:
        return "norm"
    if any(name in short for name in CCL_OPS):
        return "ccl"
    if short in ("topk", "softmax", "argmax", "sampling"):
        return "topk/softmax"
    if any(short.startswith(name) or short == name for name in DATA_MOVEMENT_OPS):
        return "data movement"
    return "eltwise/other"


HEAD_MODULES = ("embedding", "final_mixer")
HEAD_FUSED = ("greedy_tail", "sampler_tail", "position_derive")


def layer_class(layer: str | None, site: str, fused: str | None, residency: dict, phase: str) -> tuple[str, str]:
    """(layer key, class): the MoE part of a decoder layer (moe sites, fused MoE kernels) split resident / CPU-routed
    (decode, chunk prefill) or streamed (the streamed prefill)."""

    if site.split(":")[0] in HEAD_MODULES or fused in HEAD_FUSED:
        # the model's own ops (embedding, LM head, final mixer, sampling): a body that walks the layers keeps its loop
        # variable ``layer`` bound after the loop, so the frame walk can name the last layer for the head after it
        return "model", "model (embed / PLE / LM head / sampling)"
    if layer is None:
        module = site.split(":")[0]
        if module in ("qsa", "gdn"):  # per-layer inputs derived outside a layer's frames (e.g. QSA chunk inputs)
            return "?", f"{module.upper()} attn"
        return "model", "model (embed / PLE / LM head / sampling)"
    namespace, index, kind = layer.split(":")
    index = int(index)
    flat = 48 if namespace == "mtp" else index
    key = "MTP" if namespace == "mtp" else f"{index:02d}"
    module = site.split(":")[0]
    moe = module == "moe" or (fused in ("router_tail", "shared_expert", "moe_post", "moe_dense"))
    if namespace == "mtp":
        return key, "MTP layer" + (" MoE" if moe else " attn+rest")
    if not moe:
        # the non-MoE part: the attention block (GDN / QSA incl. its norms and CCLs), the gated-residual mixing
        # (gr read / write / recip, 4 residual branches), the PLE injection (layer 1), the rest
        if module == "gr" or (fused or "").startswith("gr_"):
            return key, "GR residual mixing"
        if module == "ple" or fused == "ple":
            return key, "PLE"
        return key, f"{kind} attn"
    resident = flat in set(residency.get("resident") or ())
    if resident:
        return key, "MoE resident"
    return key, "MoE streamed" if phase.startswith("streamed") else "MoE CPU-routed (device part)"


def analyze(directory: Path, *, top: int = 30) -> dict[str, Any]:
    names = {int(k): v for k, v in json.loads((directory / "names.json").read_text()).items()}
    report = json.loads((directory / "profile.json").read_text())
    residency = report.get("residency") or {}
    by_phase: dict[str, dict] = defaultdict(dict)
    # one program run = (read, program id, trace id, replay counter): the max duration over the chips
    with open(directory / "programs.jsonl") as handle:
        for line in handle:
            record = json.loads(line)
            key = (record["r"], record["id"], record.get("t"), record.get("n"))
            slot = by_phase[record["p"]].get(key)
            if slot is None:
                by_phase[record["p"]][key] = slot = {"durations": [], "chips": {}, "L": record.get("L"), "g": record.get("g"), "r": record["r"]}
            slot["durations"].append(record["d"])
            slot["chips"][record["c"]] = (record["s"], record["e"])
    glitches = []
    for phase, programs in by_phase.items():
        for key, slot in programs.items():
            # per program run: the max over the chips (the CCL / fused-CCL programs wait for the slower chip), except a
            # chip's absurd value (a profiler glitch: seconds-long kernels seen on one chip only) -> the other chip's
            durations = sorted(slot["durations"])
            duration = durations[-1]
            if duration > GLITCH_NS:  # a profiler glitch: a seconds-long kernel on one chip -> the other chip's value
                glitches.append({"phase": phase, "id": key[1], "durations": durations})
                duration = durations[0] if durations[0] <= GLITCH_NS else 0
            slot["dmin"] = min(durations[0], duration)
            slot["d"] = duration
    result: dict[str, Any] = {"_glitches": glitches}
    for phase, programs in by_phase.items():
        totals: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
        per_layer: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        windows: dict[int, dict[int, list]] = defaultdict(lambda: defaultdict(list))
        window_label: dict[int, tuple] = {}
        unnamed = 0
        for (read, op_id, _trace, _counter), slot in programs.items():
            name = names.get(op_id)
            if name is None:
                unnamed += 1
                op, site, inner, fused, layer = "?", "?", "?", None, None
            else:
                op, site, inner, fused, layer = name[:5]
            duration = slot["d"]
            category = op_category(op, site, fused)
            key, klass = layer_class(layer, site, fused, residency, phase)
            for table, value in (
                ("category", category),
                ("site", site),
                ("site_op", f"{site} {op.rsplit('.', 1)[-1]}"),
                ("op", op.rsplit(".", 1)[-1]),
                ("class", klass),
                ("class_category", f"{klass} | {category}"),
                ("segment_label", slot["L"] or "eager"),
                ("segment", f"{slot['L'] or 'eager'} #{slot['g']}"),
            ):
                totals[table][value][0] += duration
                totals[table][value][1] += 1
            per_layer[key][klass] += duration
            per_layer[key]["programs"] += 1
            if category == "ccl":
                per_layer[key]["ccl"] += duration
                # the fastest chip's duration: the transfer without waiting for the slower chip
                totals["ccl_min_over_chips"][site][0] += slot["dmin"]
                totals["ccl_min_over_chips"][site][1] += 1
                totals["ccl_op"][f"{op.rsplit('.', 1)[-1]} @ {site}"][0] += duration
                totals["ccl_op"][f"{op.rsplit('.', 1)[-1]} @ {site}"][1] += 1
            for chip, (start, end) in slot["chips"].items():
                windows[read][chip].append((start, end))
            window_label[read] = (slot["L"], slot["g"])
        grand = sum(value[0] for value in totals["category"].values())

        def ranked(table: str, limit: int | None = None) -> list[dict[str, Any]]:
            rows = sorted(totals[table].items(), key=lambda item: -item[1][0])
            return [
                {"key": k, "ms": round(v[0] / 1e6, 4), "share": round(v[0] / grand, 4) if grand else 0, "programs": v[1]}
                for k, v in rows[:limit]
            ]

        # device spans: per read window and chip, first start .. last end; busy = union of program intervals
        span = busy = 0
        segment_rows = []
        for read, chips in windows.items():
            best = None
            for chip, intervals in chips.items():
                intervals.sort()
                union, current_start, current_end = 0, None, None
                for start, end in intervals:
                    if current_end is None or start > current_end:
                        if current_end is not None:
                            union += current_end - current_start
                        current_start, current_end = start, end
                    else:
                        current_end = max(current_end, end)
                if current_end is not None:
                    union += current_end - current_start
                window_span = intervals[-1][1] - intervals[0][0] if intervals else 0
                if best is None or window_span > best[0]:
                    best = (window_span, union)
            if best is not None:
                span += best[0]
                busy += best[1]
                label, segment = window_label[read]
                segment_rows.append({"read": read, "label": label, "segment": segment, "span_us": round(best[0] / 1e3, 1), "busy_us": round(best[1] / 1e3, 1)})
        result[phase] = {
            "programs": len(programs),
            "unnamed": unnamed,
            "kernel_ms": round(grand / 1e6, 3),
            "window_span_ms": round(span / 1e6, 3),
            "window_busy_ms": round(busy / 1e6, 3),
            "category": ranked("category"),
            "class": ranked("class"),
            "class_category": ranked("class_category"),
            "site": ranked("site", top),
            "site_op": ranked("site_op", top),
            "op": ranked("op", top),
            "segment_label": ranked("segment_label"),
            "segment": ranked("segment"),
            "ccl_op": ranked("ccl_op"),
            "ccl_min_over_chips": ranked("ccl_min_over_chips"),
            "per_layer": {k: {kk: round(vv / 1e6, 4) if kk != "programs" else vv for kk, vv in v.items()} for k, v in sorted(per_layer.items())},
            "windows": segment_rows,
        }
    return result


def run_analyze(args: argparse.Namespace) -> None:
    directory = Path(args.dir)
    result = analyze(directory, top=args.top)
    (directory / "analysis.json").write_text(json.dumps(result, indent=1))
    print(f"profiler glitches replaced: {len(result['_glitches'])}")
    for phase, data in result.items():
        if phase.startswith("_"):
            continue
        print(f"\n== {phase}: {data['programs']} programs ({data['unnamed']} unnamed), kernel {data['kernel_ms']:.2f} ms, "
              f"window span {data['window_span_ms']:.2f} ms, busy {data['window_busy_ms']:.2f} ms")
        for table in ("category", "class", "site"):
            print(f"  -- {table}")
            for row in data[table][: args.top]:
                print(f"    {row['ms']:10.3f} ms {100 * row['share']:5.1f} % {row['programs']:7d}  {row['key']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    device = sub.add_parser("device")
    device.add_argument("--out", required=True)
    device.add_argument("--mtp", type=int, default=0, help="0: the non-MTP server chain; K: --mtp K")
    device.add_argument("--phases", nargs="*", default=["decode", "devtime", "chunk", "streamed"],
                        choices=["decode", "devtime", "chunk", "streamed"])
    device.add_argument("--prompts", nargs="*", default=["json", "chat"], help="acceptance records (decode)")
    device.add_argument("--steps", type=int, default=96)
    device.add_argument("--sampled-seeds", type=int, nargs="*", default=[], help="decode: seeded sampled requests too")
    device.add_argument("--sampled-prompts", nargs="*", default=[], help="the sampled requests' prompts (--prompts)")
    device.add_argument("--decode-reps", type=int, default=2)
    device.add_argument("--replays", type=int, default=8)
    device.add_argument("--chunk-lengths", type=int, nargs="*", default=[300, 500])
    device.add_argument("--chunk-reps", type=int, default=3)
    device.add_argument("--cprofile-decode", action="store_true", help="one more decode (first prompt) under cProfile")
    device.add_argument("--cprofile-top", type=int, default=60)
    device.add_argument(
        "--chunk-force",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="chunk lengths at or above the streamed threshold run the chunk driver too (not the server's choice)",
    )
    device.add_argument("--streamed-lengths", type=int, nargs="*", default=[1000, 4096, 8192])
    device.add_argument("--streamed-reps", type=int, default=2)
    device.add_argument(
        "--streamed-offsets", type=int, nargs="*", default=[],
        help="streamed phase: an --offset-rows extension prefilled at each of these positions (the prefix unprofiled)",
    )
    device.add_argument("--offset-rows", type=int, default=4096)
    device.add_argument("--streamed-isolated", action=argparse.BooleanOptionalAction, default=True)
    device.add_argument("--allocated-context", type=int, default=32768)
    device.add_argument("--profile", action="store_true", help="device profiler run (see the module docstring)")
    device.add_argument(
        "--chunks-only",
        action="store_true",
        help="open the chain without the streamed prefill, slabs or 128-row chunks (the 32-row chunk traces only)",
    )
    device.add_argument("--document", type=Path, help="a JSON list of token ids for the chunk / streamed prompts")
    device.add_argument("--profile-steps", type=int, default=8, help="decode tokens of a profiled run")
    device.add_argument("--read-every", type=int, default=2500, help="eager device operations between profiler reads")
    device.add_argument(
        "--read-at-step", action="store_true",
        help="profiled decode: read the profiler once per step (before each trace's first segment), not per segment, "
        "so the read windows show the step's real device idle (cuts, dispatch)",
    )
    analyze_parser = sub.add_parser("analyze")
    analyze_parser.add_argument("--dir", required=True)
    analyze_parser.add_argument("--top", type=int, default=30)
    device.add_argument("--devtime-all-prompts", action="store_true", help="devtime after each --prompts prompt")
    device.add_argument("--long-prompts", type=Path, help="prompt records by label (tools/m4/make_long_prompts.py)")
    device.add_argument(
        "--unprofiled-prefill", action="store_true", help="profiled runs: drop the decode prompts' prefill records"
    )
    args = parser.parse_args(argv)
    if args.command == "device":
        global LONG_PROMPTS
        LONG_PROMPTS = args.long_prompts
        run_device(args)
    else:
        run_analyze(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
