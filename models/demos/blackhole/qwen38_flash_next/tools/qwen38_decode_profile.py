# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Per-op device-time profile of one hybrid (TP1 / TP2) decode step, attributed to the model's components.

``device`` (hardware, under ``/data/tools/tt-hw``, ``QWEN38_TP`` = 1 or 2, with the tt-metal device profiler on:
``TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1 TT_METAL_PROFILER_MID_RUN_DUMP=1``, and
``TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT`` >= the programs of one step, e.g. 12000): opens the server's chat chain
(eager decode, CPU offload), prefills a prompt, then

- ``eager``: one whole eager decode step (HEAD, PLE row, TAIL with the offloaded layers' host-routed MoE and the
  sampling epilogue): every program's device kernel duration;
- ``traced``: the HEAD + the leading run of resident layers + final mixer + LM head + the epilogue captured as one
  trace (no host I/O inside; the device time a segmented trace would see) and replayed: kernel durations and the
  op-to-op gaps inside the trace, plus the replay wall time without host dispatch.

Every program is attributed to the Python call that dispatched it: a wrapper around ttnn's ``FastOperation.__call__``
records the device-operation id before each call and the model frames on the stack (component = the outermost model
function below ``layer.py`` / ``model.py``; site = the innermost model function; the layer index). Writes
``programs-<phase>.csv`` and ``profile.json``.

``report``: ranked tables (per component, per site, per op) from one or more ``device`` outputs, as markdown.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parents[1]
CHECKPOINT = Path(os.environ.get("QWEN38_CHECKPOINT", "/data/models/Qwen3.8-Flash-Next"))
CACHE_ROOT = Path(os.environ.get("QWEN38_CACHE_ROOT", "/data/models/qwen38-cache"))
KERNEL = "DEVICE KERNEL DURATION [ns]"
# Modules whose frames are drivers, not components: the component is the outermost frame below them.
DRIVER_MODULES = frozenset(
    {"layer", "model", "qwen38_chat_session", "qwen38_sampling", "qwen38_decode_profile", "hybrid"}
)
DEVICE_ID_BITS = 10


def _log(event: str, **values: Any) -> None:
    print(json.dumps({"t": round(time.time(), 3), "event": event, **values}, default=str), flush=True)


# ---------------------------------------------------------------- attribution


class OpLabeler:
    """Records, for each ttnn operation call while active, ``(first device-op id, op name, component, site, layer)``.

    A program whose base id is in ``[start_i, start_{i+1})`` belongs to call i (the innermost call wins: a nested
    call records a later start)."""

    def __init__(self) -> None:
        self.records: list[tuple[int, str, str, str, int]] = []
        self.active = False
        self._original = None

    def __enter__(self) -> "OpLabeler":
        import ttnn
        from ttnn import decorators

        labeler = self
        original = decorators.FastOperation.__call__
        self._original = original
        get_id = ttnn._ttnn.get_device_operation_id

        def call(op_self, *args, **kwargs):
            if labeler.active:
                labeler.records.append((int(get_id()), op_self.python_fully_qualified_name, *_stack_label()))
            return original(op_self, *args, **kwargs)

        decorators.FastOperation.__call__ = call
        return self

    def __exit__(self, *exc) -> None:
        from ttnn import decorators

        decorators.FastOperation.__call__ = self._original
        self.active = False

    def lookup(self):
        import bisect

        starts = [r[0] for r in self.records]

        def find(base_id: int):
            index = bisect.bisect_right(starts, base_id) - 1
            return self.records[index] if index >= 0 else None

        return find


def _stack_label() -> tuple[str, str, int]:
    frame = sys._getframe(2)
    model_frames: list[tuple[str, str]] = []
    layer_index = -1
    while frame is not None:
        filename = frame.f_code.co_filename
        if "qwen38_flash_next" in filename:
            module = Path(filename).stem
            if module == "__init__":
                module = Path(filename).parent.name  # fused/<kernel>/__init__.py
            model_frames.append((module, frame.f_code.co_name))
            if module == "layer" and layer_index < 0:
                owner = frame.f_locals.get("self")
                layer_index = int(getattr(owner, "layer_index", -1)) if owner is not None else -1
        frame = frame.f_back
    if not model_frames:
        return "other", "other", layer_index
    site = f"{model_frames[0][0]}.{model_frames[0][1]}"
    component = site
    for module, function in reversed(model_frames):  # outermost first
        if module not in DRIVER_MODULES:
            component = f"{module}.{function}"
            break
    return component, site, layer_index


# ---------------------------------------------------------------- device


def _read_programs(mesh) -> list[dict[str, Any]]:
    import ttnn

    ttnn.synchronize_device(mesh)
    ttnn.ReadDeviceProfiler(mesh)
    rows = []
    for chip, programs in ttnn.get_latest_programs_perf_data().items():
        for program in programs:
            uid = program.program_execution_uid
            results = program.program_analyses_results
            kernel = results.get(KERNEL)
            if kernel is None:
                continue
            rows.append(
                {
                    "chip": int(chip),
                    "runtime_id": int(uid.runtime_id),
                    "base_id": int(uid.runtime_id) >> DEVICE_ID_BITS,
                    "trace_id": int(uid.trace_id),
                    "trace_counter": int(uid.trace_id_counter),
                    "kernel_ns": int(kernel.duration),
                    "start": int(kernel.start_timestamp),
                    "end": int(kernel.end_timestamp),
                    "fw_ns": (
                        int(results["DEVICE FW DURATION [ns]"].duration) if "DEVICE FW DURATION [ns]" in results else 0
                    ),
                    "cores": int(program.core_count),
                }
            )
    return rows


def _attribute(rows: list[dict[str, Any]], labeler: OpLabeler) -> list[dict[str, Any]]:
    find = labeler.lookup()
    for row in rows:
        label = find(row["base_id"])
        row["op"], row["component"], row["site"], row["layer"] = label[1:] if label else ("?", "?", "?", -1)
    rows.sort(key=lambda r: (r["chip"], r["trace_counter"], r["start"]))
    # gaps: kernel start minus the previous program's kernel end on the same chip (trace replays only meaningful)
    previous: dict[tuple[int, int], int] = {}
    for row in rows:
        key = (row["chip"], row["trace_counter"])
        row["gap_ns"] = row["start"] - previous[key] if key in previous else 0
        previous[key] = row["end"]
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_device(args: argparse.Namespace) -> None:
    import ttnn
    from models.demos.blackhole.qwen38_flash_next.chat import Qwen38OfficialChatTemplate
    from models.demos.blackhole.qwen38_flash_next.tools import hardware_profiles, runtime_admission
    from models.demos.blackhole.qwen38_flash_next.tools.live_decode_construction import prepare_live_decode
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import (
        RESIDUE_CLASSES,
        Qwen38ChatSession,
        construct_chain,
        open_partition_b_mesh,
        resolve_route,
    )
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_hybrid_validate import acceptance_record
    from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE
    from models.demos.blackhole.qwen38_flash_next.ttnn.model import GENERIC_HEAD_LAYERS, PLE_CHECKPOINT_LAYER

    if TP_SIZE == 4:
        raise SystemExit("profiles the hybrid TP1 / TP2 chain: set QWEN38_TP=1 or 2")
    if os.environ.get("TT_METAL_DEVICE_PROFILER") != "1":
        raise SystemExit(
            "set TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1 TT_METAL_PROFILER_MID_RUN_DUMP=1"
        )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "tp": TP_SIZE,
        "env": {k: v for k, v in os.environ.items() if k.startswith(("QWEN38_", "TT_METAL_PROFILER"))},
        "load": os.getloadavg(),
    }

    def save() -> None:
        (out / "profile.json").write_text(json.dumps(report, indent=1, default=str))

    def marker(phase: str) -> None:
        _log("phase", phase=phase)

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
        marker=marker,
    )
    template = Qwen38OfficialChatTemplate(CHECKPOINT)
    mesh, _topology = open_partition_b_mesh(marker, profile, command_queues=1)
    chain = None
    labeler = OpLabeler()
    try:
        chain = construct_chain(prepared, mesh, marker=marker, chunked_prefill=True, sampling=True)
        report["residency"] = chain.expert_residency
        experts = chain.construction.builder.expert_streamer
        session = Qwen38ChatSession(chain, template, prefill_mode="chunked")
        prompt = [int(t) for t in acceptance_record(args.prompt)["prompt_token_ids"]]
        first = session.complete(prompt, 2, stop_ids=(), prefill_mode="chunked")
        report["prompt_tokens"] = len(prompt)
        _log("prefilled", tokens=len(prompt), generated=first.token_ids)
        save()

        with labeler:
            if "eager" in args.phases:
                for step in range(args.eager_steps):
                    _read_programs(mesh)  # flush what came before
                    labeler.records.clear()
                    labeler.active = True
                    token = chain.read_token_row()
                    residue = len(session.committed) % RESIDUE_CLASSES
                    started = time.perf_counter_ns()
                    chain.execute_head(residue)
                    session.ple_context = chain.refresh_ple_row(token, session.ple_context)
                    chain.execute_tail(residue)
                    ttnn.synchronize_device(mesh)
                    wall_ms = (time.perf_counter_ns() - started) / 1e6
                    labeler.active = False
                    session.committed.append(token)
                    rows = _attribute(_read_programs(mesh), labeler)
                    _write_csv(out / f"programs-eager-{step}.csv", rows)
                    report.setdefault("eager", []).append(
                        {"step": step, "programs": len(rows), "wall_ms": wall_ms, "python_calls": len(labeler.records)}
                    )
                    _log("eager_step", **report["eager"][-1])
                    save()

            if "traced" in args.phases:
                model, state, chain_prepared = chain.built_target.model, chain.state, chain.prepared
                resident = set(experts.plan.resident)
                upto = 0
                while upto < len(model.layers) and upto in resident:
                    upto += 1
                if args.traced_layers:
                    upto = min(upto, args.traced_layers)
                sampling = chain.sampling

                def body():
                    head = model.forward_decode_generic_head(chain_prepared, state)
                    if model._position_derive is not None:  # the fused position_derive, as the model's TAIL runs it
                        rope, qsa_position = model._position_derive(model, state)
                    else:
                        index_row = state.position.index_row()
                        rope_index_row = state.position.rope_index_row(index_row)
                        rope_block_start_row = state.position.rope_block_start_index_row(index_row)
                        rope = model.rope_table.rows(rope_index_row, rope_block_start_row)
                        for tensor in (index_row, rope_index_row, rope_block_start_row):
                            ttnn.deallocate(tensor)
                        qsa_position = qsa_module.derive_qsa_position_inputs(
                            state.position.scalar, model.qsa_position_constants
                        )
                    residual = head.residual
                    for index in range(GENERIC_HEAD_LAYERS, upto):
                        residual = model.layers[index].forward_decode_generic(
                            residual,
                            state.layers[index],
                            prepared_ple=chain_prepared.ple if index == PLE_CHECKPOINT_LAYER else None,
                            rope=rope,
                            qsa_position=qsa_position,
                        )
                    hidden = model.final_mixer(residual)
                    logits = model.model_io.lm_head(hidden)
                    outputs = [residual, hidden, rope, qsa_position]
                    if sampling is not None:
                        candidates, row, greedy_row, token_row = sampling._epilogue(logits, chain.token_row_io)
                        outputs += [row, greedy_row, token_row]
                    else:
                        lm_head = model.model_io.lm_head
                        candidates = lm_head.greedy_candidates(logits)
                        outputs.append(lm_head.resolve_greedy_on_device(candidates, into=chain.token_row_io))
                    outputs += [candidates.local_indices, candidates.local_values, logits]
                    return outputs

                ttnn.synchronize_device(mesh)
                labeler.records.clear()
                labeler.active = True
                trace_id = ttnn.begin_trace_capture(mesh, cq_id=0)
                try:
                    outputs = body()
                finally:  # a failed capture still ends, so the chain and the mesh close cleanly
                    ttnn.end_trace_capture(mesh, trace_id, cq_id=0)
                labeler.active = False
                for _ in range(2):
                    ttnn.execute_trace(mesh, trace_id, cq_id=0, blocking=True)
                _read_programs(mesh)  # flush the warm replays
                started = time.perf_counter_ns()
                for _ in range(args.replays):
                    ttnn.execute_trace(mesh, trace_id, cq_id=0, blocking=False)
                ttnn.synchronize_device(mesh)
                replay_ms = (time.perf_counter_ns() - started) / 1e6 / args.replays
                rows = _attribute(_read_programs(mesh), labeler)
                ttnn.release_trace(mesh, trace_id)
                seen: dict[int, Any] = {}
                for output in outputs:
                    if output is None or id(output) in seen:
                        continue
                    seen[id(output)] = output
                    if hasattr(output, "deallocate") and not isinstance(output, ttnn.Tensor):
                        output.deallocate()
                    elif hasattr(output, "tensor"):
                        ttnn.deallocate(output.tensor)
                    else:
                        ttnn.deallocate(output)
                _write_csv(out / "programs-traced.csv", rows)
                report["traced"] = {
                    "layers": upto,
                    "qsa_layers": sum(1 for i in range(upto) if i % 4 == 3),
                    "replays": args.replays,
                    "replay_ms": replay_ms,
                    "programs": len(rows),
                    "python_calls": len(labeler.records),
                }
                _log("traced", **report["traced"])
                save()
    finally:
        if chain is not None:
            try:
                chain.close()
            except BaseException as error:  # noqa: BLE001
                _log("chain_close_failed", error=repr(error))
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
        save()


# ---------------------------------------------------------------- report


def _load(path: Path) -> list[dict[str, Any]]:
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in ("chip", "base_id", "trace_counter", "kernel_ns", "gap_ns", "layer", "cores"):
            row[key] = int(row[key])
    return rows


def summarize(rows: list[dict[str, Any]], key: str, *, chip: int = 0, replays: int = 1) -> list[tuple]:
    """(key, programs, kernel us, gap us) per replay on one chip, sorted by kernel + gap time."""

    totals: dict[str, list[float]] = defaultdict(lambda: [0, 0.0, 0.0])
    for row in rows:
        if row["chip"] != chip:
            continue
        entry = totals[row[key] if key != "component+op" else f"{row['component']} / {row['op']}"]
        entry[0] += 1
        entry[1] += row["kernel_ns"] / 1000
        entry[2] += row["gap_ns"] / 1000
    ranked = sorted(totals.items(), key=lambda kv: -(kv[1][1] + kv[1][2]))
    return [(k, v[0] / replays, v[1] / replays, v[2] / replays) for k, v in ranked]


def run_report(args: argparse.Namespace) -> None:
    for path in args.csv:
        rows = _load(Path(path))
        replays = max(1, len({r["trace_counter"] for r in rows if r["chip"] == args.chip}))
        layer_rows = [r for r in rows if r["layer"] >= 0]
        layers = sorted({r["layer"] for r in layer_rows})
        print(f"## {path}\n")
        chip_rows = [r for r in rows if r["chip"] == args.chip]
        total_kernel = sum(r["kernel_ns"] for r in chip_rows) / 1000 / replays
        total_gap = sum(r["gap_ns"] for r in chip_rows) / 1000 / replays
        print(
            f"chip {args.chip}: {len(chip_rows) / replays:.0f} programs, kernel {total_kernel:.0f} us, "
            f"gaps {total_gap:.0f} us, layers {layers[:1]}..{layers[-1:]} ({len(layers)})\n"
        )
        for key in args.by:
            print(f"| {key} | programs | kernel us | gap us | share |")
            print("|---|---:|---:|---:|---:|")
            whole = total_kernel + total_gap
            for name, count, kernel, gap in summarize(rows, key, chip=args.chip, replays=replays)[: args.top]:
                print(f"| `{name}` | {count:.0f} | {kernel:.1f} | {gap:.1f} | {100 * (kernel + gap) / whole:.1f}% |")
            print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    device = sub.add_parser("device")
    device.add_argument("--out", required=True)
    device.add_argument("--prompt", default="json")
    device.add_argument("--allocated-context", type=int, default=32768)
    device.add_argument("--phases", nargs="*", default=["eager", "traced"], choices=["eager", "traced"])
    device.add_argument("--eager-steps", type=int, default=1)
    device.add_argument("--traced-layers", type=int, default=0, help="cap the traced resident run (0: all)")
    device.add_argument("--replays", type=int, default=1)
    report = sub.add_parser("report")
    report.add_argument("csv", nargs="+")
    report.add_argument("--chip", type=int, default=0)
    report.add_argument("--top", type=int, default=30)
    report.add_argument("--by", nargs="*", default=["component", "site", "op"])
    args = parser.parse_args(argv)
    {"device": run_device, "report": run_report}[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
