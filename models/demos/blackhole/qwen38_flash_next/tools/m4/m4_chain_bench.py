# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""M4 W1 bench (measurement only; no model behaviour change): the server's chain (``qwen38_chain_build``) driven by
``Qwen38ChatSession.complete``, with

* the build's startup time, residency map and DRAM allocator view (free per bank) after the open;
* ``--requests FILE``: a list of ``{label, prompt_token_ids, max_tokens, [repeat_decode], [repeat_tokens],
  [speculative]}``; each runs once from a reset (prefill + decode), then ``repeat_decode`` more decodes of
  ``repeat_tokens`` at the same position (the prompt extended by the previous reply: only a forced tail is
  prefilled). Records the completion, the decoded reply, the CPU MoE calls (time by row count, and for calls of at
  most 8 rows the routed expert ids, to ``routing.jsonl``) and the load average;
* ``--devtime``: device time of the decode step (segments back to back, cuts not serviced), the 32- and 128-row
  chunk traces and the MTP bodies (``qwen38_tp2_profile.device_time`` plus the chunk traces);
* ``--transfers``: host transfers of the recurrent set (the prompt-end snapshot's buffers) and of QSA KV rows, by
  method, and a queue-1 read while a decode runs on queue 0.

The chain is the vLLM/server TP2 form: chunked prefill (streamed above the cutoff), sampling on, the device sampler
with MTP off, ``--mtp K`` the MTP chain with the split verify (host sampler). Env ``QWEN38_RESIDENT_EXPERT_LAYERS``
(the existing override) sets the resident expert layers.

usage: python -m ...tools.m4.m4_chain_bench --out DIR --context 262144 [--mtp 4] [--requests F] [--devtime]
       [--transfers]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

T0 = time.monotonic()
CHECKPOINT = Path("/data/models/Qwen3.8-Flash-Next")
CACHE_ROOT = Path("/data/models/qwen38-cache")


def log(event: str, **kw: Any) -> None:
    print(json.dumps({"t": round(time.time(), 3), "since": round(time.monotonic() - T0, 1), "event": event, **kw},
                     default=str), flush=True)


def memory_view(mesh) -> dict[str, Any]:
    import ttnn

    view = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    out = {}
    for name in dir(view):
        if name.startswith("_"):
            continue
        value = getattr(view, name)
        if isinstance(value, (int, float)):
            out[name] = int(value) if isinstance(value, int) else value
    return out


class RoutedLog:
    """Wraps the hybrid experts' ``routed``: per call (layer, rows, ns), expert ids for calls of <= 8 rows."""

    def __init__(self, inner, sink: Path) -> None:
        self.inner = inner
        self.counters = getattr(inner, "counters", None)
        self.sink = sink.open("a")
        self.label = "warm"
        self.calls: list[tuple[int, int, int]] = []
        self.log_ids = True

    def __call__(self, layer, hidden, indices, scores, out=None):
        started = time.perf_counter_ns()
        result = self.inner(layer, hidden, indices, scores, out=out)
        elapsed = time.perf_counter_ns() - started
        rows = int(hidden.shape[0])
        self.calls.append((int(layer), rows, elapsed))
        if self.log_ids and rows <= 8:
            self.sink.write(json.dumps({"r": self.label, "l": int(layer), "ids": indices.reshape(rows, -1).tolist()}) + "\n")
        return result

    def take(self) -> dict[str, Any]:
        by_rows: dict[int, list[int]] = {}
        for _layer, rows, ns in self.calls:
            entry = by_rows.setdefault(rows, [0, 0])
            entry[0] += 1
            entry[1] += ns
        layers = sorted({layer for layer, _r, _n in self.calls})
        self.calls = []
        self.sink.flush()
        return {
            "by_rows": {str(r): {"calls": c, "ms_per_call": round(ns / 1e6 / c, 4), "total_ms": round(ns / 1e6, 1)}
                        for r, (c, ns) in sorted(by_rows.items())},
            "layers": layers,
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--mtp", type=int, default=0)
    parser.add_argument("--requests")
    parser.add_argument("--devtime", action="store_true")
    parser.add_argument("--devtime-prompt", default="json")
    parser.add_argument("--transfers", action="store_true")
    parser.add_argument("--transfer-reps", type=int, default=3)
    parser.add_argument("--cq1-prompt", default="json")
    parser.add_argument("--cq1-gb", type=float, default=60.0, help="bytes (both devices) read on queue 1 during a decode")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import ttnn

    from models.demos.blackhole.qwen38_flash_next.chat import Qwen38OfficialChatTemplate
    from models.demos.blackhole.qwen38_flash_next.tools import hardware_profiles, runtime_admission
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chain_build import (
        Qwen38ChainConfig, build_chain, cache_layout, chain_plan, check_chain, open_chain_mesh, prepare_chain_cpu)
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatSession, resolve_route
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE

    mtp = args.mtp or None
    profile_name = f"p150-x2-tp{TP_SIZE}"
    config = Qwen38ChainConfig(
        checkpoint=CHECKPOINT,
        **cache_layout(CACHE_ROOT, f"c{args.context}-{profile_name}"),
        tp=TP_SIZE, allocated_context=args.context, prefill_mode="chunked", sampling=True,
        device_sampler=mtp is None, mtp=mtp, verify_locks=False)
    plan = chain_plan(config)
    profile, _ = resolve_route(hardware_profiles.resolve_hardware_profile(profile_name))
    identity = runtime_admission.checkout_identity()
    phases: dict[str, float] = {}

    def marker(phase: str) -> None:
        phases[phase] = round(time.monotonic() - T0, 1)
        log("phase", phase=phase)

    report: dict[str, Any] = {
        "tp": TP_SIZE, "context": args.context, "mtp": args.mtp, "plan": plan.summary(),
        "env": {k: v for k, v in os.environ.items() if k.startswith(("QWEN38_", "TT_METAL_PINNED", "OMP_"))},
        "load_at_start": os.getloadavg(), "phases": phases, "requests": [],
    }

    def save() -> None:
        (out / "bench.json").write_text(json.dumps(report, indent=1, default=str))

    template = Qwen38OfficialChatTemplate(CHECKPOINT)
    prepared = prepare_chain_cpu(config, physical_ids=profile.route, identity=identity, marker=marker)
    mesh, _topology = open_chain_mesh(plan, profile, marker=marker)
    report["memory_after_mesh_open"] = memory_view(mesh)
    chain = None
    try:
        chain = build_chain(plan, prepared, mesh, marker=marker)
        session = Qwen38ChatSession(chain, template, prefill_mode="chunked")
        check_chain(plan, chain, session)
        report["startup_seconds"] = round(time.monotonic() - T0, 1)
        report["residency"] = chain.expert_residency
        report["memory_after_open"] = memory_view(mesh)
        log("ready", startup_seconds=report["startup_seconds"], resident=len(chain.expert_residency.get("resident", [])),
            memory=report["memory_after_open"])
        save()
        from models.demos.blackhole.qwen38_flash_next.tools.resident_decode import program_cache_count

        experts = chain.construction.builder.expert_streamer
        routed = RoutedLog(experts.routed, out / "routing.jsonl")
        experts.routed = routed

        if args.requests:
            for spec in json.loads(Path(args.requests).read_text()):
                prompt = list(spec["prompt_token_ids"])
                runs = []
                for rep in range(1 + int(spec.get("repeat_decode", 0))):
                    if rep == 0:
                        session.reset()
                        tokens = prompt
                        max_tokens = spec["max_tokens"]
                        stop = None
                    else:
                        tokens = tokens + list(previous.token_ids)
                        max_tokens = spec.get("repeat_tokens", spec["max_tokens"])
                        stop = ()
                    routed.label = f"{spec['label']}#{rep}"
                    routed.take()
                    load = os.getloadavg()
                    wall = time.perf_counter()
                    kwargs = {"speculative": bool(spec.get("speculative", True))}
                    if stop is not None:
                        kwargs["stop_ids"] = stop
                    completion = session.complete(tokens, max_tokens, **kwargs)
                    wall = time.perf_counter() - wall
                    previous = completion
                    entry = {
                        "label": spec["label"], "rep": rep, "prompt_tokens": len(tokens), "load": load,
                        "wall_s": round(wall, 3), "generated": len(completion.token_ids),
                        "finish": completion.finish_reason,
                        "ms_per_token": None if not completion.tokens_per_second
                        else round(1000 / completion.tokens_per_second, 3),
                        **completion.as_dict(), "cpu_moe": routed.take(),
                        # W25: no program may compile after the open's captures (the chain forbids misses)
                        "program_cache_entries": program_cache_count(mesh),
                        "open_program_cache_entries": getattr(chain, "program_cache_entries", None),
                    }
                    stats = getattr(getattr(chain, "prefill_runner", None), "last_stats", None)
                    if stats is not None:
                        entry["streamed"] = stats.summary()
                    if rep == 0:
                        entry["text"] = template.tokenizer.decode(completion.token_ids)
                        if spec.get("needle_code"):
                            entry["needle_found"] = spec["needle_code"] in entry["text"]
                    runs.append(entry)
                    log("request", **{k: v for k, v in entry.items() if k not in ("cpu_moe", "mtp")})
                    report["requests"].append(entry)
                    save()
            report["memory_after_requests"] = memory_view(mesh)
            save()

        if args.devtime:
            from models.demos.blackhole.qwen38_flash_next.tools.qwen38_tp2_profile import acceptance_record, device_time

            routed.log_ids = False
            prompt = [int(t) for t in acceptance_record(args.devtime_prompt)["prompt_token_ids"]]
            result = device_time(chain, session, prompt, replays=8)
            result["chunks"] = chunk_device_time(chain, session, prompt, replays=4)
            report["devtime"] = result
            log("devtime", **{k: v for k, v in result.items() if k != "segments"})
            save()
            routed.log_ids = True

        if args.transfers:
            routed.log_ids = False
            report["transfers"] = transfers(chain, session, mesh, args, routed)
            save()
    finally:
        report["load_at_end"] = os.getloadavg()
        save()
        if chain is not None:
            chain.close()
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def chunk_device_time(chain, session, prompt, *, replays: int) -> dict[str, Any]:
    """The 32- and 128-row chunk traces' segments back to back (cuts not serviced): device ms per chunk."""

    import ttnn

    mesh = chain.mesh
    result: dict[str, Any] = {}
    session.reset()
    session.complete(prompt, 2, stop_ids=())
    ttnn.synchronize_device(mesh)
    for name, handle in (("32", chain.chunk_trace_id), ("128", chain.long_chunk_trace_id)):
        trace = getattr(handle, "trace", None)
        trace_ids = list(getattr(trace, "trace_ids", []) or [])
        if not trace_ids:
            result[name] = {"skipped": f"no segmented trace ids ({type(handle).__name__})"}
            continue
        for trace_id in trace_ids:
            ttnn._ttnn_execute_trace(mesh, trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        started = time.perf_counter_ns()
        for _ in range(replays):
            for trace_id in trace_ids:
                ttnn._ttnn_execute_trace(mesh, trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        ms = (time.perf_counter_ns() - started) / 1e6 / replays
        result[name] = {"segments": len(trace_ids), "ms_per_chunk": round(ms, 3), "ms_per_row": round(ms / int(name), 4)}
    session.reset()
    return result


def tensor_bytes(tensor) -> int:
    """Bytes per device as allocated (padded shape x element size; BF16/FP32/others)."""

    import ttnn

    size = {ttnn.bfloat16: 2, ttnn.float32: 4, ttnn.uint32: 4, ttnn.int32: 4, ttnn.uint16: 2, ttnn.uint8: 1}
    volume = 1
    for value in tensor.padded_shape:
        volume *= int(value)
    return volume * size.get(tensor.dtype, 2)


def transfers(chain, session, mesh, args, routed) -> dict[str, Any]:
    import torch
    import ttnn

    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_tp2_profile import acceptance_record

    reps = args.transfer_reps
    result: dict[str, Any] = {"load": os.getloadavg()}
    # a request so the buffers hold live data (the prompt-end snapshot is captured by it)
    prompt = [int(t) for t in acceptance_record(args.cq1_prompt)["prompt_token_ids"]]
    session.reset()
    session.complete(prompt, 8, stop_ids=())
    ttnn.synchronize_device(mesh)

    def timed(fn) -> float:
        ttnn.synchronize_device(mesh)
        begun = time.perf_counter_ns()
        value = fn()
        ttnn.synchronize_device(mesh)
        return (time.perf_counter_ns() - begun) / 1e6, value

    def measure(label: str, tensors: list, *, with_to_torch: bool = True) -> dict[str, Any]:
        per_device = sum(tensor_bytes(t) for t in tensors)
        entry: dict[str, Any] = {"buffers": len(tensors), "bytes_per_device": per_device,
                                 "bytes_both_devices": per_device * TP_SIZE_}
        # 1) ttnn.from_device: a new host tensor per call
        samples = []
        for _ in range(reps):
            ms, hosts = timed(lambda: [ttnn.from_device(t) for t in tensors])
            samples.append(ms)
        entry["from_device_ms"] = samples
        # 2) to_torch (from_device + conversion to a torch tensor of all shards)
        if with_to_torch:
            samples = []
            composer = ttnn.ConcatMeshToTensor(mesh, dim=0)
            for _ in range(reps):
                ms, _v = timed(lambda: [ttnn.to_torch(t, mesh_composer=composer) for t in tensors])
                samples.append(ms)
            entry["to_torch_ms"] = samples
        # 3) copy_device_to_host_tensor into preallocated host tensors (blocking=False on cq 0, one sync)
        samples = []
        for _ in range(reps):
            ms, _v = timed(lambda: [ttnn.copy_device_to_host_tensor(t, h, blocking=False, cq_id=0) for t, h in zip(tensors, hosts)])
            samples.append(ms)
        entry["copy_d2h_prealloc_ms"] = samples
        samples = []
        for _ in range(reps):
            ms, _v = timed(lambda: [ttnn.copy_device_to_host_tensor(t, h, blocking=True, cq_id=0) for t, h in zip(tensors, hosts)])
            samples.append(ms)
        entry["copy_d2h_prealloc_blocking_ms"] = samples
        # 4) host -> device back into the same buffers (same bytes: the state is unchanged)
        samples = []
        for _ in range(reps):
            ms, _v = timed(lambda: [ttnn.copy_host_to_device_tensor(h, t, cq_id=0) for t, h in zip(tensors, hosts)])
            samples.append(ms)
        entry["copy_h2d_ms"] = samples
        best = {k: min(v) for k, v in entry.items() if k.endswith("_ms")}
        entry["gb_per_s_both_devices_best"] = {k: round(entry["bytes_both_devices"] / (ms * 1e6), 2) for k, ms in best.items()}
        # bitwise round trip on the first buffer
        first = ttnn.to_torch(tensors[0], mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0))
        ttnn.copy_host_to_device_tensor(hosts[0], tensors[0], cq_id=0)
        again = ttnn.to_torch(tensors[0], mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0))
        entry["round_trip_bitwise"] = bool(torch.equal(first, again))
        log("transfer", label=label, **{k: v for k, v in entry.items()})
        return entry

    global TP_SIZE_
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE
    TP_SIZE_ = TP_SIZE

    snapshot_buffers = [target for _label, _source, target in chain.snapshot.pairs]
    result["recurrent_set"] = measure("recurrent_set", snapshot_buffers)
    # the preallocated copy really moves the bytes: change the snapshot (a new request captures it), copy
    # non-blocking into host tensors filled from the old state, compare with to_torch of the device buffers
    composer = ttnn.ConcatMeshToTensor(mesh, dim=0)
    probe = snapshot_buffers[:4] + snapshot_buffers[-8:]
    probe_hosts = [ttnn.from_device(t) for t in probe]
    old = [ttnn.to_torch(h, mesh_composer=composer) for h in probe_hosts]
    session.reset()
    session.complete([int(t) for t in acceptance_record("chat")["prompt_token_ids"]], 4, stop_ids=())
    ttnn.synchronize_device(mesh)
    for t, h in zip(probe, probe_hosts):
        ttnn.copy_device_to_host_tensor(t, h, blocking=False, cq_id=0)
    ttnn.synchronize_device(mesh)
    new = [ttnn.to_torch(h, mesh_composer=composer) for h in probe_hosts]
    device = [ttnn.to_torch(t, mesh_composer=composer) for t in probe]
    result["prealloc_copy_check"] = {
        "buffers": len(probe),
        "changed_vs_old": sum(int(not torch.equal(a, b)) for a, b in zip(old, new)),
        "host_equals_device": sum(int(torch.equal(n.reshape(-1), d.reshape(-1)) or n.numel() != d.numel()) for n, d in zip(new, device)),
        "numel_host_vs_device": [(n.numel(), d.numel()) for n, d in zip(new[:2], device[:2])],
    }
    log("prealloc_copy_check", **result["prealloc_copy_check"])
    qsa_states = [layer.attention for layer in chain.state.layers if hasattr(layer.attention, "packed_kv_cache")]
    kv = [s.packed_kv_cache for s in qsa_states]
    index = [s.compressed_index_cache for s in qsa_states]
    result["qsa_layers"] = len(qsa_states)
    allocated = int(kv[0].padded_shape[2])
    result[f"kv_full_{allocated}"] = measure(f"kv_full_{allocated}", kv + index, with_to_torch=(allocated <= 65536))
    # one device's shard alone vs the mesh (are the two cards read in parallel?)
    try:
        device_tensors = ttnn.get_device_tensors(kv[0])
        ms0, _v = timed(lambda: ttnn.from_device(device_tensors[0]))
        ms_mesh, _v = timed(lambda: ttnn.from_device(kv[0]))
        result["one_device_vs_mesh_ms"] = {"one_device": ms0, "mesh": ms_mesh, "bytes_per_device": tensor_bytes(kv[0])}
    except Exception as error:  # noqa: BLE001
        result["one_device_vs_mesh_ms"] = {"error": repr(error)[:300]}
    save_partial = result
    # queue-1 read of the full KV caches while a decode runs on queue 0
    prompt = [int(t) for t in acceptance_record(args.cq1_prompt)["prompt_token_ids"]]
    hosts = [ttnn.from_device(t) for t in kv]
    ttnn.synchronize_device(mesh)
    kv_bytes_both = sum(tensor_bytes(t) for t in kv) * TP_SIZE_
    cq1_reps = max(1, int(args.cq1_gb * 1e9 // kv_bytes_both))

    def decode_run(tag: str, with_reads: bool) -> dict[str, Any]:
        """96 tokens; with reads: the queue-1 reads are enqueued from the 8th token's callback (inside the decode loop,
        after its prefill sync), and every token's time is kept to compare the gaps inside and outside the reads."""

        session.reset()
        first = session.complete(prompt, 1, stop_ids=())
        ttnn.synchronize_device(mesh)
        stamps: list[int] = []
        marks: dict[str, int] = {}

        def on_token(_token_id: int) -> None:
            stamps.append(time.perf_counter_ns())
            if with_reads and len(stamps) == 8:
                marks["enqueue_start"] = time.perf_counter_ns()
                for _ in range(cq1_reps):
                    for t, h in zip(kv, hosts):
                        ttnn.copy_device_to_host_tensor(t, h, blocking=False, cq_id=1)
                marks["enqueue_end"] = time.perf_counter_ns()

        completion = session.complete(prompt + first.token_ids, 96, stop_ids=(), on_token=on_token)
        ttnn.synchronize_device(mesh)
        done = time.perf_counter_ns()
        gaps = [(b - a) / 1e6 for a, b in zip(stamps, stamps[1:])]
        entry = {"tag": tag, "reads": with_reads, "ms_per_token": round(1000 / completion.tokens_per_second, 3),
                 "gap_ms_tokens_2_8": round(sum(gaps[:6]) / 6, 3), "gap_ms_tokens_8_96": round(sum(gaps[7:]) / len(gaps[7:]), 3),
                 "read_bytes_both": kv_bytes_both * (cq1_reps if with_reads else 0), "load": os.getloadavg()}
        if with_reads:
            start = marks["enqueue_start"]
            entry["enqueue_ms"] = round((marks["enqueue_end"] - start) / 1e6, 2)
            entry["decode_end_after_enqueue_ms"] = round((stamps[-1] - start) / 1e6, 1)
            entry["sync_done_after_enqueue_ms"] = round((done - start) / 1e6, 1)
            # token gaps while the reads were (presumably) in flight: the first second after the enqueue
            inside = [(b - a) / 1e6 for a, b in zip(stamps[7:], stamps[8:]) if b - start <= 900_000_000]
            entry["gap_ms_first_900ms_after_enqueue"] = round(sum(inside) / len(inside), 3) if inside else None
            entry["tokens_in_first_900ms"] = len(inside)
        log("cq1_read", **entry)
        return entry

    runs = []
    try:
        for rep in range(2):
            runs.append(decode_run(f"base{rep}", False))
            runs.append(decode_run(f"cq1{rep}", True))
        # the queue-1 read alone, for its rate
        ttnn.synchronize_device(mesh)
        begun = time.perf_counter_ns()
        for _ in range(cq1_reps):
            for t, h in zip(kv, hosts):
                ttnn.copy_device_to_host_tensor(t, h, blocking=False, cq_id=1)
        ttnn.synchronize_device(mesh)
        ms = (time.perf_counter_ns() - begun) / 1e6
        runs.append({"tag": "cq1_alone", "ms": ms, "bytes_both": kv_bytes_both * cq1_reps,
                     "gb_per_s": round(kv_bytes_both * cq1_reps / ms / 1e6, 2)})
        log("cq1_read", **runs[-1])
    except Exception as error:  # noqa: BLE001
        runs.append({"error": repr(error)[:500]})
    save_partial["cq1_during_decode"] = runs
    session.reset()
    # KV rows [0, n) through a device slice (a new DRAM tensor): last, since a slice compiles a program after the
    # captures (the chain forbids that; allowed here, no trace replays after it)
    mesh.set_program_cache_misses_allowed(True)
    for rows in (32768,):
        if rows >= allocated:
            continue
        slice_ms, slices = timed(lambda: [ttnn.slice(t, [0, 0, 0, 0], [1, 1, rows, int(t.padded_shape[3])]) for t in kv]
                                 + [ttnn.slice(t, [0, 0, 0, 0], [1, 1, rows // 4, int(t.padded_shape[3])]) for t in index])
        slice_ms2, slices2 = timed(lambda: [ttnn.slice(t, [0, 0, 0, 0], [1, 1, rows, int(t.padded_shape[3])]) for t in kv]
                                   + [ttnn.slice(t, [0, 0, 0, 0], [1, 1, rows // 4, int(t.padded_shape[3])]) for t in index])
        for t in slices2:
            ttnn.deallocate(t)
        entry = measure(f"kv_rows_{rows}", slices)
        entry["device_slice_ms_first_second"] = [slice_ms, slice_ms2]
        save_partial[f"kv_rows_{rows}"] = entry
        for t in slices:
            ttnn.deallocate(t)
    return save_partial


TP_SIZE_ = 2

if __name__ == "__main__":
    main()
