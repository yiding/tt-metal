# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""M4 W13 bench (measurement only; no model behaviour change): the server's TP2 chain (``qwen38_chain_build``, as
``m4_chain_bench``) with

* ``--transfers``: host<->device transfers on a command queue while a decode runs on queue 0, into scratch DRAM
  buffers allocated right after the mesh open (before the build, so before every trace capture: the traces never
  touch them, and the decode's tokens must not change):
  - one-shot uploads (H2D) of 2 MB / 64 MB / 1 GB per device on queue 1, enqueued from the 8th token's callback
    (inline, and the 1 GB also from a helper thread);
  - small pieces (D2H and H2D) enqueued once per decode step (every ``k`` steps) from the token callback, sizes
    1 MB .. 64 MB per device (26.7 MB = one 2048-token block of the 12 QSA layers' KV + index caches), on queue 1
    and for comparison on queue 0;
  - the same pieces alone (no decode) for the queue's own rate;
* ``--state``: every persistent device tensor reachable from the chain (state, snapshot, sampling, MTP, chunk
  states), bytes per device by family; the decode / chunk / MTP / snapshot trace DRAM the chain recorded; the DRAM
  allocator view at the build's phases;
* ``--moe``: device time of one resident layer's decode MoE (``Qwen38TTNNMoE.forward``) at R rows, traced and
  replayed back to back, with and without its ``moe_compute`` calls, for random unrelated rows and for R copies of
  one row (run last: it compiles new programs after the chain's captures).

usage: python -m ...tools.m4.m4_meas2_bench --out DIR --context 262144 [--transfers] [--state] [--moe]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import threading
import time
from pathlib import Path
from typing import Any

from models.demos.blackhole.qwen38_flash_next.tools.m4.m4_chain_bench import CACHE_ROOT, CHECKPOINT, log, memory_view

MB = 1 << 20
# scratch buffers per device: name -> rows of a [1, 1, rows, 1024] BF16 TILE tensor (2 KiB per row)
BLOCK_2K_BYTES = 2048 * 13056  # one 2048-token block of the 12 QSA layers' KV (1024 B) + index (64 B) per token
SCRATCH_ROWS = {
    "1MB": MB // 2048,
    "2MB": 2 * MB // 2048,
    "8MB": 8 * MB // 2048,
    "block2k": BLOCK_2K_BYTES // 2048,  # 13056 rows, 26.7 MB
    "64MB": 64 * MB // 2048,
}


def dtype_bytes(tensor, volume: int) -> int:
    import ttnn

    dtype = tensor.dtype
    if dtype == ttnn.bfloat8_b:
        return volume * 1088 // 1024
    if dtype == ttnn.bfloat4_b:
        return volume * 576 // 1024
    size = {ttnn.bfloat16: 2, ttnn.float32: 4, ttnn.uint32: 4, ttnn.int32: 4, ttnn.uint16: 2, ttnn.uint8: 1}
    return volume * size.get(dtype, 2)


def device_bytes(tensor) -> int:
    volume = 1
    for value in tensor.padded_shape:
        volume *= int(value)
    return dtype_bytes(tensor, volume)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--context", type=int, default=262144)
    parser.add_argument("--transfers", action="store_true")
    parser.add_argument("--state", action="store_true")
    parser.add_argument("--moe", action="store_true")
    parser.add_argument("--moe-layer", type=int, default=0)
    parser.add_argument("--tokens", type=int, default=72)
    parser.add_argument("--prompt", default="json")
    parser.add_argument("--sweep-only", action="store_true",
                        help="--transfers: only the baselines and the one-shot size sweep (64 MB x 1..64, both directions)")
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

    profile_name = f"p150-x2-tp{TP_SIZE}"
    config = Qwen38ChainConfig(
        checkpoint=CHECKPOINT,
        **cache_layout(CACHE_ROOT, f"c{args.context}-{profile_name}"),
        tp=TP_SIZE, allocated_context=args.context, prefill_mode="chunked", sampling=True,
        device_sampler=True, mtp=None, verify_locks=False)
    plan = chain_plan(config)
    profile, _ = resolve_route(hardware_profiles.resolve_hardware_profile(profile_name))
    identity = runtime_admission.checkout_identity()
    phases: dict[str, float] = {}
    phase_memory: dict[str, Any] = {}
    holder: dict[str, Any] = {"mesh": None}
    report: dict[str, Any] = {
        "tp": TP_SIZE, "context": args.context, "plan": plan.summary(), "args": vars(args),
        "env": {k: v for k, v in os.environ.items() if k.startswith(("QWEN38_", "TT_METAL_PINNED", "OMP_"))},
        "load_at_start": os.getloadavg(), "phases": phases, "phase_memory": phase_memory,
    }

    def marker(phase: str) -> None:
        phases[phase] = round(time.monotonic(), 1)
        log("phase", phase=phase)
        mesh_now = holder["mesh"]
        if mesh_now is not None and any(key in phase for key in ("expert-placement", "captures", "warm-pass")):
            try:
                phase_memory[phase] = memory_view(mesh_now)
            except Exception as error:  # noqa: BLE001
                phase_memory[phase] = {"error": repr(error)[:200]}

    def save() -> None:
        (out / "bench.json").write_text(json.dumps(report, indent=1, default=str))

    template = Qwen38OfficialChatTemplate(CHECKPOINT)
    prepared = prepare_chain_cpu(config, physical_ids=profile.route, identity=identity, marker=marker)
    mesh, _topology = open_chain_mesh(plan, profile, marker=marker)
    holder["mesh"] = mesh
    report["memory_after_mesh_open"] = memory_view(mesh)
    scratch: dict[str, Any] = {}
    if args.transfers:
        # before the build: below every persistent state, never inside a trace's transient range
        for name, rows in SCRATCH_ROWS.items():
            scratch[name] = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, rows, 1024]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
        report["scratch_bytes_per_device"] = {name: device_bytes(t) for name, t in scratch.items()}
        report["memory_after_scratch"] = memory_view(mesh)
    chain = None
    try:
        chain = build_chain(plan, prepared, mesh, marker=marker)
        session = Qwen38ChatSession(chain, template, prefill_mode="chunked")
        check_chain(plan, chain, session)
        report["residency"] = chain.expert_residency
        report["memory_after_open"] = memory_view(mesh)
        report["trace_dram_bytes_per_bank"] = {
            "decode": chain.decode_trace_dram_bytes_per_bank, "chunk": chain.chunk_trace_dram_bytes_per_bank,
            "snapshot": chain.snapshot_trace_dram_bytes_per_bank,
            "mtp": None if chain.mtp is None else getattr(chain.mtp, "trace_dram_bytes_per_bank", None),
        }
        report["segments"] = {"decode_overlap_read_cq": getattr(chain.segment_replayer, "read_cq_id", None),
                              "decode_cq": getattr(chain.segment_replayer, "cq_id", None)}
        log("ready", resident=len(chain.expert_residency.get("resident", [])), memory=report["memory_after_open"],
            traces=report["trace_dram_bytes_per_bank"], segments=report["segments"])
        save()
        if args.state:
            report["state"] = state_inventory(chain)
            save()
        if args.transfers:
            report["transfers"] = transfers(chain, session, mesh, scratch, args, save_cb=save, report=report)
            save()
        if args.moe:
            report["moe"] = moe_bench(chain, mesh, args)
            save()
    finally:
        report["load_at_end"] = os.getloadavg()
        save()
        if chain is not None:
            chain.close()
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


# ------------------------------------------------------------------------------------------------ state inventory


# references from the state objects back to weights, the device or the builder (not per-conversation state)
SKIP_ATTRIBUTES = {"weights", "mesh_device", "builder", "construction", "model", "prepared", "expert_streamer", "tt_ccl",
                   "mesh", "device", "lm_head", "prefill_dense"}


def state_inventory(chain) -> dict[str, Any]:
    """Every device tensor reachable from the chain's per-conversation objects, deduplicated by buffer address, as
    bytes per device by family (the attribute path with indices folded) and by buffer type."""

    import dataclasses
    import re

    import ttnn

    roots = {
        "state": chain.state, "snapshot": chain.snapshot, "sampling": chain.sampling, "mtp": chain.mtp,
        "chunk_state": chain.chunk_state, "long_chunk_state": chain.long_chunk_state,
        "token_row_io": chain.token_row_io,
    }
    seen_objects: set[int] = set()
    seen_buffers: set[Any] = set()
    families: dict[str, dict[str, Any]] = {}

    def add(path: str, tensor) -> None:
        try:
            if tensor.storage_type() != ttnn.StorageType.DEVICE or not tensor.is_allocated():
                return
            buffer_type = str(tensor.memory_config().buffer_type)
        except Exception:  # noqa: BLE001
            return
        try:
            key = (int(tensor.buffer_address()), buffer_type)
        except Exception:  # noqa: BLE001
            key = (("id", id(tensor)), buffer_type)
        if key in seen_buffers:
            return
        seen_buffers.add(key)
        family = re.sub(r"\[\d+\]", "[*]", path)
        entry = families.setdefault(family, {"count": 0, "bytes": 0, "buffer_type": key[1],
                                             "shape": [int(v) for v in tensor.padded_shape], "dtype": str(tensor.dtype)})
        entry["count"] += 1
        entry["bytes"] += device_bytes(tensor)

    def walk(obj, path: str, depth: int) -> None:
        if obj is None or depth > 7 or isinstance(obj, (int, float, str, bytes, bool)):
            return
        if isinstance(obj, ttnn.Tensor):
            add(path, obj)
            return
        if id(obj) in seen_objects:
            return
        seen_objects.add(id(obj))
        if isinstance(obj, dict):
            for key, value in list(obj.items())[:4096]:
                walk(value, f"{path}.{key}" if not isinstance(key, int) else f"{path}[{key}]", depth + 1)
            return
        if isinstance(obj, (list, tuple)):
            for index, value in enumerate(obj[:4096]):
                walk(value, f"{path}[{index}]", depth + 1)
            return
        module = type(obj).__module__ or ""
        if not module.startswith("models.") and not dataclasses.is_dataclass(obj):
            return
        names = [f.name for f in dataclasses.fields(obj)] if dataclasses.is_dataclass(obj) else []
        names += [k for k in getattr(obj, "__dict__", {}) if k not in names]
        for name in names:
            if name.startswith("__") or name in SKIP_ATTRIBUTES:
                continue
            try:
                value = getattr(obj, name)
            except Exception:  # noqa: BLE001
                continue
            walk(value, f"{path}.{name}", depth + 1)

    for name, root in roots.items():
        walk(root, name, 0)
    total = sum(e["bytes"] for e in families.values())
    by_root: dict[str, int] = {}
    for family, entry in families.items():
        by_root[family.split(".", 1)[0].split("[", 1)[0]] = by_root.get(family.split(".", 1)[0].split("[", 1)[0], 0) + entry["bytes"]
    log("state_inventory", families=len(families), total_bytes=total, by_root=by_root)
    return {"total_bytes_per_device": total, "by_root": by_root,
            "families": dict(sorted(families.items(), key=lambda item: -item[1]["bytes"]))}


# ------------------------------------------------------------------------------------------------------ transfers


def transfers(chain, session, mesh, scratch: dict[str, Any], args, *, save_cb, report) -> dict[str, Any]:
    import torch  # noqa: F401
    import ttnn

    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_tp2_profile import acceptance_record

    tp = 2
    result: dict[str, Any] = {"load": os.getloadavg(), "runs": [], "alone": []}
    report["transfers"] = result
    hosts = {name: ttnn.from_device(t) for name, t in scratch.items()}
    nbytes = {name: device_bytes(t) for name, t in scratch.items()}
    # pin every host tensor once in both directions (the first preallocated copy pins the pages)
    for name in scratch:
        for cq in (0, 1):
            ttnn.copy_device_to_host_tensor(scratch[name], hosts[name], blocking=False, cq_id=cq)
            ttnn.copy_host_to_device_tensor(hosts[name], scratch[name], cq_id=cq)
    ttnn.synchronize_device(mesh)

    def enqueue(direction: str, name: str, cq: int) -> None:
        if direction == "d2h":
            ttnn.copy_device_to_host_tensor(scratch[name], hosts[name], blocking=False, cq_id=cq)
        else:
            ttnn.copy_host_to_device_tensor(hosts[name], scratch[name], cq_id=cq)

    # each piece alone (no decode): per-piece time and rate on each queue
    for direction in ("d2h", "h2d"):
        for cq in (1, 0):
            for name in scratch:
                reps = max(4, int(512 * MB // nbytes[name]))
                enqueue(direction, name, cq)
                ttnn.synchronize_device(mesh)
                begun = time.perf_counter_ns()
                for _ in range(reps):
                    enqueue(direction, name, cq)
                enqueued = time.perf_counter_ns()
                ttnn.synchronize_device(mesh)
                ms = (time.perf_counter_ns() - begun) / 1e6
                entry = {"direction": direction, "cq": cq, "piece": name, "bytes_per_device": nbytes[name], "reps": reps,
                         "ms_per_piece": round(ms / reps, 4), "enqueue_ms_per_piece": round((enqueued - begun) / 1e6 / reps, 4),
                         "gb_per_s_both": round(nbytes[name] * tp * reps / ms / 1e6, 2)}
                result["alone"].append(entry)
                log("alone", **entry)
    save_cb()

    prompt = [int(t) for t in acceptance_record(args.prompt)["prompt_token_ids"]]
    base_tokens: dict[str, Any] = {}

    def decode_run(tag: str, *, start: int = 8, action=None, every: int = 1, thread_action=None) -> dict[str, Any]:
        """``args.tokens`` tokens; from token ``start`` on, ``action()`` is called in the token callback every ``every``
        tokens (``action`` returning False: done); ``thread_action`` is started in a thread at token ``start``."""

        session.reset()
        first = session.complete(prompt, 1, stop_ids=())
        ttnn.synchronize_device(mesh)
        stamps: list[int] = []
        enqueue_ns: list[int] = []
        marks: dict[str, int] = {}
        actions = {"count": 0}
        thread_holder: dict[str, Any] = {}

        def on_token(_token_id: int) -> None:
            stamps.append(time.perf_counter_ns())
            n = len(stamps)
            if n == start:
                marks["start"] = stamps[-1]
                if thread_action is not None:
                    thread = threading.Thread(target=thread_action, args=(thread_holder,), daemon=True)
                    thread.start()
                    thread_holder["thread"] = thread
            if action is not None and n >= start and (n - start) % every == 0 and not marks.get("action_done"):
                began = time.perf_counter_ns()
                more = action()
                enqueue_ns.append(time.perf_counter_ns() - began)
                actions["count"] += 1
                if more is False:
                    marks["action_done"] = 1

        completion = session.complete(prompt + first.token_ids, args.tokens, stop_ids=(), on_token=on_token)
        stamps_end = time.perf_counter_ns()
        if "thread" in thread_holder:
            thread_holder["thread"].join()
        ttnn.synchronize_device(mesh)
        done = time.perf_counter_ns()
        gaps = [(b - a) / 1e6 for a, b in zip(stamps, stamps[1:])]
        before = gaps[1:start - 1]
        after = gaps[start - 1:]
        entry: dict[str, Any] = {
            "tag": tag, "tokens": len(stamps), "ms_per_token": round(1000 / completion.tokens_per_second, 3),
            "gap_mean_before": round(statistics.mean(before), 3) if before else None,
            "gap_mean_after": round(statistics.mean(after), 3) if after else None,
            "gap_median_after": round(statistics.median(after), 3) if after else None,
            "gap_max_after": round(max(after), 3) if after else None,
            "decode_ms_after_start": round((stamps[-1] - stamps[start - 1]) / 1e6, 2),
            "sync_after_last_token_ms": round((done - stamps_end) / 1e6, 2),
            "actions": actions["count"], "load": os.getloadavg(),
            "token_ids_hash": hash(tuple(completion.token_ids)),
        }
        if enqueue_ns:
            entry["enqueue_ms_mean"] = round(sum(enqueue_ns) / len(enqueue_ns) / 1e6, 3)
            entry["enqueue_ms_max"] = round(max(enqueue_ns) / 1e6, 3)
        if thread_holder.get("enqueue_ms") is not None:
            entry["thread_enqueue_ms"] = thread_holder["enqueue_ms"]
            entry["thread_done_ms_after_start"] = thread_holder.get("done_ms_after_start")
        if "start" in marks:
            # gaps in the first 100 / 500 ms after the start
            entry["tokens_first_100ms"] = sum(1 for s in stamps if 0 < s - marks["start"] <= 100_000_000)
            entry["tokens_first_500ms"] = sum(1 for s in stamps if 0 < s - marks["start"] <= 500_000_000)
        entry["gaps_after_head"] = [round(g, 2) for g in after[:24]]
        if tag.startswith("base"):
            base_tokens.setdefault("ids", entry["token_ids_hash"])
        entry["tokens_equal_base"] = entry["token_ids_hash"] == base_tokens.get("ids")
        log("decode_run", **{k: v for k, v in entry.items() if k != "gaps_after_head"})
        result["runs"].append(entry)
        save_cb()
        return entry

    def run_safely(tag: str, **kwargs) -> None:
        try:
            decode_run(tag, **kwargs)
        except Exception as error:  # noqa: BLE001
            result["runs"].append({"tag": tag, "error": repr(error)[:500]})
            log("decode_run_error", tag=tag, error=repr(error)[:500])
            save_cb()
            raise

    def oneshot(name: str, count: int, cq: int = 1, direction: str = "h2d"):
        def action():
            for _ in range(count):
                enqueue(direction, name, cq)
            return False
        return action

    for rep in range(3):
        run_safely(f"base{rep}")

    if args.sweep_only:
        # one-shot transfers of 64 MB x n per device on queue 1 at token 8: the decode stall vs the transfer's size
        for count in (1, 2, 4, 8, 16, 32, 64):
            for direction in ("d2h", "h2d"):
                run_safely(f"{direction}_oneshot_{64 * count}MB_cq1", action=oneshot("64MB", count, direction=direction))
        run_safely("base_end")
        session.reset()
        return result

    # 1. one-shot uploads on queue 1 at token 8
    for rep in range(2):
        run_safely(f"h2d_oneshot_2MB_cq1_r{rep}", action=oneshot("2MB", 1))
        run_safely(f"h2d_oneshot_64MB_cq1_r{rep}", action=oneshot("64MB", 1))
        run_safely(f"h2d_oneshot_1GB_cq1_r{rep}", action=oneshot("64MB", 16))
    run_safely("d2h_oneshot_1GB_cq1", action=oneshot("64MB", 16, direction="d2h"))
    run_safely(f"base3")

    # 2. small pieces, one per step (or every k steps), D2H and H2D, queue 1 and queue 0
    for direction in ("d2h", "h2d"):
        for name in ("1MB", "2MB", "8MB", "block2k", "64MB"):
            run_safely(f"{direction}_piece_{name}_every1_cq1", action=oneshot(name, 1, cq=1, direction=direction))
        run_safely(f"{direction}_piece_block2k_every4_cq1", action=oneshot("block2k", 1, cq=1, direction=direction),
                   every=4)
        for name in ("2MB", "block2k"):
            run_safely(f"{direction}_piece_{name}_every1_cq0", action=oneshot(name, 1, cq=0, direction=direction))
    run_safely("base4")

    # 3. the 1 GB upload from a helper thread (copy_host_to_device_tensor releases the GIL)
    def thread_upload(holder: dict[str, Any]) -> None:
        began = time.perf_counter_ns()
        for _ in range(16):
            enqueue("h2d", "64MB", 1)
        holder["enqueue_ms"] = round((time.perf_counter_ns() - began) / 1e6, 2)

    try:
        run_safely("h2d_thread_1GB_cq1", thread_action=thread_upload)
    except Exception:  # noqa: BLE001
        pass
    session.reset()
    return result


# ------------------------------------------------------------------------------------------------------ MoE bench


def moe_bench(chain, mesh, args) -> dict[str, Any]:
    """One resident layer's MoE forward at R rows as a trace, replayed back to back (device time per forward), with and
    without its moe_compute calls; random unrelated rows ("random") and R copies of one row ("same")."""

    import torch
    import ttnn

    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
    from models.demos.blackhole.qwen38_flash_next.ttnn.moe import HIDDEN_SIZE, Qwen38TTNNMoE

    model = chain.built_target.model
    layer = model.layers[args.moe_layer]
    mlp = layer.mlp
    result: dict[str, Any] = {"layer": args.moe_layer, "load": os.getloadavg(), "cases": []}
    mesh.set_program_cache_misses_allowed(True)
    torch.manual_seed(0)
    base_rows = torch.randn((32, HIDDEN_SIZE), dtype=torch.float32)
    base_rows = base_rows / base_rows.pow(2).mean(dim=-1, keepdim=True).sqrt()
    replays = 40
    for rows in (1, 2, 4, 5, 8, 32):
        for pattern in ("random", "same"):
            if pattern == "same" and rows == 1:
                continue
            moe = None
            hidden = None
            try:
                moe = Qwen38TTNNMoE(mlp.mesh_device, mlp.mesh_contract, mlp.weights, tt_ccl=mlp.tt_ccl,
                                    collective_topology=mlp.collective_topology, rows=rows,
                                    synchronization_policy=mlp.synchronization_policy)
                if pattern == "random":
                    host_rows = base_rows[:rows]
                else:
                    host_rows = base_rows[:1].expand(rows, HIDDEN_SIZE)
                hidden = ttnn.from_torch(
                    host_rows.reshape(1, 1, rows, HIDDEN_SIZE).to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH_SHAPE, dims=(None, 3)))
                entry: dict[str, Any] = {"rows": rows, "pattern": pattern, "fused": {
                    "moe_dense": moe.moe_dense_fused, "moe_post": moe.moe_post_fused,
                    "shared_expert": moe.shared_expert_fused}}

                def forward(return_routing: bool = False):
                    with layer.expert_streamer.layer(layer.layer_index, namespace=layer.namespace.value) as packed:
                        return moe.forward(hidden, packed[0], packed[1], return_routing=return_routing)

                # eager warm (compiles) and the routing's distinct experts
                warm = forward(return_routing=True)
                ttnn.synchronize_device(mesh)
                if warm.routing is not None:
                    try:
                        indices = ttnn.to_torch(warm.routing.indices, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0))
                        ids = indices.reshape(-1, rows, 10)[0]
                        entry["distinct_experts"] = int(torch.unique(ids.to(torch.int64)).numel())
                    except Exception as error:  # noqa: BLE001
                        entry["distinct_experts_error"] = repr(error)[:200]
                for name in ("hidden_sharded",):
                    tensor = getattr(warm, name, None)
                    if tensor is not None:
                        ttnn.deallocate(tensor)
                for variant in ("full", "no_moe_compute"):
                    if variant == "no_moe_compute":
                        moe._moe_compute = lambda *a, **k: moe.local_combine_output  # noqa: B023
                    out_holder = forward()
                    ttnn.deallocate(out_holder.hidden_sharded)
                    ttnn.synchronize_device(mesh)
                    trace_id = ttnn.begin_trace_capture(mesh, cq_id=0)
                    captured = forward()
                    ttnn.end_trace_capture(mesh, trace_id, cq_id=0)
                    ttnn.synchronize_device(mesh)
                    ttnn._ttnn_execute_trace(mesh, trace_id, cq_id=0, blocking=False)
                    ttnn.synchronize_device(mesh)
                    began = time.perf_counter_ns()
                    for _ in range(replays):
                        ttnn._ttnn_execute_trace(mesh, trace_id, cq_id=0, blocking=False)
                    ttnn.synchronize_device(mesh)
                    entry[f"{variant}_us"] = round((time.perf_counter_ns() - began) / 1e3 / replays, 2)
                    ttnn.release_trace(mesh, trace_id)
                    ttnn.deallocate(captured.hidden_sharded)
                if "full_us" in entry and "no_moe_compute_us" in entry:
                    entry["moe_compute_us"] = round(entry["full_us"] - entry["no_moe_compute_us"], 2)
                result["cases"].append(entry)
                log("moe_case", **entry)
            except Exception as error:  # noqa: BLE001
                result["cases"].append({"rows": rows, "pattern": pattern, "error": repr(error)[:500]})
                log("moe_case_error", rows=rows, pattern=pattern, error=repr(error)[:500])
            finally:
                if hidden is not None:
                    ttnn.deallocate(hidden)
                if moe is not None:
                    try:
                        moe.release_owned_buffers()
                    except Exception:  # noqa: BLE001
                        pass
    return result


if __name__ == "__main__":
    main()
