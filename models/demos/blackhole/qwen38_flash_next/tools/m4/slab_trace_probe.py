"""W24 probe: what traced slab layer bodies would cost and save ([[2026-11-23 - q38fn prefill traces]]).

Opens the TP2 chain as ``m4_chain_bench`` does, then, with the program cache open again (no decode replay follows),
captures single decoder-layer bodies of the streamed prefill's slab forms as metal traces and reports per layer kind
(GDN resident / GDN offloaded / QSA / PLE layer) and form:

- the host enqueue time of the eager body (synchronized before and after, as W22's isolated mode) vs a replay's;
- the device time of both (enqueue + drain);
- the DRAM a capture keeps (the trace buffer, per bank) and the eager body's transient peak (sampled before every
  deallocation: the working set a trace's intermediates would reserve);
- the replay vs the last eager output (informational only: the layer carries advance between the runs).

Run under tt-hw + hwguard through ``validation/prefill-trace/run.sh OUT models...tools.m4.slab_trace_probe -- ...``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

T0 = time.monotonic()
CHECKPOINT = Path(os.environ.get("QWEN38_CHECKPOINT", "/data/models/Qwen3.8-Flash-Next"))
CACHE_ROOT = Path(os.environ.get("QWEN38_CACHE_ROOT", "/data/models/qwen38-cache"))


def log(event: str, **fields: Any) -> None:
    print(json.dumps({"since": round(time.monotonic() - T0, 1), "event": event, **fields}, default=str), flush=True)


def dram_allocated_per_bank(mesh) -> int:
    import ttnn

    view = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    return int(view.total_bytes_allocated_per_bank)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--position", type=int, default=8192, help="the probed pass's absolute start position")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import torch
    import ttnn

    from models.demos.blackhole.qwen38_flash_next.chat import Qwen38OfficialChatTemplate
    from models.demos.blackhole.qwen38_flash_next.tools import hardware_profiles, runtime_admission
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chain_build import (
        Qwen38ChainConfig, build_chain, cache_layout, chain_plan, check_chain, open_chain_mesh, prepare_chain_cpu)
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatSession, resolve_route
    from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module
    from models.demos.blackhole.qwen38_flash_next.ttnn import streamed_prefill as sp
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE
    from models.demos.blackhole.qwen38_flash_next.ttnn.layer import Qwen38TTNNLayerType

    profile_name = f"p150-x2-tp{TP_SIZE}"
    config = Qwen38ChainConfig(
        checkpoint=CHECKPOINT,
        **cache_layout(CACHE_ROOT, f"c{args.context}-{profile_name}"),
        tp=TP_SIZE, allocated_context=args.context, prefill_mode="chunked", sampling=True,
        device_sampler=True, mtp=None, verify_locks=False)
    plan = chain_plan(config)
    profile, _ = resolve_route(hardware_profiles.resolve_hardware_profile(profile_name))
    identity = runtime_admission.checkout_identity()
    report: dict[str, Any] = {"context": args.context, "tp": TP_SIZE, "load_at_start": os.getloadavg(), "probes": []}

    def save() -> None:
        (out / "probe.json").write_text(json.dumps(report, indent=1, default=str))

    template = Qwen38OfficialChatTemplate(CHECKPOINT)
    prepared_cpu = prepare_chain_cpu(config, physical_ids=profile.route, identity=identity, marker=lambda p: None)
    mesh, _topology = open_chain_mesh(plan, profile, marker=lambda p: None)
    chain = None
    traces: list[int] = []
    try:
        chain = build_chain(plan, prepared_cpu, mesh, marker=lambda p: log("phase", phase=p))
        session = Qwen38ChatSession(chain, template, prefill_mode="chunked")
        check_chain(plan, chain, session)
        report["residency"] = {k: chain.expert_residency.get(k) for k in ("resident", "offloaded")}
        streamer = chain.prefill_runner.streamer
        runner = sp.Qwen38StreamedPrefill(
            chain.built_target.model, chain.mesh, chain.state, chain.chunk_state, streamer=streamer,
            forced_step=lambda token, context: context, long_chunk_state=getattr(chain, "long_chunk_state", None),
            slab_state=getattr(chain, "slab_states", None) or getattr(chain, "slab_state", None),
        )
        model, state = runner.model, runner.state
        session.reset()
        # Tool-only: the probe compiles nothing new on purpose, but a capture after the decode captures is outside the
        # chain's contract; no decode replay follows.
        mesh.set_program_cache_misses_allowed(True)

        layers = list(model.layers)
        keys = [(layer.namespace.value, layer.layer_index) for layer in layers]
        resident = streamer.resident_keys()
        gdn = [i for i, l in enumerate(layers) if l.layer_type is not Qwen38TTNNLayerType.QSA and i != sp.PLE_LAYER]
        qsa = [i for i, l in enumerate(layers) if l.layer_type is Qwen38TTNNLayerType.QSA]
        picks = {
            "gdn_resident": next(i for i in gdn if keys[i] in resident),
            "gdn_offloaded": next((i for i in gdn if keys[i] not in resident), None),
            "qsa_resident": next((i for i in qsa if keys[i] in resident), None),
            "qsa_offloaded": next((i for i in qsa if keys[i] not in resident), None),
            "ple": sp.PLE_LAYER,
        }
        report["picks"] = picks
        report["layer_kinds"] = {"gdn": len(gdn) + 1, "qsa": len(qsa)}  # the PLE layer is a GDN layer
        log("picks", **picks)

        for form in sp._slab_forms(runner.slab_state):
            rows = int(form.rows)
            tokens = tuple(1000 + (index * 7919) % 50000 for index in range(rows))
            item = sp.Qwen38StreamedPass("slab", form, tokens, rows, None, 0, args.position)
            prepared, _ = runner._prepare([item], None, None)
            streamer.begin(keys)
            originals = [layer.expert_streamer for layer in layers]
            for layer in layers:
                layer.expert_streamer = streamer  # as Qwen38StreamedPrefill._prefill does for its run
            try:
                residuals, ropes, scalars, selectors, paddings, owned = runner._group_inputs([item], prepared)
                source = residuals[0]
                for kind, layer_index in picks.items():
                    if layer_index is None:
                        continue
                    layer = layers[layer_index]
                    streamer.stage(layer.layer_index, namespace=keys[layer_index][0])
                    is_qsa = layer.layer_type is Qwen38TTNNLayerType.QSA
                    score_blocks = sp._score_blocks(model, item)

                    def body(residual):
                        ple_rows = None
                        if layer_index == sp.PLE_LAYER:
                            ple_rows = form.ple_rows
                        chunk = (
                            qsa_module.derive_qsa_chunk_inputs(
                                scalars[0], model.qsa_position_constants, form.qsa_chunk_constants,
                                score_blocks=score_blocks,
                            )
                            if is_qsa else None
                        )
                        result = layer.forward_chunk_generic(
                            residual, state.layers[layer_index], form.layers[layer_index],
                            prepared_ple_rows=ple_rows, rope_rows=ropes[0], qsa_chunk=chunk,
                            qsa_chunk_constants=form.qsa_chunk_constants, selectors=None, padding=None,
                        )
                        if chunk is not None:
                            chunk.deallocate()
                        return result

                    if layer_index == sp.PLE_LAYER:
                        ttnn.copy_host_to_device_tensor(prepared[0].embedding_rows, form.ple_rows.embedding_rows)
                    entry: dict[str, Any] = {"kind": kind, "layer": layer_index, "rows": rows,
                                             "score_blocks": score_blocks}
                    # eager, isolated: host enqueue and device time
                    eager_host, eager_total, eager_out = [], [], None
                    for _ in range(args.reps):
                        x = ttnn.clone(source, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                        ttnn.synchronize_device(mesh)
                        started = time.perf_counter_ns()
                        y = body(x)
                        eager_host.append((time.perf_counter_ns() - started) / 1e6)
                        ttnn.synchronize_device(mesh)
                        eager_total.append((time.perf_counter_ns() - started) / 1e6)
                        if eager_out is not None:
                            ttnn.deallocate(eager_out)
                        eager_out = y
                    # the working set: allocated bytes sampled before each deallocation of one more eager run
                    base = dram_allocated_per_bank(mesh)
                    peak = [base]
                    original_deallocate = ttnn.deallocate

                    def sampling_deallocate(*a, **k):
                        peak[0] = max(peak[0], dram_allocated_per_bank(mesh))
                        return original_deallocate(*a, **k)

                    x = ttnn.clone(source, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    ttnn.deallocate = sampling_deallocate
                    try:
                        y = body(x)
                    finally:
                        ttnn.deallocate = original_deallocate
                    ttnn.synchronize_device(mesh)
                    ttnn.deallocate(y)
                    entry["eager_peak_bytes_per_bank"] = peak[0] - base
                    eager_image = ttnn.to_torch(ttnn.get_device_tensors(eager_out)[0])
                    ttnn.deallocate(eager_out)
                    # capture: the input through a fixed buffer, the output copied back into it
                    io = ttnn.clone(source, memory_config=ttnn.DRAM_MEMORY_CONFIG)

                    def traced_step():
                        y = body(ttnn.clone(io, memory_config=ttnn.DRAM_MEMORY_CONFIG))
                        ttnn.copy(y, io)
                        ttnn.deallocate(y)

                    traced_step()  # eager once: every program of the captured sequence is in the cache
                    ttnn.copy(source, io)
                    ttnn.synchronize_device(mesh)
                    before = dram_allocated_per_bank(mesh)
                    free_before = sp_free_blocks(mesh)
                    trace_id = ttnn.begin_trace_capture(mesh, cq_id=0)
                    try:
                        traced_step()
                    finally:
                        ttnn.end_trace_capture(mesh, trace_id, cq_id=0)
                    traces.append(trace_id)
                    ttnn.synchronize_device(mesh)
                    after = dram_allocated_per_bank(mesh)
                    entry["trace_bytes_per_bank"] = after - before
                    entry["free_blocks_before"] = free_before[:4]
                    entry["free_blocks_after"] = sp_free_blocks(mesh)[:4]
                    replay_host, replay_total = [], []
                    for rep in range(args.reps):
                        ttnn.copy(source, io)
                        ttnn.synchronize_device(mesh)
                        started = time.perf_counter_ns()
                        ttnn.execute_trace(mesh, trace_id, cq_id=0, blocking=False)
                        replay_host.append((time.perf_counter_ns() - started) / 1e6)
                        ttnn.synchronize_device(mesh)
                        replay_total.append((time.perf_counter_ns() - started) / 1e6)
                    replay_image = ttnn.to_torch(ttnn.get_device_tensors(io)[0])
                    ttnn.deallocate(io)
                    entry.update(
                        eager_host_ms=eager_host, eager_total_ms=eager_total,
                        replay_host_ms=replay_host, replay_total_ms=replay_total,
                        # GDN / QSA carries advance between runs, so equality is expected only for a layer whose
                        # output does not depend on its carry at this position; reported, not asserted
                        bitwise_vs_last_eager=bool(torch.equal(eager_image, replay_image)),
                        max_abs_diff=float((eager_image.float() - replay_image.float()).abs().max()),
                    )
                    report["probes"].append(entry)
                    log("probe", **{k: v for k, v in entry.items() if "free_blocks" not in k})
                    save()
            finally:
                for residual in residuals:
                    ttnn.deallocate(residual)
                for tensor in owned:
                    ttnn.deallocate(tensor)
                streamer.end()
                for layer, original in zip(layers, originals):
                    layer.expert_streamer = original
        report["load_at_end"] = os.getloadavg()
        save()
    finally:
        for trace_id in traces:
            ttnn.release_trace(mesh, trace_id)
        if chain is not None:
            chain.close()
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def sp_free_blocks(mesh) -> list:
    from models.demos.blackhole.qwen38_flash_next.ttnn.chunk_pipeline import dram_free_blocks

    blocks = sorted(dram_free_blocks(mesh), key=lambda block: -block[1])
    return blocks


if __name__ == "__main__":
    main()
