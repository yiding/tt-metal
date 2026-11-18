# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""One MoE layer's routed experts on the device (``moe_compute`` group calls) against the CPU BF4 kernel, on real
hidden states.

Inputs: the MoE inputs (``<layer>.mlp_in``) of a ``qwen38_numerics.py oracle --capture`` run (fp32, rounded to bf16 for
both sides, so both compute on the same bf16 rows). Per layer and row count R (decode 1, chunk 32, long chunk 128):

* the device MoE instance at the process TP (``QWEN38_TP`` 1, 2 or 4) with the layer's resident group slots runs its
  composed forward; hooks read the routing, the ``[10, R, 2560]`` local combine buffer (the unweighted per-(token, k)
  expert outputs ``moe_compute`` wrote, from the device owning each expert) and the routed partial (summed over the
  devices);
* the CPU BF4 kernel (``cpu.Qwen38CpuMoE``, ~1e-6 of the exact BF4 math) computes every (token, k) expert output on
  the same bf16 rows, and the weighted sum with the device's own routing.

Reports, per layer / R / variant: the per-expert-output relative error (mean, median, p90, max over the (token, k)
slots), the weighted routed sum's error, the weighted reduce's own error (the device partial against the host's fp32
weighted sum of the device's per-slot outputs), the device top-10 against the fp32 router on the same rows, and the
``moe_compute`` time per call.

``--variants`` set ``moe_compute``'s compute config per pass (``lofi`` = the model's call, LoFi with BF16 DEST;
``lofi-fp32``, ``hifi2``, ``hifi2-fp32``, ...): measurement only, by wrapping ``ttnn.experimental.moe_compute`` inside
this process; the model's own call is unchanged. Run under ``/data/tools/tt-hw`` (or the simulator) with ``QWEN38_TP``
set. Results: lab note "q38fn numerics", section "Routed experts".
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch

CACHE_ROOT = Path(os.environ.get("QWEN38_CACHE_ROOT", "/data/models/qwen38-cache"))
CHECKPOINT = Path(os.environ.get("QWEN38_CHECKPOINT", "/data/models/Qwen3.8-Flash-Next"))
VARIANTS = {
    "lofi": ("LoFi", False),
    "lofi-fp32": ("LoFi", True),
    "hifi2": ("HiFi2", False),
    "hifi2-fp32": ("HiFi2", True),
    "hifi4": ("HiFi4", False),
    "hifi4-fp32": ("HiFi4", True),
}


def _log(event: str, **values: Any) -> None:
    print(json.dumps({"t": round(time.time(), 3), "event": event, **values}, default=str), flush=True)


_ORIGINAL_MOE_COMPUTE: list = []


def install_variant(name: str) -> None:
    """Wrap ``ttnn.experimental.moe_compute`` so every later call uses the variant's compute config (``lofi`` restores
    the op as the model calls it)."""

    import ttnn

    if not _ORIGINAL_MOE_COMPUTE:
        _ORIGINAL_MOE_COMPUTE.append(ttnn.experimental.moe_compute)
    original = _ORIGINAL_MOE_COMPUTE[0]
    if name == "lofi":
        ttnn.experimental.moe_compute = original
        return
    fidelity, fp32 = VARIANTS[name]

    def moe_compute(*args, **kwargs):
        kwargs["math_fidelity"] = getattr(ttnn.MathFidelity, fidelity)
        kwargs["fp32_dest_acc_en"] = fp32
        return original(*args, **kwargs)

    ttnn.experimental.moe_compute = moe_compute


def per_slot_reference(cpu, layer: int, hidden: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """``[10, R, 2560]`` fp32: every (k, token) expert's unweighted output on the bf16 rows (CPU BF4 kernel: the
    expert listed ten times with scores (1, 0, ..., 0))."""

    rows, top_k = indices.shape
    scores = torch.zeros(rows, top_k)
    scores[:, 0] = 1.0
    out = []
    for k in range(top_k):
        repeated = indices[:, k : k + 1].repeat(1, top_k).contiguous()
        parts = [
            cpu.routed(layer, hidden[s : s + 32].contiguous(), repeated[s : s + 32].contiguous(), scores[s : s + 32])
            for s in range(0, rows, 32)
        ]
        out.append(torch.cat(parts))
    return torch.stack(out)


def run(args: argparse.Namespace) -> dict[str, Any]:
    import ttnn

    from models.demos.blackhole.qwen38_flash_next.checkpoint import Qwen38Checkpoint
    from models.demos.blackhole.qwen38_flash_next.cpu import Qwen38CpuMoE
    from models.demos.blackhole.qwen38_flash_next.tt.moe import Qwen38MoEWeights
    from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import (
        BF4GroupCacheIdentity,
        Qwen38BF4GroupCache,
        live_ring_size,
        load_layer_groups,
    )
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (
        FABRIC_CONFIG,
        MESH_SHAPE,
        TP_SIZE,
        Qwen38MeshContract,
    )
    from models.demos.blackhole.qwen38_flash_next.ttnn.moe import HIDDEN_SIZE, Qwen38TTNNMoE, Qwen38TTNNMoEWeights

    torch.set_num_threads(8)
    capture = torch.load(Path(args.capture) / "capture.pt") if Path(args.capture).is_dir() else torch.load(args.capture)
    tensors = capture["tensors"]
    checkpoint = Qwen38Checkpoint(CHECKPOINT)
    if TP_SIZE > 1:
        ttnn.set_fabric_config(
            FABRIC_CONFIG["config"], FABRIC_CONFIG["reliability_mode"], None, FABRIC_CONFIG["fabric_tensix_config"]
        )
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(*MESH_SHAPE), l1_small_size=24576, num_command_queues=1, trace_region_size=0
    )
    report: dict[str, Any] = {"tp": TP_SIZE, "variants": args.variants, "cases": []}
    tt_ccl = None
    try:
        if TP_SIZE > 1:
            from models.ttt_compat.tt.ccl import TT_CCL

            tt_ccl = TT_CCL(mesh)
        contract = Qwen38MeshContract(tuple(int(device) for device in mesh.get_device_ids()))
        cache = Qwen38BF4GroupCache(CACHE_ROOT / "caches", BF4GroupCacheIdentity.for_ring(live_ring_size(mesh)))
        cpu = Qwen38CpuMoE(cache.root, layers=args.layers, threads=args.cpu_threads)
        small = Path(args.small_cache)
        small.mkdir(parents=True, exist_ok=True)
        experts_per_device = 512 // TP_SIZE
        for layer in args.layers:
            weights = Qwen38TTNNMoEWeights.from_checkpoint(
                checkpoint, None, mesh, contract, small, layer_index=layer, tt_metal_sha="0" * 40
            )
            router_weight = Qwen38MoEWeights(checkpoint, None, layer_index=layer, tp_size=1).router_weight.float()
            slots = load_layer_groups(cache, mesh, contract, "backbone", layer)
            rows_all = tensors[f"{layer}.mlp_in"].float().to(torch.bfloat16)
            try:
                for variant in args.variants:
                    install_variant(variant)
                    for rows in args.rows:
                        moe = Qwen38TTNNMoE(mesh, contract, weights, tt_ccl=tt_ccl, rows=rows)
                        seen: dict[str, Any] = {}
                        routed_partial = Qwen38TTNNMoE._routed_partial

                        def hook(self_, full_hidden, routing, w01, w2, _orig=routed_partial, **kwargs):
                            out = _orig(self_, full_hidden, routing, w01, w2, **kwargs)
                            seen["combine"] = [
                                ttnn.to_torch(part).float()
                                for part in ttnn.get_device_tensors(self_.local_combine_output)
                            ]
                            seen["partial"] = sum(ttnn.to_torch(part).float() for part in ttnn.get_device_tensors(out))
                            seen["indices"] = ttnn.to_torch(ttnn.get_device_tensors(routing.indices)[0]).to(torch.int64)
                            seen["scores"] = ttnn.to_torch(ttnn.get_device_tensors(routing.scores)[0]).float()
                            return out

                        Qwen38TTNNMoE._routed_partial = hook
                        if rows == 1:  # decode rows spread over the sequence
                            step = max(1, rows_all.shape[0] // args.decode_rows)
                            blocks = [rows_all[s : s + 1] for s in range(0, rows_all.shape[0], step)][
                                : args.decode_rows
                            ]
                        else:
                            blocks = [rows_all[s : s + rows] for s in range(0, rows_all.shape[0] - rows + 1, rows)]
                            blocks = blocks[: args.blocks]
                        slot_errors: list[float] = []
                        sums = {"routed_rel": [], "reduce_rel": [], "router_rows_differing": 0, "router_swaps": 0}
                        swap_margins: list[float] = []  # fp32 logit of the expert dropped minus the one taken
                        boundary_gaps: list[float] = []  # fp32 logit gap between the 10th and the 11th expert
                        worst: list[tuple[float, int, int]] = []
                        try:
                            for block_index, hidden in enumerate(blocks):
                                device_hidden = ttnn.from_torch(
                                    hidden.reshape(1, 1, rows, HIDDEN_SIZE),
                                    dtype=ttnn.bfloat16,
                                    layout=ttnn.TILE_LAYOUT,
                                    device=mesh,
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                    mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH_SHAPE, dims=(None, 3)),
                                )
                                result = moe.forward(device_hidden, *slots)
                                ttnn.synchronize_device(mesh)
                                ttnn.deallocate(result.hidden_sharded)
                                ttnn.deallocate(device_hidden)
                                indices = seen["indices"].reshape(rows, -1) & 0xFFFF
                                scores = seen["scores"].reshape(rows, -1)
                                # per (k, token): the slot from the device owning the expert
                                combine = torch.zeros(indices.shape[1], rows, HIDDEN_SIZE)
                                for device, part in enumerate(seen["combine"]):
                                    part = part.reshape(indices.shape[1], -1, HIDDEN_SIZE)[:, :rows]
                                    owned = (indices.T // experts_per_device) == device  # [10, R]
                                    combine[owned] = part[owned]
                                reference = per_slot_reference(cpu, layer, hidden, indices)
                                delta = (combine - reference).double().norm(dim=-1)
                                relative = delta / reference.double().norm(dim=-1).clamp_min(1e-30)
                                slot_errors.extend(relative.flatten().tolist())
                                for k in range(indices.shape[1]):
                                    for t in range(rows):
                                        worst.append(
                                            (float(relative[k, t]), int(indices[t, k]), block_index * rows + t)
                                        )
                                weighted_ref = (scores.T.unsqueeze(-1) * reference).sum(0)
                                weighted_dev = (scores.T.unsqueeze(-1) * combine).sum(0)
                                partial = seen["partial"].reshape(rows, HIDDEN_SIZE)
                                sums["routed_rel"].append(
                                    float((partial - weighted_ref).norm() / weighted_ref.norm().clamp_min(1e-30))
                                )
                                sums["reduce_rel"].append(
                                    float((partial - weighted_dev).norm() / weighted_dev.norm().clamp_min(1e-30))
                                )
                                logits = hidden.float() @ router_weight.T
                                ranked = torch.argsort(logits, dim=-1, descending=True)
                                fp32_indices = ranked[:, : indices.shape[1]]
                                for row, (a, b) in enumerate(zip(indices, fp32_indices)):
                                    taken = sorted(set(a.tolist()) - set(b.tolist()), key=lambda e: -logits[row, e])
                                    dropped = sorted(set(b.tolist()) - set(a.tolist()), key=lambda e: logits[row, e])
                                    sums["router_rows_differing"] += len(taken) > 0
                                    sums["router_swaps"] += len(taken)
                                    swap_margins.extend(
                                        float(logits[row, d] - logits[row, t]) for d, t in zip(dropped, taken)
                                    )
                                    k = indices.shape[1]
                                    boundary_gaps.append(
                                        float(logits[row, ranked[row, k - 1]] - logits[row, ranked[row, k]])
                                    )
                            # moe_compute time per call (the forward's group calls; resident, synchronized per forward)
                            device_hidden = ttnn.from_torch(
                                blocks[0].reshape(1, 1, rows, HIDDEN_SIZE),
                                dtype=ttnn.bfloat16,
                                layout=ttnn.TILE_LAYOUT,
                                device=mesh,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH_SHAPE, dims=(None, 3)),
                            )
                            Qwen38TTNNMoE._routed_partial = routed_partial
                            timing = time_forward(ttnn, mesh, moe, device_hidden, slots, args.timing_iterations)
                            ttnn.deallocate(device_hidden)
                        finally:
                            Qwen38TTNNMoE._routed_partial = routed_partial
                            moe.release_owned_buffers()
                        slot_errors.sort()
                        worst.sort(reverse=True)
                        case = {
                            "variant": variant,
                            "layer": layer,
                            "rows": rows,
                            "blocks": len(blocks),
                            "slots": len(slot_errors),
                            "slot_rel_mean": statistics.fmean(slot_errors),
                            "slot_rel_median": slot_errors[len(slot_errors) // 2],
                            "slot_rel_p90": slot_errors[(9 * len(slot_errors)) // 10],
                            "slot_rel_max": slot_errors[-1],
                            "worst_slots": [{"rel": w[0], "expert": w[1], "row": w[2]} for w in worst[:5]],
                            "routed_rel_mean": statistics.fmean(sums["routed_rel"]),
                            "reduce_rel_mean": statistics.fmean(sums["reduce_rel"]),
                            "router_rows_differing": sums["router_rows_differing"],
                            "router_swaps": sums["router_swaps"],
                            "router_rows": len(blocks) * rows,
                            "router_swap_margins": swap_margins,
                            "router_boundary_gap_median": statistics.median(boundary_gaps) if boundary_gaps else None,
                            **timing,
                        }
                        report["cases"].append(case)
                        _log(
                            "case", **{k: v for k, v in case.items() if k not in ("worst_slots", "router_swap_margins")}
                        )
            finally:
                for tensor in slots[0] + slots[1]:
                    ttnn.deallocate(tensor)
        cpu.close()
    finally:
        ttnn.close_mesh_device(mesh)
        if TP_SIZE > 1:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))
    return report


def time_forward(ttnn, mesh, moe, device_hidden, slots, iterations: int) -> dict[str, float]:
    """The whole eager MoE forward (synchronized per call) and, inside it, the summed device time of the moe_compute
    calls alone (each call bracketed by device synchronizations)."""

    if iterations <= 0:
        return {}
    for _ in range(2):
        ttnn.deallocate(moe.forward(device_hidden, *slots).hidden_sharded)
    ttnn.synchronize_device(mesh)
    started = time.perf_counter()
    for _ in range(iterations):
        ttnn.deallocate(moe.forward(device_hidden, *slots).hidden_sharded)
        ttnn.synchronize_device(mesh)
    forward_ms = (time.perf_counter() - started) * 1e3 / iterations
    original = ttnn.experimental.moe_compute
    elapsed: list[float] = []

    def timed(*args, **kwargs):
        ttnn.synchronize_device(mesh)
        begin = time.perf_counter()
        outputs = original(*args, **kwargs)
        ttnn.synchronize_device(mesh)
        elapsed.append(time.perf_counter() - begin)
        return outputs

    ttnn.experimental.moe_compute = timed
    try:
        for _ in range(iterations):
            ttnn.deallocate(moe.forward(device_hidden, *slots).hidden_sharded)
        ttnn.synchronize_device(mesh)
    finally:
        ttnn.experimental.moe_compute = original
    per_forward = sum(elapsed) * 1e3 / iterations
    return {
        "forward_ms": forward_ms,
        "moe_compute_ms_per_forward": per_forward,
        "calls_per_forward": len(elapsed) / iterations,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--capture", required=True, help="an oracle --capture run (directory or capture.pt)")
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 20, 40])
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 32, 128])
    parser.add_argument("--decode-rows", type=int, default=24, help="R=1 forwards per layer")
    parser.add_argument("--blocks", type=int, default=1, help="R>1 blocks per layer")
    parser.add_argument("--variants", choices=tuple(VARIANTS), nargs="+", default=["lofi"])
    parser.add_argument("--timing-iterations", type=int, default=10)
    parser.add_argument("--cpu-threads", type=int, default=16)
    parser.add_argument("--small-cache", default=str(CACHE_ROOT / "caches" / "numerics-moe-small"))
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
