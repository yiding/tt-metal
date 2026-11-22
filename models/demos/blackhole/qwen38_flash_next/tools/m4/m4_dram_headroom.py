# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""M4 W13 (no device): resident expert layers for a second decode lane at TP2, from a ``m4_meas2_bench --state``
record of the 262k build (free DRAM before the expert placement, the residency rule's reserves, the measured
per-conversation state and trace DRAM).

The residency rule (``ttnn/hybrid.plan_residency``): layers = floor((free - workspace - 2 streaming slots - trace
reserve - extra) / layer bytes). ``extra`` is what a B=2 layout adds per device over today's one-conversation build.

usage: python -m ...tools.m4.m4_dram_headroom BENCH_JSON [--trace-extra-mb 100] [--no-snapshot]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

KV_BYTES_PER_TOKEN = 12 * 1024  # 12 QSA layers x 1024 B packed KV per token per device (TP2)
INDEX_BYTES_PER_TOKEN = 12 * 64


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("bench")
    parser.add_argument("--trace-extra-mb", type=float, default=100.0,
                        help="trace DRAM a B=2 decode trace set adds beyond today's reserve's real use (estimate)")
    parser.add_argument("--no-snapshot", action="store_true", help="no prompt-end snapshot for the second lane")
    args = parser.parse_args()
    bench = json.loads(Path(args.bench).read_text())
    residency = bench["residency"]
    families = bench["state"]["families"]
    banks = bench["memory_after_open"]["num_banks"]
    scratch = bench.get("memory_after_scratch", {}).get("total_bytes_allocated_per_bank", 0) * banks
    free = residency["free_bytes_per_device"] + scratch  # as without this bench's scratch buffers
    workspace = residency["workspace_bytes_per_device"]
    slots = residency["streaming_slot_bytes_per_device"]
    reserve = residency["trace_bytes_per_device"]
    layer = residency["expert_layer_bytes_per_device"]
    traces = bench["trace_dram_bytes_per_bank"]
    traces_used = sum(v or 0 for v in traces.values() if isinstance(v, int)) * banks

    def family(name: str) -> int:
        return sum(entry["bytes"] for key, entry in families.items() if key.endswith(name) and key.startswith("state"))

    context = bench["context"]
    lane = {
        "recurrent (GDN, fp32)": family(".attention.recurrent"),
        "conv rings (GDN, PLE): spare rows of the 32-row tiles": 0,
        "kv_staging + raw_key_ring": family(".attention.kv_staging") + family(".attention.raw_key_ring"),
        "rows-2 MoE combine buffers (48 x [10, 2, 2560] bf16)": 48 * 10 * 2 * 2560 * 2,
        "sampler rows (32-row padded today)": 0,
        "prompt-end snapshot": 0 if args.no_snapshot else sum(
            entry["bytes"] for key, entry in families.items() if key.startswith("snapshot")),
    }
    lane_fixed = sum(lane.values())
    index_flat = family(".attention.compressed_index_cache")
    kv_today = family(".attention.packed_kv_cache")
    trace_extra = int(args.trace_extra_mb * 1e6)
    budget_today = free - workspace - slots - reserve
    print(f"free before placement {free/1e9:.3f} GB/device ({bench['context']} build, no scratch); workspace {workspace/1e9:.3f}, "
          f"slots {slots/1e9:.3f}, trace reserve {reserve/1e9:.3f} (traces really use {traces_used/1e9:.3f}); "
          f"layer {layer/1e9:.4f}")
    print(f"today: budget {budget_today/1e9:.3f} GB = {budget_today/layer:.2f} layers -> {int(budget_today // layer)}")
    print("second-lane fixed state per device:")
    for key, value in lane.items():
        print(f"  {key}: {value/1e6:.1f} MB")
    print(f"  total {lane_fixed/1e6:.1f} MB; flat index per lane {index_flat/1e6:.1f} MB; KV today {kv_today/1e9:.3f} GB")
    rows = [("two flat caches", context, 2 * context)]
    for pool in (262144, 393216, 524288) if context == 262144 else ():
        rows.append((f"paged KV pool {pool} tokens (index flat per lane)", pool, pool))
    print("| layout | extra GB/device | budget GB | layers (exact) | resident | with trace reserve = real use + B=2 extra |")
    print("|---|---|---|---|---|---|")
    for label, _, kv_tokens in rows:
        extra_kv = kv_tokens * KV_BYTES_PER_TOKEN - kv_today
        extra = extra_kv + index_flat + lane_fixed + trace_extra
        budget = budget_today - extra
        trimmed = budget + reserve - traces_used  # a reserve trimmed to what the traces use
        print(f"| {label} | {extra/1e9:.3f} | {budget/1e9:.3f} | {budget/layer:.2f} | {int(budget // layer)} | "
              f"{int(trimmed // layer)} ({trimmed/layer:.2f}) |")


if __name__ == "__main__":
    main()
