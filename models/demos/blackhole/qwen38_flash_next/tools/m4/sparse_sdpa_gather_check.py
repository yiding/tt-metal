# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""M4 W2: sparse_sdpa's decode cost by index pattern (one device, no model).

The decode step's sparse_sdpa (one query row, 32 padded heads, a ``[1,1,C,512]`` ROW_MAJOR bf16 cache, 2048 + tail
token ids) for index rows of the same count but different layout: a contiguous prefix, 512 random 4-row blocks in
score order (unsorted), the same blocks sorted ascending, and a half-length contiguous row (the 1k-position case).
Times each as a captured trace replayed back to back.
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from models.demos.blackhole.qwen38_flash_next.ttnn.qsa import (
    HEAD_DIM,
    KV_ROW_WIDTH,
    LOCAL_KV_WIDTH,
    MASKED_INDEX,
    SPARSE_INDEX_CAPACITY,
    SPARSE_QUERY_HEADS,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-rows", type=int, default=262144)
    parser.add_argument("--replays", type=int, default=200)
    parser.add_argument("--out")
    args = parser.parse_args()

    import ttnn

    device = ttnn.open_device(device_id=0, trace_region_size=8 << 20)
    rm, dram = ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG
    C = args.cache_rows
    g = torch.Generator().manual_seed(0)
    cache = ttnn.from_torch(
        (torch.randn(1, 1, C, KV_ROW_WIDTH, generator=g) * 0.5).to(torch.bfloat16),
        dtype=ttnn.bfloat16, layout=rm, device=device, memory_config=dram,
    )
    query = ttnn.from_torch(
        (torch.randn(1, SPARSE_QUERY_HEADS, 1, KV_ROW_WIDTH, generator=g) * 0.5).to(torch.bfloat16),
        dtype=ttnn.bfloat16, layout=rm, device=device, memory_config=dram,
    )
    config = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )

    def row(ids):
        full = torch.full((SPARSE_INDEX_CAPACITY,), MASKED_INDEX, dtype=torch.int64)
        full[: len(ids)] = torch.as_tensor(ids, dtype=torch.int64)
        return full.reshape(1, 1, 1, -1)

    blocks = torch.randperm(C // 4 - 1, generator=g)[:512]
    expanded = (blocks.reshape(-1, 1) * 4 + torch.arange(4)).reshape(-1)
    patterns = {
        "contiguous_2048": row(torch.arange(2048)),
        "contiguous_1016": row(torch.arange(1016)),
        "blocks_unsorted_2048": row(expanded),
        "blocks_sorted_2048": row(expanded.sort().values),
        "blocks_unsorted_1024": row(expanded[:1024]),
        "blocks_in_32k_unsorted_2048": row(((torch.randperm(8191, generator=g)[:512].reshape(-1, 1) * 4) + torch.arange(4)).reshape(-1)),
    }
    indices = ttnn.from_torch(patterns["contiguous_2048"], dtype=ttnn.uint32, layout=rm, device=device, memory_config=dram)

    def run():
        return ttnn.transformer.sparse_sdpa(
            query, cache, indices, LOCAL_KV_WIDTH, kv_format=ttnn.transformer.SparseKVFormat.BF16,
            scale=HEAD_DIM**-0.5, k_chunk_size=ttnn.TILE_SIZE, compute_kernel_config=config,
        )

    out = run()
    ttnn.deallocate(out)
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    out = run()
    ttnn.end_trace_capture(device, tid, cq_id=0)
    timing = {}
    for name, ids in patterns.items():
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(ids, dtype=ttnn.uint32, layout=rm), indices)
        ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
        started = time.perf_counter()
        for _ in range(args.replays):
            ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(device)
        timing[name] = round((time.perf_counter() - started) / args.replays * 1e6, 1)
        print(json.dumps({"pattern": name, "us_per_call": timing[name]}), flush=True)
    ttnn.release_trace(device, tid)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "timing_us": timing}, f, indent=1)
    ttnn.close_device(device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
