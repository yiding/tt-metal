# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""M4 W7: sparse_sdpa ``num_key_splits`` (flash-decode key split) timing and error, one device, no model.

The QSA decode / MTP-verify sparse_sdpa shapes (32 padded heads, a ROW_MAJOR bf16 ``[1,1,C,KV_ROW_WIDTH]`` cache,
``SPARSE_INDEX_CAPACITY`` index slots, k_chunk 32, the model's HiFi4 fp32-DEST config) at several valid-key counts
and split counts. Each (rows, splits) program is captured once as a trace and replayed back to back at every key
count (the index row is rewritten in place: the split is dealt on device). Errors are vs a float64 torch reference
on the same bf16 inputs, for the split and the unsplit (``off``) program.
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
    QUERY_HEADS_PER_DEVICE,
    SPARSE_INDEX_CAPACITY,
    SPARSE_QUERY_HEADS,
)


def reference(query, cache, ids, rows):
    out = torch.zeros(1, SPARSE_QUERY_HEADS, rows, LOCAL_KV_WIDTH, dtype=torch.float64)
    for r in range(rows):
        valid = ids[0, 0, r]
        valid = valid[valid != MASKED_INDEX]
        keys = cache[0, 0, valid].double()
        q = query[0, :, r].double()
        w = torch.softmax(q @ keys.T * HEAD_DIM**-0.5, dim=-1)
        out[0, :, r] = w @ keys[:, :LOCAL_KV_WIDTH]
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-rows", type=int, default=65536)
    parser.add_argument("--replays", type=int, default=200)
    parser.add_argument("--splits", default="off,4,8,12,16,24,32,48,64")
    parser.add_argument("--keys", default="85,1016,2048,2055")
    parser.add_argument("--rows", default="1,32")
    parser.add_argument("--out")
    args = parser.parse_args()

    import ttnn

    device = ttnn.open_device(device_id=0, trace_region_size=8 << 20)
    rm, dram = ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG
    C = args.cache_rows
    g = torch.Generator().manual_seed(0)
    cache_host = (torch.randn(1, 1, C, KV_ROW_WIDTH, generator=g) * 0.5).to(torch.bfloat16)
    cache = ttnn.from_torch(cache_host, dtype=ttnn.bfloat16, layout=rm, device=device, memory_config=dram)
    config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    grid = device.compute_with_storage_grid_size()
    results = []
    for rows in [int(r) for r in args.rows.split(",")]:
        q_host = torch.zeros(1, SPARSE_QUERY_HEADS, rows, KV_ROW_WIDTH)
        # The model's query: the local heads, the rest zero (padding heads).
        q_host[:, :QUERY_HEADS_PER_DEVICE] = torch.randn(1, QUERY_HEADS_PER_DEVICE, rows, KV_ROW_WIDTH, generator=g) * 2
        q_host = q_host.to(torch.bfloat16)
        query = ttnn.from_torch(q_host, dtype=ttnn.bfloat16, layout=rm, device=device, memory_config=dram)
        id_rows = {}
        for n in [int(k) for k in args.keys.split(",")]:
            ids = torch.full((1, 1, rows, SPARSE_INDEX_CAPACITY), MASKED_INDEX, dtype=torch.int64)
            for r in range(rows):
                ids[0, 0, r, :n] = torch.randperm(C, generator=g)[:n]
            id_rows[n] = ids
        indices = ttnn.from_torch(
            id_rows[max(id_rows)], dtype=ttnn.uint32, layout=rm, device=device, memory_config=dram
        )
        refs = {n: reference(q_host, cache_host, ids, rows) for n, ids in id_rows.items()}
        for split in args.splits.split(","):
            splits = None if split == "off" else int(split)

            def run():
                return ttnn.transformer.sparse_sdpa(
                    query,
                    cache,
                    indices,
                    LOCAL_KV_WIDTH,
                    kv_format=ttnn.transformer.SparseKVFormat.BF16,
                    scale=HEAD_DIM**-0.5,
                    k_chunk_size=ttnn.TILE_SIZE,
                    compute_kernel_config=config,
                    num_key_splits=splits,
                )

            ttnn.deallocate(run())
            tid = ttnn.begin_trace_capture(device, cq_id=0)
            out = run()
            ttnn.end_trace_capture(device, tid, cq_id=0)
            for n, ids in id_rows.items():
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(ids, dtype=ttnn.uint32, layout=rm), indices)
                ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
                got = ttnn.to_torch(out).double()
                err = (got - refs[n])[:, :QUERY_HEADS_PER_DEVICE].abs()
                started = time.perf_counter()
                for _ in range(args.replays):
                    ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(device)
                us = (time.perf_counter() - started) / args.replays * 1e6
                effective = (
                    1
                    if splits is None
                    else max(1, min(splits, 64, grid.x * grid.y // rows, SPARSE_INDEX_CAPACITY // 32))
                )
                rec = {
                    "rows": rows,
                    "splits": split,
                    "effective_splits": effective,
                    "keys": n,
                    "us_per_call": round(us, 1),
                    "max_abs_err": float(err.max()),
                    "mean_abs_err": float(err.mean()),
                }
                results.append(rec)
                print(json.dumps(rec), flush=True)
            ttnn.release_trace(device, tid)
            ttnn.deallocate(out)
        ttnn.deallocate(query)
        ttnn.deallocate(indices)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "grid": [grid.x, grid.y], "results": results}, f, indent=1)
    ttnn.close_device(device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
