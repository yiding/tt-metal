# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""M4 W2: the decode selection's top-k over a 262k build's block row, against position-bounded and two-stage forms.

One device, no model. Rows shaped like the decode step's masked scores ``[1,1,1,W]`` (W = allocated blocks): the
first ``n`` (complete blocks) are ReLU-like bf16 scores with many exact ties (``--levels`` distinct values, zeros
included), the rest ``INDEXER_MASK_VALUE``. For each ``n`` it compares, slot by slot over the slots the selection row
keeps (the first ``min(n, 512)``), the served call ``topk_large_indices(row, k=512)`` against

* ``bounded``: ``valid_length_tensor`` = max(n, 512) (a device scalar, trace-safe);
* ``bounded_n``: ``valid_length_tensor`` = n;
* ``two_stage``: the row as ``W / S`` rows of ``S``, a top-k per row, a gather of the survivors' values, a top-k of the
  survivors and a gather of their ids (existing ops only);

and times each as a captured trace replayed back to back (device time per call, dispatch included).
"""

from __future__ import annotations

import argparse
import json
import time

import torch

INDEXER_MASK_VALUE = -3.3895313892515355e38
K = 512


def make_row(width: int, n: int, levels: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    row = torch.full((width,), INDEXER_MASK_VALUE, dtype=torch.float32)
    if levels > 0:
        values = torch.randint(0, levels, (n,), generator=g).float() / levels * 4.0
    else:
        values = torch.relu(torch.randn(n, generator=g)) * 3.0
    row[:n] = values
    return row.to(torch.bfloat16).reshape(1, 1, 1, width)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=65536)
    parser.add_argument("--segment", type=int, default=8192)
    parser.add_argument("--n", type=int, nargs="*", default=[256, 511, 512, 513, 1000, 2048, 8192, 30000, 62000, 65536])
    parser.add_argument("--levels", type=int, nargs="*", default=[0, 64, 8])
    parser.add_argument("--replays", type=int, default=200)
    parser.add_argument("--out")
    args = parser.parse_args()

    import ttnn

    device = ttnn.open_device(device_id=0, trace_region_size=8 << 20)
    rm, dram = ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG
    W, S = args.width, args.segment
    R = W // S

    def upload(t, dtype):
        return ttnn.from_torch(t, dtype=dtype, layout=rm, device=device, memory_config=dram)

    offsets = upload((torch.arange(R, dtype=torch.int64) * S).reshape(1, 1, R, 1).expand(1, 1, R, K).contiguous(), ttnn.uint32)
    length = upload(torch.zeros(1, 1, 1, 1, dtype=torch.int64), ttnn.uint32)
    row_dev = upload(torch.zeros(1, 1, 1, W, dtype=torch.bfloat16), ttnn.bfloat16)

    def served(row):
        return ttnn.experimental.topk_large_indices(row, k=K)

    def bounded(row):
        return ttnn.experimental.topk_large_indices(row, k=K, valid_length_tensor=length)

    def two_stage(row):
        seg = ttnn.reshape(row, (1, 1, R, S))
        ids1 = ttnn.experimental.topk_large_indices(seg, k=K)
        vals1 = ttnn.gather(seg, 3, ids1, memory_config=dram)
        glob1 = ttnn.add(ids1, offsets, memory_config=dram)
        ttnn.deallocate(ids1)
        flat_vals = ttnn.reshape(vals1, (1, 1, 1, R * K))
        p = ttnn.experimental.topk_large_indices(flat_vals, k=K)
        ttnn.deallocate(vals1)
        flat_ids = ttnn.reshape(glob1, (1, 1, 1, R * K))
        out = ttnn.gather(flat_ids, 3, p, memory_config=dram)
        ttnn.deallocate(glob1)
        ttnn.deallocate(p)
        return out

    forms = {"served": served, "bounded": bounded, "bounded_n": bounded, "two_stage": two_stage}
    results = []
    traces = {}
    for levels in args.levels:
        for n in args.n:
            if n > W:
                continue
            row = make_row(W, n, levels, seed=n * 131 + levels)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(row, dtype=ttnn.bfloat16, layout=rm), row_dev)
            outputs = {}
            for name, fn in forms.items():
                bound = max(n, K) if name == "bounded" else n
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(torch.tensor([[[[bound]]]], dtype=torch.int64), dtype=ttnn.uint32, layout=rm), length
                )
                out = fn(row_dev)
                outputs[name] = ttnn.to_torch(out).reshape(-1).to(torch.int64) & 0xFFFFFFFF
                ttnn.deallocate(out)
            keep = min(n, K)
            ref = outputs["served"][:keep]
            ref_set = set(ref.tolist())
            entry = {"levels": levels, "n": n, "keep": keep}
            # the reference itself: the valid blocks form its prefix and are in it once each
            entry["served_prefix_valid"] = bool((ref < n).all())
            for name in ("bounded", "bounded_n", "two_stage"):
                got = outputs[name][:keep]
                entry[f"{name}_same_order"] = bool(torch.equal(got, ref))
                entry[f"{name}_same_set"] = set(got.tolist()) == ref_set
                entry[f"{name}_first_diff"] = (
                    None if torch.equal(got, ref) else int((got != ref).nonzero()[0].item())
                )
            results.append(entry)
            print(json.dumps(entry), flush=True)

    # timing: one trace per form at a few bounds, replayed back to back
    timing = {}
    row = make_row(W, W, 64, seed=7)
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(row, dtype=ttnn.bfloat16, layout=rm), row_dev)
    for name, fn in (("served", served), ("bounded", bounded), ("two_stage", two_stage)):
        out = fn(row_dev)  # compile
        ttnn.deallocate(out)
        tid = ttnn.begin_trace_capture(device, cq_id=0)
        out = fn(row_dev)
        ttnn.end_trace_capture(device, tid, cq_id=0)
        for bound in ([1024, 8192, 32768, W] if name == "bounded" else [W]):
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(torch.tensor([[[[bound]]]], dtype=torch.int64), dtype=ttnn.uint32, layout=rm), length
            )
            ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
            started = time.perf_counter()
            for _ in range(args.replays):
                ttnn.execute_trace(device, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(device)
            us = (time.perf_counter() - started) / args.replays * 1e6
            timing[f"{name}@{bound}"] = round(us, 1)
            print(json.dumps({"timing": name, "bound": bound, "us_per_call": round(us, 1)}), flush=True)
        ttnn.release_trace(device, tid)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "results": results, "timing_us": timing}, f, indent=1)
    ttnn.close_device(device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
