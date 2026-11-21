# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""M4 W2: can indexer_score_dsa stop at the written blocks? (one 1x1 mesh, no model)

The decode step's call (TP2 shapes: 2 local index heads, D 128, the 32-row query tile with row 0 the query, the cache
``[1,1,blocks+32,128]`` with ``chunk_start_idx = blocks``) against:

* ``kv_len=n`` (the existing host scalar; the work split stays compiled for the full cache, kv_len only clips);
* a cache of ``n + 32`` rows holding the same first ``n`` rows (``chunk_start_idx = n``): the program a split over the
  written blocks would run;
* ``kv_len_tensor`` (M4 W5, F'): the full cache and ``chunk_start_idx = blocks`` with the length ``n`` as a device
  scalar, the band split taken at run time (``--no-kv-tensor`` skips it on a build without the argument).

Checks row 0's first ``n`` scores bitwise against the full call and times each as a captured trace.
"""

from __future__ import annotations

import argparse
import json
import time

import torch


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks", type=int, default=65536)
    parser.add_argument("--n", type=int, nargs="*", default=[512, 2048, 8192, 32768])
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--replays", type=int, default=200)
    parser.add_argument("--no-kv-tensor", action="store_true")
    parser.add_argument("--out")
    args = parser.parse_args()

    import ttnn

    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=8 << 20)
    tile, dram = ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG
    g = torch.Generator().manual_seed(0)
    B, H, D = args.blocks, args.heads, 128
    cache_host = (torch.randn(1, 1, B + 32, D, generator=g)).to(torch.bfloat16)
    cache_host[:, :, B:] = 0
    q_host = torch.zeros(1, H, 32, D, dtype=torch.bfloat16)
    q_host[:, :, 0] = torch.randn(1, H, D, generator=g).to(torch.bfloat16)

    def up(t):
        return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=tile, device=mesh, memory_config=dram)

    q = up(q_host)
    gate = up(torch.full((1, 1, 32, H), D**-0.5, dtype=torch.bfloat16))
    config = ttnn.init_device_compute_kernel_config(
        mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=False,
        packer_l1_acc=False,
    )

    def score(cache, chunk_start, kv_len=None, kv_len_tensor=None):
        extra = {} if kv_len_tensor is None else {"kv_len_tensor": kv_len_tensor}
        return ttnn.experimental.indexer_score_dsa(
            q, cache, gate, chunk_start_idx=chunk_start, compute_kernel_config=config, kv_len=kv_len,
            seq_shard_axes=[0], **extra,
        )

    def scalar(value):
        return ttnn.from_torch(
            torch.tensor([value], dtype=torch.int64).to(torch.uint32), dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=dram,
        )

    def row0(t, n):
        return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0))[0, 0, 0, :n]

    def timed(fn):
        out = fn()
        ttnn.deallocate(out)
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        out = fn()
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        started = time.perf_counter()
        for _ in range(args.replays):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        us = (time.perf_counter() - started) / args.replays * 1e6
        ttnn.release_trace(mesh, tid)
        return round(us, 1)

    full_cache = up(cache_host)
    full = score(full_cache, B)
    reference = row0(full, B)
    results = {"full_us": timed(lambda: score(full_cache, B))}
    print(json.dumps(results), flush=True)
    for n in args.n:
        entry = {"n": n}
        try:
            clip = score(full_cache, n - 32, kv_len=n)
            # row 0 sees t <= n - 32 here (the op requires chunk_start < kv_len): compare those columns
            entry["kv_len_bitwise"] = bool(torch.equal(row0(clip, n - 31), reference[: n - 31]))
            ttnn.deallocate(clip)
            entry["kv_len_us"] = timed(lambda: score(full_cache, n - 32, kv_len=n))
        except Exception as error:  # noqa: BLE001
            entry["kv_len_error"] = str(error).splitlines()[0][:300]
        if not args.no_kv_tensor:
            length = scalar(n)
            bounded = score(full_cache, B, kv_len_tensor=length)
            entry["kv_tensor_bitwise"] = bool(torch.equal(row0(bounded, n), reference[:n]))
            ttnn.deallocate(bounded)
            entry["kv_tensor_us"] = timed(lambda: score(full_cache, B, kv_len_tensor=length))
            ttnn.deallocate(length)
        small_host = torch.zeros(1, 1, n + 32, D, dtype=torch.bfloat16)
        small_host[:, :, :n] = cache_host[:, :, :n]
        small_cache = up(small_host)
        small = score(small_cache, n)
        entry["small_cache_bitwise"] = bool(torch.equal(row0(small, n), reference[:n]))
        ttnn.deallocate(small)
        entry["small_cache_us"] = timed(lambda: score(small_cache, n))
        ttnn.deallocate(small_cache)
        print(json.dumps(entry), flush=True)
        results[str(n)] = entry
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "results": results}, f, indent=1)
    ttnn.close_mesh_device(mesh)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
