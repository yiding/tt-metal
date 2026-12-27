# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""head_unshard in Rust (tt/fused/head_unshard/kernels/unshard.rs) against the C++ kernel, one device, simulator or card.

Made up shards of any bits, NaN too, in the layout of the head's matmul (47 cores of 22 tiles, the last one 12), without the matmul. All numbers of
the logits are compared, also the rows that nobody writes, which have other bits before, and which have to keep them.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/unshard_rust_check.py --out x.json

With TT_METAL_RUST_FLAGS=--wrong all tiles go to the page after theirs: then this has to fail.
"""

import argparse
import json
import os
import time

import numpy as np

FORMS = [(1024, 22, 4), (1024, 22, 1), (64, 7, 3), (32, 32, 2)]  # tiles of a chunk, tiles of a shard, chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 2, 3, 4, 6, 9, 12, 16, 17, 32])
    ap.add_argument("--forms", type=int, nargs="*", default=list(range(len(FORMS))))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    import ttnn

    from models.demos.blackhole.nc95.tt import runtime as R
    from models.demos.blackhole.nc95.tt.fused import head_unshard, sampler_rust

    mesh = R.open_mesh(1)
    res, t0 = {"args": vars(a), "ok": False, "results": []}, time.time()
    g = np.random.default_rng(a.seed)
    whole = lambda x: torch.from_numpy(x.view(np.float32).copy())  # noqa: E731
    try:
        for tiles, per, chunks in (FORMS[i] for i in a.forms):
            n = -(-tiles // per)
            grid = ttnn.num_cores_to_corerangeset(n, mesh.compute_with_storage_grid_size(), row_wise=True)
            sharded = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(grid, [32, per * 32], ttnn.ShardOrientation.ROW_MAJOR))
            for rows in a.rows:
                same = {}
                order = [int(i) for i in g.permutation(chunks)]  # the chunks' places in the logits
                made = [g.integers(0, 1 << 32, (1, 1, 32, tiles * 32), np.uint32) for _ in range(chunks)]
                before = g.integers(0, 1 << 32, (1, 1, 32, chunks * tiles * 32), np.uint32)
                shape = lambda c: (ttnn.Shape([1, 1, rows, c]), ttnn.Shape([1, 1, 32, c]))  # noqa: E731
                ys = [ttnn.reshape(ttnn.from_torch(whole(x), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=sharded), *shape(tiles * 32)) for x in made]
                want = before.copy()
                for i, x in zip(order, made):
                    want[:, :, :rows, i * tiles * 32 : (i + 1) * tiles * 32] = x[:, :, :rows]
                for who, switch in (("cpp", "0"), ("rust", "unshard")):
                    os.environ[sampler_rust.SWITCH] = switch
                    lg = ttnn.reshape(ttnn.from_torch(whole(before), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG), *shape(chunks * tiles * 32))
                    head_unshard.run(ys, [i * tiles for i in order], lg)
                    full = ttnn.Shape([1, 1, 32, chunks * tiles * 32])
                    got = ttnn.to_torch(ttnn.reshape(lg, full, full)).contiguous().numpy().view(np.uint32)
                    same[who] = bool(np.array_equal(got, want))
                    ttnn.deallocate(lg)
                for y in ys:
                    ttnn.deallocate(y)
                res["results"].append({"form": [tiles, per, chunks], "rows": rows, **same})
                print("CASE", res["results"][-1], f"{time.time() - t0:.0f}s", flush=True)
        ran, n = sampler_rust.RAN["unshard"], len(res["results"])
        res["ok"] = n > 0 and all(r["cpp"] and r["rust"] for r in res["results"]) and (ran["rust"], ran["cpp"]) == (n, n)
    finally:
        R.close_mesh(mesh)
        res["ran"] = sampler_rust.RAN
        json.dump(res, open(a.out, "w"), indent=1)
    print("RESULT", "OK" if res["ok"] else "FAIL", len(res["results"]), "cases", flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
