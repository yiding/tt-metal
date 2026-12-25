# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N27: L1_SMALL use of the TP all-reduce over distinct row counts. ttnn.all_gather allocates two global semaphores
(L1_SMALL, every worker core) per program-cache entry, i.e. per distinct input shape, and keeps them as long as the
entry lives; prefill tails of every length therefore grow L1_SMALL until it is full (N23 leak.log). Runs Ops.all_reduce
(parts and summed) on [1, 1, T, N] for the given row counts and reports the L1_SMALL bytes allocated per bank after
each, the number of distinct gather shapes, and (with --check) the result against the host sum, bitwise.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so TT_METAL_DISABLE_SFPLOADMACRO=1 \\
        python models/demos/blackhole/nc95/tools/n27_ccl_leak.py --rows 17-80 --width 64
"""

import argparse
import json
import sys
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def parse_rows(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="17-80")
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt.ops import Ops

    ops = Ops(mesh)

    def l1s():
        v = ttnn.get_memory_view(mesh, ttnn.BufferType.L1_SMALL)
        return int(v.total_bytes_allocated_per_bank)

    from models.demos.blackhole.nc95.tt import ops as O

    res = {"rows": [], "l1_small_per_bank": [], "bad": 0, "bucketing": O.CCL_ROW_BUCKETS, "pad_bad": 0}
    g = torch.Generator().manual_seed(0)
    base = l1s()
    t0 = time.time()
    try:
        for T in parse_rows(a.rows):
            parts = [torch.randn(1, 1, T, a.width, generator=g) for _ in range(2)]
            x = ttnn.from_torch(torch.cat(parts, dim=-1), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=3), memory_config=ttnn.DRAM_MEMORY_CONFIG)
            # per card a different [1, 1, T, width] partial: card c holds parts[c]
            y = ops.all_reduce(x)
            gp = ops.all_reduce(x, parts=True)
            if a.check:
                ref = parts[0] + parts[1]
                got = [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(y)]
                gg = [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(gp)]
                ok = all(tuple(t.shape) == (1, 1, T, a.width) and torch.equal(t, ref) for t in got)
                ok &= all(tuple(t.shape) == (2, 1, T, a.width) and torch.equal(t, torch.cat(parts, 0)) for t in gg)
                res["bad"] += not ok
                if not ok:
                    print("MISMATCH at T", T, flush=True)
            if a.check and O.ccl_rows(T) != T:
                # pad rows must be zeros even when x's tile padding holds garbage: x = a [.., ceil32(T), w] random
                # tensor viewed as T logical rows
                Tc = (T + 31) // 32 * 32
                full = torch.randn(1, 1, Tc, a.width, generator=g)
                xf = ttnn.from_torch(full, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                                     memory_config=ttnn.DRAM_MEMORY_CONFIG)
                xv = ttnn.reshape(xf, [1, 1, T, a.width], [1, 1, Tc, a.width])
                xp = O.pad_rows(xv, O.ccl_rows(T))
                hp = ttnn.to_torch(ttnn.get_device_tensors(xp)[0]).float()
                okp = tuple(hp.shape)[-2] == O.ccl_rows(T) and torch.equal(hp[..., :T, :], full[..., :T, :]) and \
                    not hp[..., T:, :].any()
                res["pad_bad"] += not okp
                if not okp:
                    print("PAD NOT ZERO at T", T, flush=True)
            ttnn.deallocate(y)
            ttnn.deallocate(gp)
            ttnn.deallocate(x)
            res["rows"].append(T)
            res["l1_small_per_bank"].append(l1s() - base)
            print("T", T, "L1_SMALL +B/bank", res["l1_small_per_bank"][-1], flush=True)
    finally:
        res["wall_s"] = time.time() - t0
        print(json.dumps({k: v for k, v in res.items() if k not in ("rows", "l1_small_per_bank")}), flush=True)
        if a.out:
            json.dump(res, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)
    return 0 if not (res["bad"] or res["pad_bad"]) else 1


if __name__ == "__main__":
    sys.exit(main())
