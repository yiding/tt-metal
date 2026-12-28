# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N49 (B1 stage 2) op check, TP2 (x2 simulator or cards): experts_idx.run(rows_out=True, gather=True) (the MoE latent
all-gather riding in the experts program, tt/fused/line_gather) against experts_idx.run(rows_out=True) +
all_gather(dim 0), bitwise, ALTERNATING with the unshard gather (ar_rows.unshard(gather=True) vs unshard +
all_gather): the two programs take the same transport cores and global semaphores in turn, as in a decode layer.
--calls rounds back to back (a pool of --inputs distinct inputs per form, cycled; every output kept) before any
readback; --skew spins one chip (alternating) before each fused call. L1 per bank is measured around every fused
call (growth must be 0).

    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so python .../n49_xidx_check.py --rows 1 3 --calls 3 --skew 20000
"""

import argparse
import json
import sys

import torch

from models.demos.blackhole.nc95.tools.common import banked_experts
from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3, 6, 8])
    ap.add_argument("--calls", type=int, default=4)
    ap.add_argument("--inputs", type=int, default=2)
    ap.add_argument("--experts", type=int, default=16, help="local experts (E); slots pick from them")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--skew", type=int, default=0, help="spin cycles on one chip before each fused call (alternating)")
    ap.add_argument("--seed", type=int, default=49)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import ar_rows, experts_idx, line_gather

    cc = R.collectives()
    DR = ttnn.DRAM_MEMORY_CONFIG
    g = torch.Generator().manual_seed(a.seed)
    shard = ttnn.ShardTensorToMesh(mesh, dim=0)
    L, H, N, E, k = 768, 4096, 3072, a.experts, a.k
    res = {"args": vars(a), "runs": [], "l1": []}
    ok = True

    def l1():
        return int(ttnn.get_memory_view(mesh, ttnn.BufferType.L1).total_bytes_allocated_per_bank)

    def got(t):
        return [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(t)]

    def ds_cfg():
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))])
        spec = ttnn.ShardSpec(cores, [32, N // 8], ttnn.ShardOrientation.ROW_MAJOR)
        return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, spec)

    try:
        line_gather.prepare(mesh)
        w1 = ttnn.from_torch(torch.randn(2, E, L, H, generator=g) * 0.05, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT,
                             device=mesh, mesh_mapper=shard, memory_config=DR)
        w2 = ttnn.from_torch(torch.randn(2, E, H, L, generator=g) * 0.02, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT,
                             device=mesh, mesh_mapper=shard, memory_config=DR)
        w1, w2 = banked_experts(w1, w2)
        for T in a.rows:
            S = k * T

            def xin():
                lat = ttnn.from_torch(torch.randn(2, 1, T, L, generator=g), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                      device=mesh, mesh_mapper=shard, memory_config=DR)
                ids_h = torch.randint(0, E, (2, 1, 1, S), generator=g)
                ws_h = torch.rand(2, 1, S, 1, generator=g) + 0.05
                off = torch.rand(2, 1, 1, S, generator=g) < 0.4  # slots of experts on the other card
                ids_h[off] = 0
                ws_h[off.view(2, 1, S, 1)] = 0
                ids = ttnn.from_torch(ids_h.to(torch.int32), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                      mesh_mapper=shard, memory_config=DR)
                ws = ttnn.from_torch(ws_h, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=shard,
                                     memory_config=DR)
                return lat, ids, ws

            def yin():
                host = torch.randn(2, 1, 32, N, generator=g) * torch.exp(torch.randn(2, 1, 32, N, generator=g))
                return ttnn.from_torch(host, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=shard,
                                       memory_config=ds_cfg())

            xs = [xin() for _ in range(a.inputs)]
            ys = [yin() for _ in range(a.inputs)]
            pairs = {"xidx": [], "unshard": []}
            grow = []
            j = 0
            for c in range(a.calls):  # alternating: experts gather, unshard gather, ...
                lat, ids, ws = xs[c % a.inputs]
                r = experts_idx.run(lat, ids, ws, w1, w2, k, 16.0, rows_out=True)
                ref = cc.all_gather(r, dim=0, memory_config=DR)
                ttnn.deallocate(r)
                if a.skew:
                    line_gather.spin(mesh, j % 2, a.skew, lat)
                j += 1
                b = l1()
                new = experts_idx.run(lat, ids, ws, w1, w2, k, 16.0, rows_out=True, gather=True)
                grow.append(l1() - b)
                pairs["xidx"].append((ref, new))
                y = ys[c % a.inputs]
                r = ar_rows.unshard(y, T)
                ref = cc.all_gather(r, dim=0, memory_config=DR)
                ttnn.deallocate(r)
                if a.skew:
                    line_gather.spin(mesh, j % 2, a.skew, y)
                j += 1
                b = l1()
                new = ar_rows.unshard(y, T, gather=True)
                grow.append(l1() - b)
                pairs["unshard"].append((ref, new))
            run = {"T": T}
            for form, ps in pairs.items():
                eqs = []
                for ref, new in ps:
                    gr, gn = got(ref), got(new)
                    eqs.append(tuple(new.shape) == tuple(ref.shape) and torch.equal(gr[0], gr[1])
                               and all(torch.equal(x, y) for x, y in zip(gn, gr))
                               and not torch.equal(gr[0][0], gr[0][1]))
                    ttnn.deallocate(ref)
                    ttnn.deallocate(new)
                run[form] = eqs
                ok &= all(eqs)
            run["l1_growth"] = sorted(set(grow))
            ok &= run["l1_growth"] == [0]
            res["runs"].append(run)
            print(run, flush=True)
            for t in [t for x in xs for t in x] + ys:
                ttnn.deallocate(t)
    finally:
        R.close_mesh(mesh)
    res["ok"] = bool(ok)
    print("ALL OK" if ok else "MISMATCH", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
