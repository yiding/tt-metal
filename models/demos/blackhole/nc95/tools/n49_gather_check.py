# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N49 (B1) op check, TP2 (x2 simulator or cards): ar_rows.unshard(y, T, gather=True) (the all-gather riding in the
unshard program, tt/fused/line_gather) against ar_rows.unshard(y, T) + all_gather(dim 0), and both against the input in the order of ar_rows.pages, bitwise, for
each (N, T). A core has to have a multiple of 6 tiles: 3072 numbers on --shard-cores 8 or 16, 768 on 4. Each form runs --calls times back to back (a pool of --inputs distinct inputs per shape, cycled; the outputs kept) before any
readback, so a data semaphore raised ahead of its DRAM writes, or a count left from an earlier call, shows up as a
stale or mixed slot. --skew spins one chip (alternating) before each fused call. --interleave alternates the widths call by call (two programs taking the same transport cores
and semaphores in turn).

    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so python .../n49_gather_check.py --rows 1 3 --widths 3072
"""

import argparse
import json
import sys

import torch

from models.demos.blackhole.nc95.tools.ar_pages import to_pages
from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3, 6])
    ap.add_argument("--widths", type=int, nargs="*", default=[3072])
    ap.add_argument("--shard-cores", type=int, default=8)
    ap.add_argument("--calls", type=int, default=4)
    ap.add_argument("--interleave", action="store_true")
    ap.add_argument("--skew", type=int, default=0, help="spin cycles on one chip before each call (alternating chips)")
    ap.add_argument("--inputs", type=int, default=4, help="distinct L1 inputs per (N, T), cycled over the calls")
    ap.add_argument("--seed", type=int, default=49)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import ar_rows, line_gather

    cc = R.collectives()
    DR = ttnn.DRAM_MEMORY_CONFIG
    g = torch.Generator().manual_seed(a.seed)
    res = {"args": vars(a), "runs": []}
    ok = True

    def shard_cfg(N):
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(min(a.shard_cores, 8) - 1, max(a.shard_cores // 8, 1) - 1))])
        spec = ttnn.ShardSpec(cores, [32, N // a.shard_cores], ttnn.ShardOrientation.ROW_MAJOR)
        return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, spec)

    def make(N, T):
        host = torch.randn(2, 1, 32, N, generator=g) * torch.exp(torch.randn(2, 1, 32, N, generator=g))
        # a quarter are any bits: NaN, infinity, denormal numbers
        bits = torch.randint(-(1 << 31), 1 << 31, host.shape, generator=g, dtype=torch.int64).to(torch.int32)
        host = torch.where(torch.rand(host.shape, generator=g) < 0.25, bits, host.view(torch.int32)).view(torch.float32)
        y = ttnn.from_torch(host, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0), memory_config=shard_cfg(N))
        return y, host[:, :, :T]

    def l1():
        return int(ttnn.get_memory_view(mesh, ttnn.BufferType.L1).total_bytes_allocated_per_bank)

    def got(t):
        return [ttnn.to_torch(d).contiguous().view(torch.int32) for d in ttnn.get_device_tensors(t)]

    try:
        line_gather.prepare(mesh)
        for T in a.rows:
            cases = [(N, T) for N in a.widths]
            seq = [cases[i % len(cases)] for i in range(a.calls * len(cases))] if a.interleave else \
                [c for c in cases for _ in range(a.calls)]
            # a pool of --inputs distinct L1 inputs per (N, T), cycled (consecutive calls of a shape differ); the
            # outputs (DRAM) are all kept until the readback
            pool = {c: [make(*c) for _ in range(a.inputs)] for c in cases}
            ins = [pool[c][j // len(cases) % a.inputs] if a.interleave else pool[c][j % a.inputs]
                   for j, c in enumerate(seq)]
            ref, new, lv = [], [], []
            base = l1()
            for j, (y, _) in enumerate(ins):  # back to back, no readback in between
                r = ar_rows.unshard(y, T)
                ref.append(cc.all_gather(r, dim=0, memory_config=DR))
                ttnn.deallocate(r)
                if a.skew:  # one chip late (the chips alternate), as the expert imbalance makes it
                    line_gather.spin(mesh, j % 2, a.skew, y)
                before = l1()
                new.append(ar_rows.unshard(y, T, gather=True))
                lv.append(l1() - before)  # the fused call keeps nothing in L1 (staging freed, outputs in DRAM)
            l1_ok = all(v == 0 for v in lv)
            res.setdefault("l1", []).append({"T": T, "base": base, "growth": sorted(set(lv)), "end": l1(), "ok": l1_ok})
            print("T", T, "L1 per bank", base, "growth per fused call", sorted(set(lv)), "ok" if l1_ok else "GROWS",
                  flush=True)
            ok &= l1_ok
            for (N, _), (y, want), rt, nt in zip(seq, ins, ref, new):
                gr, gn = got(rt), got(nt)
                r = {"N": N, "T": T,
                     "ref_ok": all(torch.equal(x, to_pages(want).contiguous().view(torch.int32)) for x in gr),
                     "new_eq_ref": all(torch.equal(x, y_) for x, y_ in zip(gn, gr)),
                     "shape": list(tuple(nt.shape))}
                ok &= r["new_eq_ref"] and r["ref_ok"]
                res["runs"].append(r)
            print({k: [x[k] for x in res["runs"] if x["T"] == T] for k in ("N", "new_eq_ref", "ref_ok")}, flush=True)
            for ys in pool.values():
                for y, _ in ys:
                    ttnn.deallocate(y)
            for t in ref + new:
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
