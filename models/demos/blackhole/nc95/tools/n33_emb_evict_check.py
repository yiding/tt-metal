# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N33 option 2 check: DevEmbedding release / upload (tp 2). Lookups before an evict, after a restore at the same
place, and after a restore that lands elsewhere (a blocker tensor fills the hole first) must be bitwise equal to the
host table rows; the allocator's free bytes must come back to the start value after the blocker is freed. With
--time (cards) the restore copy is timed (first copy pins the host shards).

    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so TT_METAL_DISABLE_SFPLOADMACRO=1 \\
        python models/demos/blackhole/nc95/tools/n33_emb_evict_check.py --vocab 4096
    cards: --vocab 0 (the model's 262144 x 3072 shape, random values) --time 5
"""

import argparse
import json
import sys
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=4096, help="table rows (0 = 262144)")
    ap.add_argument("--dim", type=int, default=3072)
    ap.add_argument("--time", type=int, default=0, help="timed evict + restore cycles")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    import ttnn

    mesh = R.open_mesh(2)
    from models.demos.blackhole.nc95.tt.fused import allocate
    from models.demos.blackhole.nc95.tt.fused.spec_ctl import DevEmbedding
    from models.demos.blackhole.nc95.tt.ops import Ops

    res = {"args": vars(a), "load_start": load_avg(), "checks": [], "times_ms": []}
    try:
        V = a.vocab or 262144
        g = torch.Generator().manual_seed(33)

        class _M:
            pass

        fm = _M()
        fm.mesh, fm.tp, fm.ops = mesh, 2, Ops(mesh)
        fm.emb = torch.randn(V, a.dim, generator=g).bfloat16()
        rep = ttnn.ReplicateTensorToMesh(mesh)
        de = DevEmbedding(fm)
        ids = torch.cat([torch.tensor([0, 1, V - 1]), torch.randint(0, V, (13,), generator=g)]).to(torch.int32)
        n = len(ids)
        idx = ttnn.from_torch(ids.view(1, 1, 1, n), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                              mesh_mapper=rep)
        x = ttnn.from_torch(torch.zeros(1, 1, n, a.dim), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                            mesh_mapper=rep)
        ref = fm.emb[ids.long()].float()

        def check(name):
            de.lookup(idx, x)
            outs = R.card_tensors(x)
            ok = all(torch.equal(o.reshape(n, a.dim), ref) for o in outs)
            res["checks"].append({"case": name, "ok": ok, "addr": de.w.buffer_address()})
            print(name, "OK" if ok else "MISMATCH", de.w.buffer_address(), flush=True)
            return ok

        ok = check("initial")
        free0 = R.dram_view(mesh)["free_gb"]  # after the lookup programs' binaries (top-down region)
        de.release()
        de.upload()
        moved = de.moved
        ok &= not moved
        ok &= check("restore same place")
        de.release()
        blk = allocate((1, 1, 64, a.dim), ttnn.float32, ttnn.TILE_LAYOUT, mesh)  # takes the hole's start
        de.upload()
        moved = de.moved
        ok &= moved
        print("moved", moved, flush=True)
        ok &= check("restore elsewhere")
        ttnn.deallocate(blk)
        free1 = R.dram_view(mesh)["free_gb"]
        res["free_gb"] = [free0, free1]
        ok &= abs(free1 - free0) < 1e-6
        for _ in range(a.time):
            de.release()
            ttnn.synchronize_device(mesh)
            t = time.perf_counter()
            de.upload()
            ttnn.synchronize_device(mesh)
            res["times_ms"].append(round((time.perf_counter() - t) * 1e3, 2))
        if a.time:
            ok &= check("after timing")
            print("restore ms", res["times_ms"], flush=True)
        res["ok"] = bool(ok)
        print("ALL OK" if ok else "FAIL", "free", free0, free1, flush=True)
    finally:
        res["load_end"] = load_avg()
        if a.out:
            json.dump(res, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
