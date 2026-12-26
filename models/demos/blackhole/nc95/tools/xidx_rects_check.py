# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""NC95_XIDX_RECTS of experts_idx.run (the semaphores' cores as rectangles) against the form without it, TP2 (x2
simulator or cards), in the served form (rows_out, gather) and the two others: the programs are the same in every field
but the semaphores' ranges, whose cores are the same; ttnn sees two programs, not one from its cache; the outputs are
the same bits.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so python .../xidx_rects_check.py --rows 1 3 12 --out rects.json
"""

import argparse
import json
import sys

import torch

from models.demos.blackhole.nc95.tt import runtime as R

FORMS = {"tiles": {}, "rows": dict(rows_out=True), "gather": dict(rows_out=True, gather=True)}


def cores(ranges):
    return sorted((x, y) for x0, y0, x1, y1 in ranges for x in range(x0, x1 + 1) for y in range(y0, y1 + 1))


def differences(off, on):
    """fields of two fp.describe results that differ; ranges of the semaphores off / on, and whether their cores agree"""
    bad = [n for n, a, b in zip(("kernels", "cbs"), off, on) if a != b]
    s0, s1 = off[2], on[2]
    if len(off) != len(on) or list(off[3:]) != list(on[3:]):
        bad.append("rest")
    if len(s0) != len(s1) or any((a[0], cores(a[1]), *a[2:]) != (b[0], cores(b[1]), *b[2:]) for a, b in zip(s0, s1)):
        bad.append("semaphores")
    return bad, [len(a[1]) for a in s0], [len(b[1]) for b in s1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3, 12])
    ap.add_argument("--experts", type=int, default=16)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import experts_idx, line_gather, resid
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    DR, L, H, E, k = ttnn.DRAM_MEMORY_CONFIG, 768, 4096, a.experts, a.k
    g = torch.Generator().manual_seed(1)
    shard = ttnn.ShardTensorToMesh(mesh, dim=0)
    up = lambda x, dt, lay=ttnn.TILE_LAYOUT: ttnn.from_torch(x, dtype=dt, layout=lay, device=mesh, mesh_mapper=shard, memory_config=DR)  # noqa: E731
    res, seen, real, was = {"args": vars(a), "runs": []}, [], fp.run_program, experts_idx.RECTS

    def spy(io, d):
        ps = [p for _, p in d] if isinstance(d, ttnn.MeshProgramDescriptor) else [d]
        seen.append([fp.describe(p) for p in ps])
        return real(io, d)

    try:
        line_gather.prepare(mesh)
        resid.noc_coords(mesh)  # its probe program runs once per mesh
        w1 = up(torch.randn(2, E, L, H, generator=g) * 0.05, ttnn.bfloat4_b)
        w2 = up(torch.randn(2, E, H, L, generator=g) * 0.02, ttnn.bfloat4_b)
        fp.run_program = spy
        for T in a.rows:
            S = k * T
            lat = up(torch.randn(2, 1, T, L, generator=g), ttnn.bfloat16)
            ids_h, ws_h = torch.randint(0, E, (2, 1, 1, S), generator=g), torch.rand(2, 1, S, 1, generator=g) + 0.05
            off = torch.rand(2, 1, 1, S, generator=g) < 0.4  # experts of the other card
            ids_h[off], ws_h[off.view(2, 1, S, 1)] = 0, 0
            ids, ws = up(ids_h.to(torch.int32), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT), up(ws_h, ttnn.float32)
            for form, kw in FORMS.items():
                got, progs, new = [], [], []
                for rects in (0, 1):
                    experts_idx.RECTS, before = rects, mesh.num_program_cache_entries()
                    seen.clear()
                    keep = [experts_idx.run(lat, ids, ws, w1, w2, k, 16.0, **kw)]
                    assert len(seen) == 1, len(seen)
                    progs.append(seen[0])
                    new.append(mesh.num_program_cache_entries() - before)
                    got.append([ttnn.to_torch(d) for d in ttnn.get_device_tensors(keep[0])])
                    if rects == 0:
                        first = keep  # keeps its address, so the output of the second one lies elsewhere
                    else:
                        ttnn.deallocate(keep[0])
                        ttnn.deallocate(first[0])
                # the outputs' addresses differ on purpose; a third run at the first one's address gives the descriptor to compare
                experts_idx.RECTS = 1
                seen.clear()
                ttnn.deallocate(experts_idx.run(lat, ids, ws, w1, w2, k, 16.0, **kw))
                diffs = [differences(x, y) for x, y in zip(progs[0], seen[0])]
                rec = {"T": T, "form": form, "differ": [d[0] for d in diffs], "ranges_off": diffs[0][1], "ranges_on": diffs[0][2], "new_programs": new,
                       "same_bits": all(torch.equal(x, y) for x, y in zip(*got)), "nonzero": all(bool(x.any()) for x in got[0])}
                rec["ok"] = not any(rec["differ"]) and rec["same_bits"] and rec["nonzero"] and new == [1, 1] and max(rec["ranges_on"]) <= 3 and min(rec["ranges_off"][:2]) == 96
                res["runs"].append(rec)
                print(json.dumps(rec), flush=True)
            for t in (lat, ids, ws):
                ttnn.deallocate(t)
    finally:
        fp.run_program, experts_idx.RECTS = real, was
        R.close_mesh(mesh)
    res["ok"] = len(res["runs"]) == len(a.rows) * len(FORMS) and all(r["ok"] for r in res["runs"])
    print("ALL OK" if res["ok"] else "MISMATCH", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
