# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""NC95_XIDX_ORDER and NC95_XIDX_W2_SLOTS of experts_idx against the served form, TP2 (x2 simulator or cards), in the served
form (rows_out, gather) and the two others: the outputs are the same bits, and the program differs only in which core has
which arguments (order: same cores, link cores, buffers and semaphores; slots: buffer 6's size as well).

    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so python .../xidx_order_check.py --rows 1 3 12 --out order.json
"""

import argparse
import json
import sys

import torch

from models.demos.blackhole.nc95.tt import runtime as R

FORMS = {"tiles": {}, "rows": dict(rows_out=True), "gather": dict(rows_out=True, gather=True)}


ARMS = {"served": (0, 6), "order": (1, 6), "slots": (0, 2), "both": (1, 2)}  # ORDER, W2_SLOTS


def cells(ranges):
    return sorted((x, y) for x0, y0, x1, y1 in ranges for x in range(x0, x1 + 1) for y in range(y0, y1 + 1))


def shape(program):
    """(kernels: source, cores, everything else but the arguments; semaphores with their cores) and, apart, the buffers"""
    kernels = [(k[0], k[1], cells(k[2]), *k[3:6], *k[7:]) for k in program[0]]
    return (kernels, [(s[0], cells(s[1]), *s[2:]) for s in program[2]]), program[1]


def moved(program):
    """the first three kernels' arguments, core by core"""
    return [dict(k[6]) for k in program[0][:3]]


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
    res, seen, real, was = {"args": vars(a), "runs": []}, [], fp.run_program, (experts_idx.ORDER, experts_idx.W2_SLOTS)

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
                got, progs = {}, {}
                for arm, (experts_idx.ORDER, experts_idx.W2_SLOTS) in ARMS.items():
                    seen.clear()
                    out = experts_idx.run(lat, ids, ws, w1, w2, k, 16.0, **kw)
                    assert len(seen) == 1, len(seen)
                    progs[arm], got[arm] = seen[0], [ttnn.to_torch(d) for d in ttnn.get_device_tensors(out)]
                    ttnn.deallocate(out)
                rec = {"T": T, "form": form, "nonzero": all(bool(x.any()) for x in got["served"])}
                for arm in ("order", "slots", "both"):
                    a0, a1 = [shape(p) for p in progs["served"]], [shape(p) for p in progs[arm]]
                    cbs = sum(x != y for x, y in zip(a0[0][1], a1[0][1]))
                    changed = sum(x != y for x, y in zip(moved(progs["served"][0])[0].items(), moved(progs[arm][0])[0].items()))
                    rec[arm] = {"same_bits": all(torch.equal(x, y) for x, y in zip(got["served"], got[arm])), "same_shape": all(x[0] == y[0] for x, y in zip(a0, a1)),
                                "buffers_changed": cbs, "cores_with_other_arguments": changed}
                    want = (int(ARMS[arm][1] != 6), 96 - sum(i == w for i, w in enumerate(experts_idx.CORE_ORDER)) if ARMS[arm][0] else 0)
                    rec[arm]["ok"] = rec[arm]["same_bits"] and rec[arm]["same_shape"] and (cbs, changed) == want
                rec["ok"] = rec["nonzero"] and all(rec[arm]["ok"] for arm in ("order", "slots", "both"))
                res["runs"].append(rec)
                print(json.dumps(rec), flush=True)
            for t in (lat, ids, ws):
                ttnn.deallocate(t)
    finally:
        fp.run_program, (experts_idx.ORDER, experts_idx.W2_SLOTS) = real, was
        R.close_mesh(mesh)
    res["ok"] = len(res["runs"]) == len(a.rows) * len(FORMS) and all(r["ok"] for r in res["runs"])
    print("ALL OK" if res["ok"] else "MISMATCH", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
