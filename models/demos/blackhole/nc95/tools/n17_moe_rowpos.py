# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N17 row-position check of the decode MoE layer on the card (real weights, TP2): the same xs / xf rows at rows
0..R-1 of an R-row call ("A") and at rows R..2R-1 of a 2R-row call ("BA", rows 0..R-1 other data), step by step as
MoELayer.__call__'s fused route path runs them (gate logits, moe_route ids / ws, down linear, experts_idx, all_reduce,
resid.norm, up linear, whole layer). Reports, per stage, card and row, whether lane 1's rows equal the A rows bitwise.
Optional NaN L1 fill before every stage (--dirty) and a repeat of A (determinism).

    run_py.sh n17_moe_rowpos --layers 20 36 --rows 3 --out x.json
"""

import argparse
import json

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="*", default=[20])
    ap.add_argument("--rows", type=int, nargs="*", default=[3])
    ap.add_argument("--dirty", action="store_true")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--scale", type=float, default=1.0, help="xs / xf scale (they are norm outputs: ~1)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {"args": vars(a), "load_start": load_avg(), "runs": []}
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt import model as MODEL
    from models.demos.blackhole.nc95.tt.fused import resid

    def dirty():
        if not a.dirty:
            return
        held, r_ = [], 2048
        while r_ >= 32:
            try:
                held.append(ttnn.full([1, 1, r_, 1024], float("nan"), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                      device=mesh, memory_config=ttnn.L1_MEMORY_CONFIG))
            except Exception:
                r_ //= 2
        ttnn.synchronize_device(mesh)
        for t in held:
            ttnn.deallocate(t)

    def cards(t):
        return [ttnn.to_torch(x).float() for x in ttnn.get_device_tensors(t)]

    try:
        m = MODEL.NC95Device(mesh, max_ctx=2048, load_mtp=False)
        ops = m.ops
        g = torch.Generator().manual_seed(a.seed)
        D = 3072

        def dev(x):
            return ttnn.from_torch(x.reshape(1, 1, *x.shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                   mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), memory_config=ttnn.DRAM_MEMORY_CONFIG)

        def stages(moe, xs_h, xf_h):
            st = {}
            xs, xf = dev(xs_h), dev(xf_h)
            dirty()
            xsh = ops.ds_shard(xs, moe.gate, moe.down)
            st["logits"] = cards(ops.linear(xs, moe.gate, dtype=ttnn.float32, ck=ops.ck["hifi4"], xs=xsh))
            moe._xsh = xsh
            dirty()
            routing, ids, w = moe.route_slots(xs)
            moe._xsh = None
            st["routing"] = cards(routing)
            st["ids"] = [ttnn.to_torch(x).to(torch.int64).flatten().float() for x in ttnn.get_device_tensors(ids)]
            st["ws"] = [c.flatten() for c in cards(w)]
            dirty()
            lat = ops.linear(xs, moe.down, xs=xsh)
            if xsh is not None:
                ttnn.deallocate(xsh)
            st["lat"] = cards(lat)
            dirty()
            e = moe.experts_slots(lat, ids, w)
            st["experts"] = cards(e)
            dirty()
            acc = ops.all_reduce(e)
            st["acc"] = cards(acc)
            dirty()
            n = resid.norm(acc, moe.lnorm_rep)
            st["norm"] = cards(n)
            dirty()
            st["layer"] = cards(moe(xs, xf))
            return st

        for bi in a.layers:
            moe = m.layers.get(bi, {}).get("ffn_mod")
            if moe is None or not hasattr(moe, "route_slots"):
                print("layer", bi, "is not MoE", flush=True)
                continue
            for Rr in a.rows:
                xs_a = torch.randn(Rr, D, generator=g) * a.scale
                xf_a = torch.randn(Rr, D, generator=g) * a.scale
                xs_b = torch.randn(Rr, D, generator=g) * a.scale
                xf_b = torch.randn(Rr, D, generator=g) * a.scale
                sa = stages(moe, xs_a, xf_a)
                sb = stages(moe, torch.cat([xs_b, xs_a]), torch.cat([xf_b, xf_a]))
                sr = stages(moe, xs_a, xf_a)
                r = {"layer": bi, "rows": Rr, "stages": {}}
                for k in sa:
                    rowwise = k not in ("ids", "ws")
                    rec = []
                    for c in range(len(sa[k])):
                        x, y, z = sa[k][c], sb[k][c], sr[k][c]
                        if rowwise:
                            yb = y[..., Rr:, :]
                            rows_eq = [bool(torch.equal(x[..., i, :], yb[..., i, :])) for i in range(Rr)]
                            mx = float((x - yb).abs().nan_to_num(1e30).max())
                        else:
                            S = x.numel()
                            rows_eq = [bool(torch.equal(x, y[S:]))]
                            mx = float((x - y[S:]).abs().nan_to_num(1e30).max())
                        rec.append({"rows_eq": rows_eq, "max_abs": mx, "repeat_eq": bool(torch.equal(x, z))})
                    r["stages"][k] = rec
                    print(bi, Rr, k, [(q["rows_eq"], q["repeat_eq"], q["max_abs"]) for q in rec], flush=True)
                out["runs"].append(r)
                json.dump(out, open(a.out, "w"), indent=1)
    finally:
        out["load_end"] = load_avg()
        json.dump(out, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)


if __name__ == "__main__":
    main()
