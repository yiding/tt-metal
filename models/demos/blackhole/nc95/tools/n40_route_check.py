# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N40 op check (one device; sim or card): moe_route's multi-core form (run_mc on C cores) against the single-core
form (run_single, N18 split scan), bitwise: ids, slot weights ws, and the dense weights w (dense=True); with
dense=False ids and ws again.

Key patterns per row count:
  random   randn logits, randn * 0.1 bias
  tied     all keys equal (zero logits, zero bias): the k winners are ids 0..k-1, the mask keeps all 512
  quant    logits on a 1/4 grid (many exact ties inside the top-k and at the k-th key, across cores), bias on 1/8
  near     keys 1 fp32 ulp apart around the k-th key, spread over the cores (bias 0)
  bound    the k-th key tied across two cores' lists (ids 30 and 500 tie with the 10th), rest well below

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_DISABLE_SFPLOADMACRO=1 \\
        python models/demos/blackhole/nc95/tools/n40_route_check.py --rows 1 3 --out x.json
"""

import argparse
import json
import sys
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R

PATTERNS = ("random", "tied", "quant", "near", "bound")


def logits_for(pattern, T, EA, k, g):
    """(logits [T, EA], bias [EA]) of a key pattern."""
    if pattern == "random":
        return torch.randn(T, EA, generator=g), torch.randn(EA, generator=g) * 0.1
    if pattern == "tied":
        return torch.zeros(T, EA), torch.zeros(EA)
    if pattern == "quant":
        return (torch.randn(T, EA, generator=g) * 2).round() / 4, (torch.randn(EA, generator=g) * 2).round() / 8
    if pattern == "near":
        lg = torch.randn(T, EA, generator=g) - 4.0
        for t in range(T):
            ids = torch.randperm(EA, generator=g)[: 3 * k]
            base = torch.tensor(1.5 + 0.1 * t, dtype=torch.float32)
            steps = torch.randint(-3, 4, (3 * k,), generator=g)
            vals = base.view(1).expand(3 * k).clone()
            for i, s in enumerate(steps.tolist()):
                v = vals[i]
                for _ in range(abs(s)):
                    v = torch.nextafter(v, torch.tensor(float("inf") if s > 0 else float("-inf")))
                vals[i] = v
            lg[t, ids] = vals
        return lg, torch.zeros(EA)
    if pattern == "bound":
        lg = torch.randn(T, EA, generator=g) - 6.0
        for t in range(T):
            top = torch.randperm(EA, generator=g)[: k - 1]
            lg[t, top] = 3.0 + torch.rand(k - 1, generator=g)
            lg[t, [30 + t, 500 - t, 255, 256]] = 2.0  # the 10th key, tied 4 ways across cores 0 / 15 / 7 / 8
            lg[t, top] = torch.maximum(lg[t, top], torch.tensor(2.5))
        return lg, torch.zeros(EA)
    raise ValueError(pattern)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3])
    ap.add_argument("--patterns", nargs="*", default=list(PATTERNS))
    ap.add_argument("--cores", type=int, nargs="*", default=[16, 8])
    ap.add_argument("--cards", nargs="*", default=["0:256", "256:256"], help="offset:E_local (TP2 cards; 0:512 = TP1)")
    ap.add_argument("--no-dense", action="store_true", help="skip the dense=False rerun")
    ap.add_argument("--seed", type=int, default=40)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import moe_route as MR

    g = torch.Generator().manual_seed(a.seed)
    k, EA = 10, 512
    res = {"args": vars(a), "runs": []}
    ok = True

    def dev(x):
        return ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def outs(t3):
        w, ids, ws = t3
        return (None if w is None else ttnn.to_torch(w).float(), ttnn.to_torch(ids).to(torch.int64).flatten(),
                ttnn.to_torch(ws).float().flatten())

    def same(x, y):
        return x.dtype == y.dtype and x.shape == y.shape and bool(torch.equal(x.view(torch.int32) if x.is_floating_point() else x,
                                                                               y.view(torch.int32) if y.is_floating_point() else y))

    try:
        for card in a.cards:
            off_v, E = (int(x) for x in card.split(":"))
            t_off = torch.zeros(1, 1, 1, 8, dtype=torch.int32)
            t_off[0, 0, 0, 0] = off_v
            off = ttnn.from_torch(t_off, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                  memory_config=ttnn.DRAM_MEMORY_CONFIG)
            for T in a.rows:
                for pat in a.patterns:
                    lg, b = logits_for(pat, T, EA, k, g)
                    lgd, bias = dev(lg.reshape(1, 1, T, EA)), MR.replicate_rows(b, mesh)
                    t0 = time.time()
                    ref = outs(MR.run_single(lgd, bias, off, k=k, e_local=E, scale=2.5))
                    r = {"off": off_v, "E": E, "rows": T, "pattern": pat}
                    for C in a.cores:
                        new = outs(MR.run_mc(lgd, bias, off, k=k, e_local=E, scale=2.5, dense=True, C=C))
                        eqs = [same(x, y) for x, y in zip(ref, new)]
                        r[f"c{C}"] = eqs
                        ok &= all(eqs)
                        if not a.no_dense:
                            nd = outs(MR.run_mc(lgd, bias, off, k=k, e_local=E, scale=2.5, dense=False, C=C))
                            eqd = [nd[0] is None, same(ref[1], nd[1]), same(ref[2], nd[2])]
                            r[f"c{C}_nodense"] = eqd
                            ok &= all(eqd)
                        if not all(eqs):
                            bad = (ref[1] != new[1]).nonzero().flatten()[:8].tolist()
                            r[f"c{C}_ids_diff"] = {"at": bad, "ref": ref[1][bad].tolist(), "new": new[1][bad].tolist()}
                    r["s"] = round(time.time() - t0, 1)
                    # host reference of the selected global ids (key desc, id asc): the single form's own check
                    keys = torch.sigmoid(lg) + b
                    order = sorted(range(EA), key=lambda i: (-float(keys[0, i]), i))[:k]
                    r["host_ids_row0"] = order
                    exp = [i - off_v if off_v <= i < off_v + E else 0 for i in order]
                    r["host_match_row0"] = exp == ref[1][:k].tolist()  # informative (host sigmoid bits may differ)
                    r["dense_nonzero_row0"] = int((ref[0][0, 0, 0] != 0).sum())
                    print(json.dumps(r), flush=True)
                    res["runs"].append(r)
                    ttnn.deallocate(lgd)
    finally:
        R.close_mesh(mesh)
    res["ok"] = ok
    print("ALL OK" if ok else "MISMATCH", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
