# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""XI1 step 4a check: experts_idx with the A cores' new column order (sweep=1) against today's order (sweep=0), bitwise,
per call (--knob lat_early: the latent reads behind the route reads against after the grouping), on crafted routing
with an exact number of expert groups, groups 0 = no slot on the card (one device; simulator or card).

Cases: rows 3 / 6 / 9 / 12 x groups (1 .. min(58, slots)) x two routing shapes:
  all    every slot valid (the resident layers' shape: every routed on-card expert is read)
  miss   about a third of the slots weight 0 (off card or a cache miss: the cached layers' shape), the groups counted
         over the valid slots only
Rows-out (the model's form) and the tile form. Random bfp4 experts in the banked layout (E experts; ids < E).

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_DISABLE_SFPLOADMACRO=1 \\
        python models/demos/blackhole/nc95/tools/xi1_sweep_check.py --experts 64 --out check.json

Across builds: --save outs.pt on the old build, then --ref outs.pt on the new one (same seed and
case list): every output, both orders, must equal the old build's bitwise.
"""

from __future__ import annotations

import argparse
import json
import random
import time

import torch

K, L, H = 10, 768, 4096


def case_ids(rows: int, groups: int, shape: str, E: int, rng: random.Random):
    """ids [S], ws [S] with exactly `groups` distinct experts among the valid slots"""
    S = rows * K
    if groups == 0:  # no slot on this card: every weight 0 (the reader's nu = 0 path)
        return torch.tensor([rng.randrange(E) for _ in range(S)], dtype=torch.int32), torch.zeros(S)
    experts = rng.sample(range(E), groups)
    valid = list(range(S))
    if shape == "miss":
        rng.shuffle(valid)
        valid = sorted(valid[: max(groups, (2 * S) // 3)])
    ids = [rng.randrange(E) for _ in range(S)]
    ws = [0.0] * S
    order = list(valid)
    rng.shuffle(order)
    for j, s in enumerate(order):  # every group gets at least one slot
        ids[s] = experts[j % groups]
        ws[s] = rng.uniform(0.01, 0.3)
    return torch.tensor(ids, dtype=torch.int32), torch.tensor(ws, dtype=torch.float32)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts", type=int, default=64)
    ap.add_argument("--rows", type=int, nargs="*", default=[3, 6, 9, 12])
    ap.add_argument("--groups", type=int, nargs="*", default=[1, 2, 9, 18, 27, 34, 46, 58])
    ap.add_argument("--shapes", nargs="*", default=["all", "miss"])
    ap.add_argument("--forms", nargs="*", default=["rows", "tile"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--knob", choices=["sweep", "lat_early"], default="sweep",
                    help="the A/B arms: sweep 0 / 1 (column order) or lat_early 0 / 1 (latent reads behind the route "
                         "reads), the other at its default; arm 1 must equal arm 0 bitwise")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save", help="torch file: every case's outputs (both orders), for a later --ref run")
    ap.add_argument("--ref", help="torch file from --save on another build: each output must equal it bitwise")
    a = ap.parse_args(argv)
    ref = torch.load(a.ref) if a.ref else None
    arms = [{a.knob: 0}, {a.knob: 1}]
    saved = {}

    from models.demos.blackhole.nc95.tt import runtime as R

    mesh = R.open_mesh(1, trace_region_size=0)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import experts_idx
    from models.demos.blackhole.nc95.tt.fused import xlayout as XL

    rng = random.Random(a.seed)
    g = torch.Generator().manual_seed(a.seed)
    kw = dict(layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    res = {"args": vars(a), "load_start": open("/proc/loadavg").read().split()[:3], "cases": []}
    t0 = time.time()
    try:
        w1 = ttnn.rand([1, a.experts, L, H], device=mesh, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT,
                       memory_config=ttnn.DRAM_MEMORY_CONFIG, low=-0.08, high=0.08, seed=a.seed + 1)
        w2 = ttnn.rand([1, a.experts, H, L], device=mesh, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT,
                       memory_config=ttnn.DRAM_MEMORY_CONFIG, low=-0.03, high=0.03, seed=a.seed + 2)
        w1b, w2b = XL.Banked(*XL.relayout(w1, 1, 1, 0)), XL.Banked(*XL.relayout(w2, 1, experts_idx.Q, 0))
        ttnn.deallocate(w1)
        ttnn.deallocate(w2)
        print(f"weights {time.time() - t0:.0f} s", flush=True)
        for rows in a.rows:
            for shape in a.shapes:
                for groups in a.groups:
                    if groups > min(a.experts, rows * K if shape == "all" else max(1, (2 * rows * K) // 3)):
                        continue
                    ids, ws = case_ids(rows, groups, shape, a.experts, rng)
                    lat = ttnn.from_torch(torch.randn(1, 1, rows, L, generator=g), dtype=ttnn.bfloat16, **kw)
                    it = ttnn.from_torch(ids.view(1, 1, 1, -1), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                         device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    wt = ttnn.from_torch(ws.view(1, 1, -1, 1), dtype=ttnn.float32, **kw)
                    nu = len(set(ids[ws != 0].tolist()))
                    for form in a.forms:
                        outs = []
                        for arm in arms:
                            o = experts_idx.run(lat, it, wt, w1b, w2b, K, 16.0, rows_out=form == "rows", **arm)
                            outs.append(ttnn.to_torch(o))
                            ttnn.deallocate(o)
                        same = all(torch.equal(outs[0].view(torch.int32), x.view(torch.int32)) for x in outs[1:])
                        finite = bool(torch.isfinite(outs[0]).all())
                        key = f"{rows}/{shape}/{groups}/{form}"
                        saved[key] = [o.clone() for o in outs]
                        case = {"rows": rows, "shape": shape, "groups": nu, "form": form, "bitwise": same,
                                "finite": finite}
                        if ref is not None:  # the other build's outputs, per order
                            r = ref.get(key)
                            case["ref"] = r is not None and len(r) == len(outs) and all(
                                torch.equal(o.view(torch.int32), x.view(torch.int32)) for o, x in zip(outs, r))
                        res["cases"].append(case)
                        print(f"rows {rows} {shape} groups {nu} {form}: {'bitwise' if same else 'DIFF'}"
                              + ("" if ref is None else (" ref bitwise" if case["ref"] else " REF DIFF"))
                              + f"{'' if finite else ' (non-finite)'}  {time.time() - t0:.0f} s", flush=True)
                    for t in (lat, it, wt):
                        ttnn.deallocate(t)
    finally:
        R.close_mesh(mesh)
    if a.save:
        torch.save(saved, a.save)
    res["ok"] = bool(res["cases"]) and all(c["bitwise"] and c["finite"] and c.get("ref", True) for c in res["cases"])
    res["n"] = len(res["cases"])
    res["load_end"] = open("/proc/loadavg").read().split()[:3]
    res["wall_s"] = round(time.time() - t0, 1)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"{res['n']} cases, ok {res['ok']}")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
