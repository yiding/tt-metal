# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N44 check: gdp_step with the live-rows prologue (gates / l2 norms over the valid rows, own beta tiles only) vs the
reference compute kernel of another revision (default q38fn/nc95-int's, written next to compute.cpp for the run) on
the same random inputs. Chained calls (state carried); B = 1 rows 1..8 and N13 lanes; verify calls with snapshots /
history, then a second verify with the N29 commit fold (accepted row per lane) or without; dv split as gdp_step.DVS.
The candidate arm runs poisoned: db padding rows NaN (pad_value) and the gate tiles no core reads NaN-filled
(NC95_GDP_POISON_GALL=1); out, S, window, snapshots and history must be bitwise the reference's.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n44_prologue_check.py \
        --rows 1 3 --lanes 1 2
"""

import argparse
import json
import os
import subprocess
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 2, 3, 4, 6])
    ap.add_argument("--lanes", type=int, nargs="*", default=[1, 2])
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--fold", type=int, nargs="*", default=[0, 1], help="second verify with the commit fold (1) or not")
    ap.add_argument("--ref-rev", default="q38fn/nc95-int")
    ap.add_argument("--no-poison", action="store_true")
    ap.add_argument("--seed", type=int, default=44)
    ap.add_argument("--out")
    a = ap.parse_args()

    mesh = R.open_mesh(1)  # before gdp_step's import (contracts read the TP size)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import gdp_step

    ref_path = os.path.join(gdp_step.KDIR, "compute_n44_ref.cpp")
    src = subprocess.run(["jj", "file", "show", "-r", a.ref_rev, os.path.join(gdp_step.KDIR, "compute.cpp")],
                         check=True, capture_output=True, text=True).stdout
    with open(ref_path, "w") as f:
        f.write(src)
    new_path = gdp_step.COMPUTE

    H, dk, dv, nh = a.heads, 128, 64, 3
    C = H * (dk + nh * dk + nh * dv)
    g = torch.Generator().manual_seed(a.seed)
    rnd = lambda *s, scale=1.0: torch.randn(*s, generator=g) * scale  # noqa: E731

    def dev(x, dtype, pad=None):
        return ttnn.from_torch(x.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG, pad_value=pad)

    host = lambda t: ttnn.to_torch(t).float()  # noqa: E731
    taps = [dev(rnd(1, 1, 1, C, scale=0.4), ttnn.bfloat16) for _ in range(4)]
    gc = torch.zeros(1, 1, 32, 64)
    gc[0, 0, :, :H] = rnd(H, scale=0.5).bfloat16().float()
    gc[0, 0, :, 32: 32 + H] = -torch.exp(rnd(H, scale=0.5))
    gc_d = dev(gc, ttnn.float32)
    onw_d = dev((1 + rnd(1, 1, 1, H * dv, scale=0.1)).bfloat16().float(), ttnn.float32)
    res = {"heads": H, "dvs": gdp_step.DVS, "ref_rev": a.ref_rev, "poison": not a.no_poison, "cases": []}
    t0 = time.time()

    def abuf_of(acc, rows):
        v = torch.full((1, 1, 1, 32), rows - 1, dtype=torch.int32)
        for l, x in enumerate(acc):
            v[0, 0, 0, l] = x
        return ttnn.from_torch(v, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    try:
        for B in a.lanes:
            for rows in a.rows:
                if B > 1 and B * rows > 16:
                    continue
                verify = rows > 1
                for fold in (a.fold if verify else [0]):
                    S0 = [rnd(1, H, dk, dv, scale=0.05) for _ in range(B)]
                    W0 = [rnd(1, 1, 3, C).bfloat16() for _ in range(B)]
                    ins = []
                    for _ in range(2):
                        P = rnd(1, 1, B * rows, C + H * dv).bfloat16()
                        db = torch.zeros(1, 1, B * rows, 64)
                        db[..., : H + nh * H] = rnd(B * rows, H + nh * H)
                        ins.append((P, db.bfloat16()))
                    acc = [(rows - 2 - l) % rows for l in range(B)]
                    outs = {}
                    for arm in ("ref", "new"):
                        poison = arm == "new" and not a.no_poison
                        gdp_step.COMPUTE = ref_path if arm == "ref" else new_path
                        if poison:
                            os.environ["NC95_GDP_POISON_GALL"] = "1"
                        else:
                            os.environ.pop("NC95_GDP_POISON_GALL", None)
                        Ss = [dev(s, ttnn.float32) for s in S0]
                        Ws = [dev(w, ttnn.bfloat16) for w in W0]
                        snaps = [dev(torch.zeros(rows, H, dk, dv), ttnn.float32) for _ in range(B)] if verify else None
                        hists = [dev(torch.zeros(1, 1, rows + 3, C), ttnn.bfloat16) for _ in range(B)] if verify else None
                        lane = (lambda x: x) if B > 1 else (lambda x: x[0] if x is not None else None)
                        seq = []
                        for k, (P, db) in enumerate(ins):
                            fd = (abuf_of(acc, rows), list(range(B))) if (fold and k == 1) else None
                            o = gdp_step.run(dev(P, ttnn.bfloat16), dev(db, ttnn.bfloat16, float("nan") if poison else None),
                                             lane(Ws), taps, gc_d, onw_d, lane(Ss), heads=H, rows=rows,
                                             snap=lane(snaps), hist=lane(hists), fold=fd)
                            step = {"out": host(o), "S": [host(s) for s in Ss], "win": [host(w) for w in Ws]}
                            if verify:
                                step["snap"] = [host(s) for s in snaps]
                                step["hist"] = [host(h) for h in hists]
                            seq.append(step)
                        outs[arm] = seq
                    case = {"lanes": B, "rows": rows, "fold": fold, "acc": acc if fold else None, "bitwise": True,
                            "diff": [], "out_absmax": float(outs["ref"][-1]["out"].abs().max()),
                            "S_change": float((outs["ref"][-1]["S"][0] - S0[0]).abs().max()),
                            "nan_in_ref": any(bool(torch.isnan(t).any()) for st in outs["ref"] for v in st.values()
                                              for t in (v if isinstance(v, list) else [v]))}
                    for k, (x, y) in enumerate(zip(outs["ref"], outs["new"])):
                        for name in x:
                            xs, ys = (x[name], y[name]) if isinstance(x[name], list) else ([x[name]], [y[name]])
                            for li, (u, v) in enumerate(zip(xs, ys)):
                                if not torch.equal(u.view(torch.int32), v.view(torch.int32)):
                                    case["bitwise"] = False
                                    case["diff"].append({"step": k, "name": name, "lane": li,
                                                         "max_abs": float((u - v).abs().nan_to_num(1e30).max())})
                    print("CASE", json.dumps(case), flush=True)
                    res["cases"].append(case)
    finally:
        gdp_step.COMPUTE = new_path
        os.environ.pop("NC95_GDP_POISON_GALL", None)
        R.close_mesh(mesh)
        os.remove(ref_path)
    res["all_bitwise"] = bool(res["cases"]) and all(c["bitwise"] for c in res["cases"])
    res["wall_s"] = time.time() - t0
    print(json.dumps({"all_bitwise": res["all_bitwise"], "cases": len(res["cases"]), "wall_s": round(res["wall_s"], 1)}),
          flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
