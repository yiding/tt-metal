# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N47 probe check: gdp_step with the q / k prologue once per dv pair (NC95_GDP_QKW) and / or top-face input reads
(NC95_GDP_F10) vs the default step on the same random inputs (P padding rows NaN in every arm). Chained calls (state
carried); B = 1 and N13 lanes; verify calls with snapshots / history, the second one with the N29 commit fold or not.

Expected: "xfer", "f10" and "xfer+f10" bitwise the default on out, S, window, snapshots and history (logical rows);
"none" runs to completion with finite outputs and differs (the timing ceiling, deliberately wrong).

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n47_qk_check.py \
        --rows 1 3 --lanes 1 2
"""

import argparse
import json
import os
import subprocess
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R

ARMS = {"off": {}, "xfer": {"NC95_GDP_QKW": "xfer"}, "f10": {"NC95_GDP_F10": "1"},
        "xfer+f10": {"NC95_GDP_QKW": "xfer", "NC95_GDP_F10": "1"}, "none": {"NC95_GDP_QKW": "none"},
        "none+f10": {"NC95_GDP_QKW": "none", "NC95_GDP_F10": "1"}}
EXPECT_EQUAL = {"ref", "xfer", "f10", "xfer+f10"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3])
    ap.add_argument("--lanes", type=int, nargs="*", default=[1, 2])
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--fold", type=int, nargs="*", default=[0, 1])
    ap.add_argument("--arms", nargs="*", default=["xfer", "f10", "xfer+f10", "none"])
    ap.add_argument("--seed", type=int, default=47)
    ap.add_argument("--ref-rev", help="also run arm 'ref': this revision's reader / compute / writer (expected bitwise "
                    "the default: the switches off change nothing)")
    ap.add_argument("--out")
    a = ap.parse_args()

    mesh = R.open_mesh(1)  # before gdp_step's import (contracts read the TP size)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import gdp_step

    assert gdp_step.DVS == 2, "the probe needs the dv split"
    kernels = {"READER": gdp_step.READER, "COMPUTE": gdp_step.COMPUTE, "WRITER": gdp_step.WRITER}
    ref_paths = {}
    if a.ref_rev:
        for k, path in kernels.items():
            src = subprocess.run(["jj", "file", "show", "-r", a.ref_rev, path], check=True, capture_output=True,
                                 text=True).stdout
            ref_paths[k] = path.replace(".cpp", "_n47_ref.cpp")
            with open(ref_paths[k], "w") as f:
                f.write(src)
        a.arms = ["ref"] + a.arms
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
    res = {"heads": H, "arms": a.arms, "cases": []}
    t0 = time.time()

    def abuf_of(acc, rows):
        v = torch.full((1, 1, 1, 32), rows - 1, dtype=torch.int32)
        for l, x in enumerate(acc):
            v[0, 0, 0, l] = x
        return ttnn.from_torch(v, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def set_env(arm):
        for k in ("NC95_GDP_QKW", "NC95_GDP_F10"):
            os.environ.pop(k, None)
        os.environ.update(ARMS.get(arm, {}))
        for k, path in kernels.items():
            setattr(gdp_step, k, ref_paths[k] if arm == "ref" else path)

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
                    for arm in ["off"] + a.arms:
                        set_env(arm)
                        Ss = [dev(s, ttnn.float32) for s in S0]
                        Ws = [dev(w, ttnn.bfloat16) for w in W0]
                        snaps = [dev(torch.zeros(rows, H, dk, dv), ttnn.float32) for _ in range(B)] if verify else None
                        hists = [dev(torch.zeros(1, 1, rows + 3, C), ttnn.bfloat16) for _ in range(B)] if verify else None
                        lane = (lambda x: x) if B > 1 else (lambda x: x[0] if x is not None else None)
                        seq = []
                        for k, (P, db) in enumerate(ins):
                            fd = (abuf_of(acc, rows), list(range(B))) if (fold and k == 1) else None
                            o = gdp_step.run(dev(P, ttnn.bfloat16, float("nan")), dev(db, ttnn.bfloat16), lane(Ws), taps,
                                             gc_d, onw_d, lane(Ss), heads=H, rows=rows, snap=lane(snaps),
                                             hist=lane(hists), fold=fd)
                            step = {"out": host(o), "S": [host(s) for s in Ss], "win": [host(w) for w in Ws]}
                            if verify:
                                step["snap"] = [host(s) for s in snaps]
                                step["hist"] = [host(h) for h in hists]
                            seq.append(step)
                        outs[arm] = seq
                    ref = outs["off"]
                    for arm in a.arms:
                        case = {"arm": arm, "lanes": B, "rows": rows, "fold": fold, "bitwise": True, "diff": [],
                                "finite": all(bool(torch.isfinite(t).all()) for st in outs[arm] for v in st.values()
                                              for t in (v if isinstance(v, list) else [v]))}
                        for k, (x, y) in enumerate(zip(ref, outs[arm])):
                            for name in x:
                                xs, ys = (x[name], y[name]) if isinstance(x[name], list) else ([x[name]], [y[name]])
                                for li, (u, v) in enumerate(zip(xs, ys)):
                                    if not torch.equal(u.view(torch.int32), v.view(torch.int32)):
                                        case["bitwise"] = False
                                        case["diff"].append({"step": k, "name": name, "lane": li,
                                                             "max_abs": float((u - v).abs().nan_to_num(1e30).max())})
                        case["ok"] = case["finite"] and (case["bitwise"] if arm in EXPECT_EQUAL else True)
                        if arm not in EXPECT_EQUAL:
                            case["diff"] = case["diff"][:3]
                        print("CASE", json.dumps(case), flush=True)
                        res["cases"].append(case)
    finally:
        set_env("off")
        R.close_mesh(mesh)
        for path in ref_paths.values():
            os.remove(path)
    res["all_ok"] = bool(res["cases"]) and all(c["ok"] for c in res["cases"])
    res["wall_s"] = time.time() - t0
    print(json.dumps({"all_ok": res["all_ok"], "cases": len(res["cases"]), "wall_s": round(res["wall_s"], 1)}),
          flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
