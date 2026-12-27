# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""moe_grouped.routed() as a whole: the steps of --steps in Rust, the others in C++, against all in C++, on the simulator or cards.

--cases are tokens that count : rows of the form, one after the other, so that kept programs get other sizes. With --tp 2 each card
has its own experts, as in the model. The weights are random, in the order of the banks as served. Every number of the result has to
have the same bits, rows that don't count are 0, and each case runs twice.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_RUST_TOOLCHAIN=DIR PYTHONPATH=$PWD:DIR/python \\
        python models/demos/blackhole/nc95/tools/moe_grouped_rust_routed.py --cases 40:64 96:96 --experts 16 --out x.json
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

from models.demos.blackhole.nc95.tools.moe_grouped_rust_check import ROUTES, routes
from models.demos.blackhole.nc95.tt import runtime as R


def differences(x, y, real):
    """x, y: [cards, rows, 768], C++ and Rust: what is wrong"""
    bits = lambda v: v.contiguous().view(torch.int32)  # noqa: E731
    bad = {"other bits": int((bits(x) != bits(y)).sum()), "not finite": int((~torch.isfinite(y)).sum()), "rows that don't count": int((bits(y[:, real:]) != 0).sum())}
    if not x[:, :real].any():
        bad["all 0"] = 1  # would show nothing
    return {k: v for k, v in bad.items() if v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="*", default=["40:64", "96:96"])
    ap.add_argument("--experts", type=int, default=256, help="of each card")
    ap.add_argument("--routes", default="mixed", choices=ROUTES)
    ap.add_argument("--steps", default="1", help="NC95_MOE_GROUPED_RUST of the Rust arm")
    ap.add_argument("--tp", type=int, default=1, choices=[1, 2])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import experts_idx as XI, moe_grouped as MG, xlayout as XL

    mesh, res = R.open_mesh(a.tp), {"args": vars(a), "runs": [], "ok": False}
    try:
        E, g, rng = a.experts, torch.Generator().manual_seed(a.seed), np.random.default_rng(a.seed)
        same, own = ttnn.ReplicateTensorToMesh(mesh), ttnn.ShardTensorToMesh(mesh, dim=0)
        dev = lambda x, dt, lay=ttnn.TILE_LAYOUT, to=same: ttnn.from_torch(x.contiguous(), dtype=dt, layout=lay, device=mesh, mesh_mapper=to)  # noqa: E731
        w = []
        for shape, q in (((MG.LATENT, MG.HIDDEN), 1), ((MG.HIDDEN, MG.LATENT), XI.Q)):
            few = dev(torch.randn(1, 8, *shape, generator=g) * 0.05, ttnn.bfloat4_b)
            all_ = few if E == 8 else ttnn.concat([few] * (E // 8), dim=1)
            w.append(XL.Banked(*XL.relayout(all_, 1, q, 0)))
            ttnn.deallocate(all_)
        experts = np.sort(rng.permutation(512)[: a.tp * E].reshape(a.tp, E), axis=1)
        owner = torch.zeros(a.tp, 512, dtype=torch.int32)
        for c in range(a.tp):
            owner[c, experts[c]] = 1
        owner = dev(owner, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, own)
        for case in a.cases:
            n, T = (int(x) for x in case.split(":"))
            ids = torch.from_numpy(routes(a.routes, T, experts[0], rng)).int()
            ins = (dev((torch.randn(1, 1, T, MG.LATENT, generator=g) * 2.0).bfloat16(), ttnn.bfloat16), dev(ids.view(1, 1, T, -1), ttnn.uint16),
                   dev(torch.rand(a.tp, 1, T, E, generator=g) * 0.5 + 0.05, ttnn.float32, to=own))
            out = {}
            for arm, switch in (("cpp", "0"), ("rust", a.steps), ("again", a.steps)):
                os.environ[MG.rust.SWITCH] = switch
                o = MG.routed(*ins, owner, *w, clamp=16.0, real=n)
                out[arm] = torch.stack([ttnn.to_torch(x).view(T, -1) for x in ttnn.get_device_tensors(o)])
                ttnn.deallocate(o)
            for x in ins:
                ttnn.deallocate(x)
            r = {"tokens": n, "rows": T, "numbers": out["cpp"].numel(), "bad": {arm: x for arm in ("rust", "again") if (x := differences(out["cpp"], out[arm], n))}}
            res["runs"].append(r)
            print("RUN", json.dumps(r), flush=True)
        res["ran"], res["plans"] = MG.rust.RAN, MG.rust.STATS
        steps = MG.rust.wanted()
        res["ok"] = bool(res["runs"] and steps) and not any(r["bad"] for r in res["runs"]) and all(MG.rust.RAN[s]["rust"] >= 2 * len(a.cases) and not MG.rust.RAN[s]["cpp_because"] for s in steps)
    finally:
        R.close_mesh(mesh)
        json.dump(res, open(a.out, "w"), indent=1)
    print("OK" if res["ok"] else "FAIL", sum(r["numbers"] for r in res["runs"]), "numbers", res.get("ran"), res.get("plans"), flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
