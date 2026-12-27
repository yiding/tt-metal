# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""moe_grouped.routed() as a whole: the steps of --steps in Rust, the others in C++, against all in C++, on the simulator or cards.

--cases are tokens that count : rows of the form, one after the other, so that kept programs get other sizes. With --tp 2 each card
has its own experts, as in the model. The weights are random, in the order of the banks as served. Every number of the result has to
have the same bits, rows that don't count are 0, and each case runs twice. --poison: before each program of the Rust arms all free L1 is filled,
with NaN, 0 or ones in turn. --trace: then the Rust calls of all cases go into one trace, which is replayed twice with other inputs.
--columns: the product on fewer cores than there are, so that each has several jobs.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_RUST_TOOLCHAIN=DIR PYTHONPATH=$PWD:DIR/python \\
        python models/demos/blackhole/nc95/tools/moe_grouped_rust_routed.py --cases 40:64 96:96 --experts 16 --out x.json
"""

import argparse
import contextlib
import json
import os
import sys

import numpy as np
import torch

from models.demos.blackhole.nc95.tools.moe_grouped_rust_check import FILLS, ROUTES, routes
from models.demos.blackhole.nc95.tt import runtime as R


def differences(x, y, real):
    """x, y: [cards, rows, 768], C++ and Rust: what is wrong"""
    bits = lambda v: v.contiguous().view(torch.int32)  # noqa: E731
    bad = {"other bits": int((bits(x) != bits(y)).sum()), "not finite": int((~torch.isfinite(y)).sum()), "rows that don't count": int((bits(y[:, real:]) != 0).sum())}
    if not x[:, :real].any():
        bad["all 0"] = 1  # would show nothing
    return {k: v for k, v in bad.items() if v}


@contextlib.contextmanager
def poisoned(mesh, on):
    """All free L1 filled before each program that is launched"""
    from models.demos.blackhole.nc95.tt import fused as F
    from models.demos.blackhole.nc95.tt.fused import l1_fill

    run, busy = F.run, []

    def launch(io, d):
        if not busy:  # the filling is a program too
            busy.append(1)
            l1_fill.fill(mesh, 1 << 20, pattern=FILLS[poisoned.count % len(FILLS)])
            busy.clear()
            poisoned.count += 1
        return run(io, d)

    F.run = launch if on else run
    try:
        yield
    finally:
        F.run = run


poisoned.count = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="*", default=["40:64", "96:96"])
    ap.add_argument("--experts", type=int, default=256, help="of each card")
    ap.add_argument("--routes", default="mixed", choices=ROUTES)
    ap.add_argument("--steps", default="1", help="NC95_MOE_GROUPED_RUST of the Rust arm")
    ap.add_argument("--tp", type=int, default=1, choices=[1, 2])
    ap.add_argument("--columns", type=int, help="cores of the product (default: all)")
    ap.add_argument("--poison", action="store_true")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import experts_idx as XI, moe_grouped as MG, xlayout as XL

    mesh, res = R.open_mesh(a.tp, trace_region_size=32 << 20) if a.trace else R.open_mesh(a.tp), {"args": vars(a), "runs": [], "ok": False}
    try:
        E, g, rng = a.experts, torch.Generator().manual_seed(a.seed), np.random.default_rng(a.seed)
        same, own = ttnn.ReplicateTensorToMesh(mesh), ttnn.ShardTensorToMesh(mesh, dim=0)
        dev = lambda x, dt, lay=ttnn.TILE_LAYOUT, to=same, host=False: ttnn.from_torch(x.contiguous(), dtype=dt, layout=lay, mesh_mapper=to, **({} if host else {"device": mesh}))  # noqa: E731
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

        def inputs(T, host=False):
            ids = torch.from_numpy(routes(a.routes, T, experts[0], rng)).int()
            return (dev((torch.randn(1, 1, T, MG.LATENT, generator=g) * 2.0).bfloat16(), ttnn.bfloat16, host=host), dev(ids.view(1, 1, T, -1), ttnn.uint32, host=host),
                    dev(torch.rand(a.tp, 1, T, E, generator=g) * 0.5 + 0.05, ttnn.float32, to=own, host=host))

        def call(ins, n, switch):
            os.environ[MG.rust.SWITCH] = switch
            return MG.routed(*ins, owner, *w, clamp=16.0, columns=a.columns, real=n)

        read = lambda o, T: torch.stack([ttnn.to_torch(x).view(T, -1) for x in ttnn.get_device_tensors(o)])  # noqa: E731
        cases = [tuple(int(x) for x in case.split(":")) for case in a.cases]
        for n, T in cases:
            ins, out = inputs(T), {}
            for arm, switch in (("cpp", "0"), ("rust", a.steps), ("again", a.steps)):
                with poisoned(mesh, a.poison and arm != "cpp"):
                    o = call(ins, n, switch)
                out[arm] = read(o, T)
                ttnn.deallocate(o)
            for x in ins:
                ttnn.deallocate(x)
            r = {"tokens": n, "rows": T, "numbers": out["cpp"].numel(), "bad": {arm: x for arm in ("rust", "again") if (x := differences(out["cpp"], out[arm], n))}}
            res["runs"].append(r)
            print("RUN", json.dumps(r), flush=True)
        res["filled"] = poisoned.count
        if a.trace:
            entries, ins = mesh.num_program_cache_entries(), [inputs(T) for _, T in cases]
            tid = ttnn.begin_trace_capture(mesh, cq_id=0)
            outs = [call(x, n, a.steps) for x, (n, _) in zip(ins, cases)]
            ttnn.end_trace_capture(mesh, tid, cq_id=0)
            for turn in range(2):
                for x, (_, T) in zip(ins, cases):
                    for y, new in zip(x, inputs(T, host=True)):
                        ttnn.copy_host_to_device_tensor(new, y)
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                got = [read(o, T) for o, (_, T) in zip(outs, cases)]  # before C++ takes free memory
                for x, y, (n, T) in zip(ins, got, cases):
                    o = call(x, n, "0")
                    want = read(o, T)
                    ttnn.deallocate(o)
                    r = {"replay": turn, "tokens": n, "rows": T, "numbers": want.numel(), "bad": differences(want, y, n)}
                    res["runs"].append(r)
                    print("RUN", json.dumps(r), flush=True)
            ttnn.release_trace(mesh, tid)
            res["new programs"] = mesh.num_program_cache_entries() - entries
            os.environ[MG.rust.SWITCH] = a.steps
        res["ran"], res["plans"] = MG.rust.RAN, MG.rust.STATS
        steps = MG.rust.wanted()
        res["ok"] = bool(res["runs"] and steps) and not res.get("new programs") and bool(res["filled"]) == a.poison and not any(r["bad"] for r in res["runs"]) and all(MG.rust.RAN[s]["rust"] >= 2 * len(a.cases) and not MG.rust.RAN[s]["cpp_because"] for s in steps)
    finally:
        R.close_mesh(mesh)
        json.dump(res, open(a.out, "w"), indent=1)
    print("OK" if res["ok"] else "FAIL", sum(r["numbers"] for r in res["runs"]), "numbers", res.get("ran"), res.get("plans"), "filled", res.get("filled"), flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
