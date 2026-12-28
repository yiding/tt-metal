# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""moe_grouped.routed() as a whole: the experts' part of a prompt's rows, on the simulator or cards.

--cases are tokens that count : rows of the form, one after the other, so that kept programs get other sizes. With --tp 2 each card
has its own experts, as in the model. The weights are random, in the order of the banks as served. Each case runs twice, and each time

  bits       every number has the bits that were written down (tools/recorded.py)
  error      no number is further from the float64 result than LIMIT times the largest one (nearly all of it comes from the rounding to
             bfloat16 between the two products, which float64 repeats, but not always to the same side)
  the rest   rows that don't count are 0, and all is finite

--poison: before each program all free L1 is filled, with NaN, 0 or ones in turn. --trace: then the calls of all cases go into one trace,
which is replayed twice with other inputs and has to give the bits of the same calls without a trace.
--columns: the product on fewer cores than there are, so that each has several jobs. The bits are the same.
--half: each card has its half of the hidden columns of all 512 experts. Each card's rows are judged as above. With --tp 2 the cards' sum is also
compared with float64, beside that of the form with whole experts, 256 on each card, with the same weights and inputs (`sum`).
--expect-diff: with TT_METAL_RUST_FLAGS=--wrong each case has to be noticed.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_RUST_TOOLCHAIN=DIR PYTHONPATH=$PWD:DIR/python \\
        python models/demos/blackhole/nc95/tools/moe_grouped_rust_routed.py --cases 40:64 96:96 --experts 32 --out x.json
"""

import argparse
import contextlib
import json
import sys
import zlib

import numpy as np
import torch

from models.demos.blackhole.nc95.tools import recorded
from models.demos.blackhole.nc95.tools.moe_grouped_rust_check import FILLS, ROUTES, routes
from models.demos.blackhole.nc95.tt import runtime as R

LIMIT = 3e-3  # measured: up to 1.7e-3 of the largest number (N7, 64 to 2048 tokens), the composed operations have the same
FEW = 8  # experts with weights of their own; the others repeat them


def reference(lat, ids, weight, experts, w1, w2):
    """[rows, 768] in float64. lat: [rows, 768], ids: [rows, 10], weight: [rows, experts of the card], experts: which they are, w1, w2: of FEW experts"""
    lat, out = lat.float(), torch.zeros(len(lat), w2.shape[-1], dtype=torch.float64)
    for i in range(FEW):
        # The device's sum in fp32, then bfloat16; relu(16 tanh(h / 16))^2 to bfloat16
        h = (lat.double() @ w1[i].double()).float().bfloat16().double()
        h = (torch.relu(16.0 * torch.tanh(h / 16.0)) ** 2).float().bfloat16().double()
        mine = torch.zeros(len(lat), dtype=torch.float64)
        for e in range(i, len(experts), FEW):
            mine += torch.where((ids == int(experts[e])).any(1), weight[:, e].double(), 0.0)
        out += mine[:, None] * (h @ w2[i].double())
    return out


def differences(got, want, real):
    """got, want: [cards, rows, 768], the result and float64's: what is wrong"""
    bad = {"not finite": int((~torch.isfinite(got)).sum()), "rows that don't count": int((got[:, real:].contiguous().view(torch.int32) != 0).sum())}
    most = float(want[:, :real].abs().max())
    if (error := float((got[:, :real].double() - want[:, :real]).abs().max())) > LIMIT * most or error != error:
        bad["error"] = round(error / most, 6) if most else error
    if not most:
        bad["all 0"] = 1  # would show nothing
    return {k: v for k, v in bad.items() if v}


def error_of_sum(got, want, real):
    """of the cards' sum against float64's, in parts of the largest number: the largest error, the mean of each row's largest, rows"""
    x, y = got[:, :real].double().sum(0), want[:, :real].sum(0)
    e = (x - y).abs().amax(-1) / y.abs().max()
    return {"most": float(f"{float(e.max()):.4g}"), "mean of the rows": float(f"{float(e.mean()):.4g}")}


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
    ap.add_argument("--experts", type=int, default=256, help="of each card, a multiple of 32")
    ap.add_argument("--routes", default="mixed", choices=ROUTES)
    ap.add_argument("--tp", type=int, default=1, choices=[1, 2])
    ap.add_argument("--columns", type=int, help="cores of the product (default: all)")
    ap.add_argument("--poison", action="store_true")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--expect-diff", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    recorded.arguments(ap)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.half:
        a.experts, a.unrecorded = 512, True
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import experts_idx as XI, moe_grouped as MG, xlayout as XL

    records = recorded.Records("moe_grouped", a.record, a.unrecorded)
    mesh, res = R.open_mesh(a.tp, trace_region_size=32 << 20) if a.trace else R.open_mesh(a.tp), {"args": vars(a), "runs": [], "ok": False}
    try:
        E, g = a.experts, torch.Generator().manual_seed(a.seed)
        same, own = ttnn.ReplicateTensorToMesh(mesh), ttnn.ShardTensorToMesh(mesh, dim=0)
        dev = lambda x, dt, lay=ttnn.TILE_LAYOUT, to=same, host=False: ttnn.from_torch(x.contiguous(), dtype=dt, layout=lay, mesh_mapper=to, **({} if host else {"device": mesh}))  # noqa: E731
        w, values, whole = [], [], []

        def banked(few, n, q):
            all_ = few if n == FEW else ttnn.concat([few] * (n // FEW), dim=1)
            out = XL.Banked(*XL.relayout(all_, 1, q, 0))
            ttnn.deallocate(all_)
            return out

        for dim, shape, q in ((3, (MG.LATENT, MG.HIDDEN), 1), (2, (MG.HIDDEN, MG.LATENT), XI.Q)):
            x = torch.randn(1, FEW, *shape, generator=g) * 0.05
            few = dev(torch.cat(x.split(MG.HIDDEN // 2, dim)[: a.tp]), ttnn.bfloat4_b, to=own) if a.half else dev(x, ttnn.bfloat4_b)
            values.append([ttnn.to_torch(y).float()[0] for y in ttnn.get_device_tensors(few)])
            w.append(banked(few, E, max(q // 2, 1) if a.half else q))
            if a.half and a.tp == 2:
                whole.append(banked(dev(x, ttnn.bfloat4_b), 256, q))
        values = list(zip(*values))  # w1 and w2 of each card

        def owners(experts):
            owner = torch.zeros(a.tp, 512, dtype=torch.int32)
            for c in range(a.tp):
                owner[c, experts[c]] = 1
            return dev(owner, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, own)

        experts = np.stack([np.arange(512)] * a.tp) if a.half else np.sort(np.random.default_rng(a.seed).permutation(512)[: a.tp * E].reshape(a.tp, E), axis=1)
        owner = owners(experts)
        dealt = owners(np.arange(512).reshape(2, 256)) if whole else None

        def inputs(key, T, host=False):
            """(on the host, the tensors) of this case, whatever ran before"""
            seed = zlib.crc32(f"{a.seed} {key}".encode())
            g, rng = torch.Generator().manual_seed(seed), np.random.default_rng(seed)
            xs = ((torch.randn(1, 1, T, MG.LATENT, generator=g) * 2.0).bfloat16(), torch.from_numpy(routes(a.routes, T, experts[0], rng)).int().view(1, 1, T, -1),
                  torch.rand(1 if a.half else a.tp, 1, T, E, generator=g).expand(a.tp, -1, -1, -1).contiguous() * 0.5 + 0.05)
            return xs, [dev(xs[0], ttnn.bfloat16, host=host), dev(xs[1], ttnn.uint32, host=host), dev(xs[2], ttnn.float32, to=own, host=host)]

        def want(xs):
            lat, ids, weight = xs
            return torch.stack([reference(lat[0, 0], ids[0, 0], weight[c, 0], experts[c], *values[c]) for c in range(a.tp)])

        call = lambda ins, n: MG.routed(*ins, owner, *w, clamp=16.0, columns=a.columns, real=n)  # noqa: E731
        read = lambda o, T: torch.stack([ttnn.to_torch(x).view(T, -1) for x in ttnn.get_device_tensors(o)])  # noqa: E731

        def note(r):
            res["runs"].append(r)
            print("RUN", json.dumps(r), flush=True)

        cases = [tuple(int(x) for x in case.split(":")) for case in a.cases]
        for n, T in cases:
            key = f"{n}:{T}, {E} experts on each of {a.tp}, {a.routes}, seed {a.seed}"
            (xs, ins), bad = inputs(key, T), {}
            ref = want(xs)
            for turn in ("first", "again"):
                with poisoned(mesh, a.poison):
                    o = call(ins, n)
                got = read(o, T)
                ttnn.deallocate(o)
                x = differences(got, ref, n)
                if not records.same(key, [*xs, *values[0]], [got]):
                    x["bits"] = "not the recorded ones"
                if x:
                    bad[turn] = x
            of_sum = {}
            if whole:
                rl = dev(torch.cat(xs[2][:1].split(256, -1)), ttnn.float32, to=own)
                o = MG.routed(*ins[:2], rl, dealt, *whole, clamp=16.0, real=n)
                of_sum = {"sum": {"halves": error_of_sum(got, ref, n), "whole": error_of_sum(read(o, T), ref, n)}}
                for x in (o, rl):
                    ttnn.deallocate(x)
            for x in ins:
                ttnn.deallocate(x)
            note(of_sum | {"tokens": n, "rows": T, "numbers": got.numel(), "error": round(float((got.double() - ref)[:, :n].abs().max() / ref.abs().max()), 6), "bad": bad})
        res["filled"] = poisoned.count
        if a.trace:
            entries, ins = mesh.num_program_cache_entries(), [inputs(f"recording {i}", T)[1] for i, (_, T) in enumerate(cases)]
            tid = ttnn.begin_trace_capture(mesh, cq_id=0)
            outs = [call(x, n) for x, (n, _) in zip(ins, cases)]
            ttnn.end_trace_capture(mesh, tid, cq_id=0)
            for turn in range(2):
                refs = []
                for i, (x, (_, T)) in enumerate(zip(ins, cases)):
                    xs, news = inputs(f"replay {turn} {i}", T, host=True)
                    refs.append(want(xs))
                    for y, new in zip(x, news):
                        ttnn.copy_host_to_device_tensor(new, y)
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                got = [read(o, T) for o, (_, T) in zip(outs, cases)]  # before other calls take free memory
                for x, y, ref, (n, T) in zip(ins, got, refs, cases):
                    o = call(x, n)
                    bad, eager = differences(y, ref, n), read(o, T)
                    ttnn.deallocate(o)
                    if k := int((eager.contiguous().view(torch.int32) != y.contiguous().view(torch.int32)).sum()):
                        bad["other bits than without a trace"] = k
                    note({"replay": turn, "tokens": n, "rows": T, "numbers": y.numel(), "bad": bad})
            ttnn.release_trace(mesh, tid)
            res["new programs"] = mesh.num_program_cache_entries() - entries
        res["plans"] = MG.rust.STATS
        as_expected = [bool(r["bad"]) == a.expect_diff for r in res["runs"]]
        res["ok"] = bool(as_expected) and all(as_expected) and not res.get("new programs") and bool(res["filled"]) == a.poison
        if res["ok"] or not a.record:
            records.close()
    finally:
        R.close_mesh(mesh)
        json.dump(res, open(a.out, "w"), indent=1)
    print("OK" if res["ok"] else "FAIL", sum(r["numbers"] for r in res["runs"]), "numbers", res.get("plans"), "filled", res.get("filled"), flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
