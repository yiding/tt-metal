# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The residual program with a GDP mixer's first two linears in it (tt/fused/linears/joined.py), on one card or the simulator, against the two programs that it stands for: resid.run, then linears.run.

    python models/demos/blackhole/nc95/tools/rs_run.py models/demos/blackhole/nc95/tools/joined_rust_check.py --out x.json [--forms ..] [--rows 3 12] [--time]

The forms are the residuals that come before a GDP mixer in a step. Each case: the bits of all outputs, and exact zeros in their unused rows, for new inputs, again, with NaN, inf and 3e38 in the unused rows of the residual's inputs, in free L1, in the
page of the sums and in the place of x, and from a trace, also after NaN in x's place. Other weights have to give other bits.
--expect-diff: with TT_METAL_RUST_FLAGS=--wrong the linears don't wait for x, which has to be noticed in every case.
--time: us per pair, `row`: of a trace of 50 pairs, `first`: of a trace of one, with the host's part; the median of 15 and 45 replays, two ("0") and joined ("1") in the order 0110."""

import argparse
import json
import os
import statistics
import sys
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R

FORMS = {"two reads": dict(y=2, m=True, z=True, r=2, shard=2), "one read": dict(y=2, m=True, z=True, r=1, shard=1), "after gdp": dict(y=2, m=True, r=1, shard=1), "two reads after gdp": dict(y=2, m=True, r=2, shard=2),
         "first block": dict(r=1, shard=1), "first block, two reads": dict(r=2, shard=2)}
BUFFERS_FROM = 184 << 10  # above the address where tt-metal puts the first buffer of a program
WEIGHTS = ((9216, "bfloat8_b", "bf8"), (64, "bfloat16", "bf16"))


def bits(x):
    return x.contiguous().view({4: torch.int32, 2: torch.int16}[x.element_size()])


class Pairs:
    """The linears and their weights"""

    def __init__(self, ttnn, mesh):
        from models.demos.blackhole.nc95.tools import norm_rust_check as C
        from models.demos.blackhole.nc95.tt import dsmm
        from models.demos.blackhole.nc95.tt.fused import linears

        self.ttnn, self.mesh, self.linears, self.C = ttnn, mesh, linears, C
        self.bench = C.Bench(mesh, 1, 1)
        self.plans = [dsmm.PLANS[3072, n, d] for n, _, d in WEIGHTS]
        self.weights, self.others = [[self.weight(p, getattr(ttnn, d), seed + i) for i, (p, (_, d, _)) in enumerate(zip(self.plans, WEIGHTS))] for seed in (11, 13)]

    def weight(self, plan, dtype, seed):
        t = self.ttnn
        d = t.from_torch(torch.randn(1, 1, plan.k, plan.n, generator=torch.Generator().manual_seed(seed)) * 0.05, dtype=dtype, layout=t.TILE_LAYOUT, device=self.mesh, memory_config=t.DRAM_MEMORY_CONFIG)
        s = t.to_memory_config(d, plan.weight_memory_config())
        t.deallocate(d)
        return s


class Case:
    def __init__(self, pairs, form, rows):
        p = self.p = pairs
        p.C.Step.FORMS[form] = FORMS[form]
        self.step, self.rows, self.x = p.C.Step(p.bench, form), rows, None
        p.bench.seed(f"joined {form} {rows}")
        self.numbers = [self.step.data(rows) for _ in range(2)]
        self.inputs, self.planted = self.step.dev(self.numbers[0]), self.step.dev(self.numbers[0], planted=True)
        # The outputs: the streams if they are written, each read and its shard, then the linears'
        self.at = (1 if FORMS[form].get("y") else 0) + 1

    def two(self, inputs, weights=None):
        got = self.step.call(inputs)
        return got + self.p.linears.run(got[self.at], weights or self.p.weights, self.p.plans)

    def joined(self, inputs, weights=None):
        from models.demos.blackhole.nc95.tt.fused.linears.joined import Joined

        j, real = Joined(weights or self.p.weights, self.p.plans), self.p.bench.resid.run
        self.p.bench.resid.run = lambda *a, **k: real(*a, **k, joined=j)
        try:
            return self.step.call(inputs) + j.outs
        finally:
            self.p.bench.resid.run = real

    def host(self, got):
        return [t.cpu().to_torch_with_padded_shape() for t in got]

    def free(self, got):
        for t in got:
            self.p.ttnn.deallocate(t)

    def spoil(self, x):
        t = self.p.ttnn
        t.copy_host_to_device_tensor(t.from_torch(torch.full(tuple(x.shape), float("nan")), dtype=x.dtype, layout=x.layout), x)

    def dirty(self, shard):
        """rubbish in free L1 up to the lowest tensor, in the summer's page, and NaN where the next x will be. shard: a tensor like x"""
        b, t = self.p.bench, self.p.ttnn
        made = [t.allocate_tensor_on_device(shard, self.p.mesh) for _ in range(2)]
        room, fill = min(int(x.buffer_address()) for x in made), b.l1_fill.fill
        b.l1_fill.fill = lambda mesh, size, **k: fill(mesh, min(size, (room - BUFFERS_FROM) // 4096 * 4096), **k)
        try:
            b.dirty()
        finally:
            b.l1_fill.fill = fill
        for x in made:
            self.spoil(x)
            t.deallocate(x)


def check(case, expect_diff):
    t, mesh, bad = case.p.ttnn, case.p.mesh, []
    got = case.two(case.inputs)
    want, spec, names = case.host(got), got[case.at].spec, [f"output {i}" for i in range(len(got))]
    case.free(got)

    def judge(what, got):
        for name, a, b in zip(names, want, got):
            if n := int((bits(a) != bits(b)).sum()):
                bad.append(f"{what}, {name}: {n} other")
            if n := int((bits(b[..., case.rows :, :]) != 0).sum()):
                bad.append(f"{what}, {name}: {n} not 0 in the unused rows")

    where = None
    for what, inputs, rubbish in (("first", case.inputs, True), ("again", case.inputs, False), ("poison", case.planted, True), ("poison again", case.planted, True), ("after it", case.inputs, True)):
        if rubbish:
            case.dirty(spec)
        got = case.joined(inputs)
        where = [int(x.buffer_address()) for x in got]
        judge(what, case.host(got))
        case.free(got)
    got = case.joined(case.inputs, case.p.others)
    if all(torch.equal(bits(a), bits(b)) for a, b in zip(want[-2:], case.host(got)[-2:])):
        bad.append("other weights give the same bits")
    case.free(got)
    n0 = mesh.num_program_cache_entries()
    t0 = t.begin_trace_capture(mesh, cq_id=0)
    got = case.joined(case.inputs)
    t.end_trace_capture(mesh, t0, cq_id=0)
    if [int(x.buffer_address()) for x in got] != where or mesh.num_program_cache_entries() != n0:
        bad.append("the trace has another program, or writes elsewhere")
    new = case.step.hosts(case.numbers[1])
    old = case.step.hosts(case.numbers[0])
    ref = None
    for what, hosts in (("trace", old), ("trace, new inputs", new), ("trace, the first ones", old)):
        for h, d in zip(hosts, case.inputs):
            t.copy_host_to_device_tensor(h, d)
        case.spoil(got[case.at])
        t.execute_trace(mesh, t0, cq_id=0, blocking=True)
        now = case.host(got)
        if hosts is old:
            judge(what, now)
        else:
            ref = now
    t.release_trace(mesh, t0)
    case.free(got)
    for h, d in zip(new, case.inputs):
        t.copy_host_to_device_tensor(h, d)
    got = case.two(case.inputs)
    if not all(torch.equal(bits(a), bits(b)) for a, b in zip(case.host(got), ref)) or torch.equal(bits(ref[-1]), bits(want[-1])):
        bad.append("trace, new inputs: other bits, or those of the old ones")
    case.free(got)
    for h, d in zip(old, case.inputs):
        t.copy_host_to_device_tensor(h, d)
    wrong = [b for b in bad if f"output {len(names) - 2}" in b or f"output {len(names) - 1}" in b]
    return dict(bad=bad, ok=len(wrong) == len([b for b in bad if "output" in b]) and bool(wrong) if expect_diff else not bad)


def timed(case, order="0110"):
    t, mesh, traces, runs = case.p.ttnn, case.p.mesh, {}, {}
    for i, call in enumerate((case.two, case.joined)):
        for kind, n in (("row", 50), ("first", 1)):
            case.free(call(case.inputs))
            tid = t.begin_trace_capture(mesh, cq_id=0)
            for _ in range(n):
                case.free(call(case.inputs))
            t.end_trace_capture(mesh, tid, cq_id=0)
            traces[i, kind], runs[f"{'two joined'.split()[i]} {kind}"] = (tid, n), []
    for i in map(int, order):
        for kind, replays in (("row", 15), ("first", 45)):
            (tid, n), us = traces[i, kind], []
            for _ in range(replays + 1):
                t0 = time.perf_counter()
                t.execute_trace(mesh, tid, cq_id=0, blocking=True)
                us.append((time.perf_counter() - t0) * 1e6 / n)
            runs[f"{'two joined'.split()[i]} {kind}"].append(round(statistics.median(us[1:]), 2))
    for tid, _ in traces.values():
        t.release_trace(mesh, tid)
    return runs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--forms", nargs="*", choices=list(FORMS), default=list(FORMS))
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3, 6, 9, 12, 16])
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--expect-diff", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"args": vars(a), "flags": os.environ.get("TT_METAL_RUST_FLAGS", ""), "ok": False, "load": os.getloadavg(), "cases": []}
    mesh = R.open_mesh(1, trace_region_size=64 << 20)
    import ttnn

    try:
        pairs = Pairs(ttnn, mesh)
        for form in a.forms:
            for rows in a.rows:
                t0, case = time.time(), Case(pairs, form, rows)
                r = dict(form=form, rows=rows) | check(case, a.expect_diff) | (dict(us=timed(case)) if a.time else {})
                r["s"] = round(time.time() - t0, 1)
                case.free(case.inputs + case.planted)
                res["cases"].append(r)
                print(json.dumps(r), flush=True)
        res["programs"] = pairs.bench.rust.PROGRAMS.stats
        res["ok"] = len(res["cases"]) == len(a.forms) * len(a.rows) and all(r["ok"] for r in res["cases"])
    finally:
        R.close_mesh(mesh)
        res["load_end"] = os.getloadavg()
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    print("RESULT", "OK" if res["ok"] else "FAIL", len(res["cases"]), "cases", res.get("programs"), flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
