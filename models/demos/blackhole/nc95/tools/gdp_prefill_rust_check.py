# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""gdp_prefill's programs in Rust (tt/fused/gdp_prefill/rust.py) against the C++ kernels and float64, on one card or two, or the simulator.

--kernels pre post (default: both). Each of --sizes is N, the tokens of a span, and the cases of a size are tokens that count (real), tokens of an
earlier turn (front) and the span's first tile row, one after the other in the same program, so that a number that is left
over from the call before is noticed: a full span comes before each smaller one. On the same inputs in the same job:

  error     the live numbers of C++ and Rust against float64. g, beta and post's output: rms at most 1.02 times C++'s, the
            largest at most 1.1 times. q, k and v against float64 rounded to bf16: over all cases at most
            1.05 times as many wrong ones as C++, and none further off, in steps of bf16. The next window: each bit
  bits      how many numbers differ from C++'s (no rule for them, but for --same-bits)
  padding   all other numbers of the span are exactly 0, and nothing is written outside of it
  poison    the same with NaN, inf and 3e38 in all that doesn't count: tokens, rows, columns, free L1, the old output: the same bits
  again     the same call twice more
  cores     the same on --cores cores (default 1 and 5), whose runs are longer. A program that can't run on so few takes the
            fewest it can
--trace: a trace of the calls, replayed with other inputs, gives what calls without a trace give, and no program is built after the first ones.
Then `controls`: a wrong number in each output, in its padding and outside of the span have to be noticed.
--expect-diff: with TT_METAL_RUST_FLAGS=--wrong, exactly the kernels' planted errors have to be found in each case.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_RUST_TOOLCHAIN=DIR PYTHONPATH=$PWD:DIR/python \
        python models/demos/blackhole/nc95/tools/rs_run.py models/demos/blackhole/nc95/tools/gdp_prefill_rust_check.py --heads 2 --out x.json
"""

import argparse
import json
import os
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R

RUBBISH = torch.tensor([float("nan"), 3e38, float("inf"), -3e38, 1.0, float("-inf")])
FILLS = (0x7FC07F80, 0x7F61FF80, 0xFFFF7F61)  # NaN, inf and 3e38, as bf16 pairs and as fp32
RMS, LARGEST, WRONG = 1.02, 1.1, 1.05


def bits(x):
    return x.view(torch.int32 if x.dtype == torch.float32 else torch.int16)


def different(a, b):
    return int((bits(a) != bits(b)).sum())


def rubbish(shape, shift=0):
    n = int(torch.tensor(shape).prod())
    return RUBBISH[(torch.arange(n) + shift) % len(RUBBISH)].reshape(shape).clone()


def spans(n, *, wide):
    """(real, front, first tile row) for a span of n tokens, a full one before each other"""
    full = (n, 0, 0)
    reals = {r for r in (0, 1, 31, 32, 33, n - 1) if r < n}
    r = [full]
    for x in sorted(reals):
        r += [(x, 0, 0), full]
    for f in (1, 2, 3, 5, 17, 30, 31):
        r += [(n, f, 0)] + ([full] if wide else [])
    r += [(min(n, 33), 31, 0) if n > 32 else (31, 30, 0)]
    r += [(n, 0, 2), (n - 5, 0, 2)]
    return r


class Kernel:
    """One of the programs: what goes in and out, and what is right. A kernel gives
    inputs(case, poison)  [(tensor, dtype)]; poison: rubbish in all that doesn't count
    olds(case, poison)    [(tensor, dtype)]: what the outputs have before
    results(case, read)   {name: tensor} of what the call makes, and how many other numbers are not the old ones
    want(case)            {name: (rule, the right numbers, which of them count)}. All others have to be 0"""

    def __init__(self, b, n, heads):
        self.b, self.n, self.heads, self.rows = b, n, heads, -(-n // 32)
        self.C, self.N = heads * 704, 32 * self.rows
        self.label = f"{self.name} {n}, {heads} heads"
        self.fixed()
        self.data()

    def at_least(self):
        return 1

    def live(self, case):
        x = torch.zeros(self.N, dtype=torch.bool)
        x[case[1] : case[0]] = True
        return x

    def call(self, arm, case, *, poison=False, cores=None):
        """(each card's results, numbers written elsewhere)"""
        b, t = self.b, self.b.ttnn
        ins = [b.dev(x, d) for x, d in self.inputs(case, poison)]
        outs = [b.dev(x, d) for x, d in self.olds(case, poison)]
        before = [b.read(x) for x in outs]
        if poison:
            b.dirty()
        self.launch(arm, ins, outs, case, cores)
        after = [b.read(x) for x in outs]
        for x in (*ins, *outs):
            t.deallocate(x)
        cards = [self.results(case, [x[c] for x in after], [x[c] for x in before]) for c in range(b.tp)]
        return [x[0] for x in cards], max(x[1] for x in cards)


class Post(Kernel):
    """o rows 3 t + 2, z, weight -> out"""

    name = "post"

    def fixed(self):
        self.weight = (1 + 0.1 * torch.randn(1, 1, 1, self.heads * 64, generator=self.b.g)).bfloat16().float()

    def data(self):
        g, N, H = self.b.g, self.N, self.heads
        size = torch.logspace(-3, 2, N)[torch.randperm(N, generator=g)].view(1, N, 1)
        o = torch.randn(H, 3 * N, 64, generator=g)
        o[:, 2::3] *= size
        self.o, self.z = o, (2 * torch.randn(N, H * 64, generator=g)).bfloat16().float()

    def inputs(self, case, poison):
        t, N, H, row0, live = self.b.ttnn, self.N, self.heads, case[2], self.live(case)
        T = 32 * (row0 + self.rows + 1)
        o, w, P = self.o.clone(), torch.zeros(1, 1, 32, H * 64), torch.zeros(T, self.C + H * 64)
        if poison:
            keep = torch.zeros(3 * N, dtype=torch.bool)
            keep[2::3] = live
            o = torch.where(keep.view(1, -1, 1), o, rubbish(o.shape))
            w, P = rubbish(w.shape, 1), rubbish(P.shape, 2)
        w[:, :, :1] = self.weight
        z = P[32 * row0 : 32 * row0 + N, self.C :]
        z[live] = self.z[live]
        if not poison:
            z[~live] = self.z[~live]
        return [(o, t.float32), (P.view(1, 1, T, -1), t.bfloat16), (w, t.float32)]

    def olds(self, case, poison):
        shape = (1, 1, 32 * (case[2] + self.rows + 1), self.heads * 64)
        return [(rubbish(shape) if poison else torch.full(shape, self.b.OLD), self.b.ttnn.bfloat16)]

    def results(self, case, after, before):
        outside = torch.ones(after[0].shape[2], dtype=torch.bool)
        outside[32 * case[2] : 32 * (case[2] + self.rows)] = False
        x, y = after[0][0, 0], before[0][0, 0]
        return {"out": x[~outside].contiguous()}, different(x[outside].contiguous(), y[outside].contiguous())

    def launch(self, arm, ins, outs, case, cores=None):
        b, (real, front, row0) = self.b, case
        if cores:
            b.rust.post(*ins, *outs, heads=self.heads, tb0=row0, rows=self.rows, z=self.C // 32, real=real, front=front, cores=cores)
        else:
            os.environ[b.rust.SWITCH] = str(int(arm == "rust"))
            b.gp.post(*ins, *outs, heads=self.heads, tb0=row0, n=self.n, C=self.C, real=real, front=front)

    def want(self, case):
        o, z = self.o[:, 2::3].double(), self.z.double().view(-1, self.heads, 64).transpose(0, 1)
        g = o * z * torch.sigmoid(z)
        y = g / torch.sqrt((g * g).mean(-1, keepdim=True) + 1e-5) * self.weight.double().view(self.heads, 1, 64)
        y = y.transpose(0, 1).reshape(-1, self.heads * 64)
        return {"out": ("error", y, self.live(case).view(-1, 1).expand(y.shape))}

    def planted(self, case):
        return {"out: error"} if case[0] > case[1] else set()


class Pre(Kernel):
    """P, logits, window, taps, constants -> the next window, q, k, v, g, beta"""

    name = "pre"
    at_least = lambda self: self.rows  # noqa: E731  # cores: each makes g and beta of one tile row
    NAMES = ("window", "q", "k", "v", "g", "beta")

    def fixed(self):
        g, H = self.b.g, self.heads
        self.taps = (0.4 * torch.randn(4, self.C, generator=g)).bfloat16().float()
        self.dt = (0.5 * torch.randn(H, generator=g)).bfloat16().float()
        self.a = -torch.exp(0.5 * torch.randn(H, generator=g))

    def data(self):
        g, N, H = self.b.g, self.N, self.heads
        size = torch.logspace(-2, 1, N)[torch.randperm(N, generator=g)].view(N, 1)
        self.x = (size * torch.randn(N, self.C, generator=g)).bfloat16().float()
        self.win = torch.randn(3, self.C, generator=g).bfloat16().float()
        self.db = (3 * torch.randn(N, 4 * H, generator=g)).bfloat16().float()

    def inputs(self, case, poison):
        t, N, H, row0, live = self.b.ttnn, self.N, self.heads, case[2], self.live(case)
        T = 32 * (row0 + self.rows + 1)
        make = rubbish if poison else lambda shape, shift=0: torch.zeros(shape)
        P, db, win, gc = make((T, self.C + H * 64)), make((T, 64), 1), make((32, self.C), 2), make((32, 64), 3)
        for x, y in ((P[32 * row0 : 32 * row0 + N, : self.C], self.x), (db[32 * row0 : 32 * row0 + N, : 4 * H], self.db)):
            x[live] = y[live]
            if not poison:
                x[~live] = y[~live]
        win[:3], gc[:, :H], gc[:, 32 : 32 + H] = self.win, self.dt, self.a
        taps = []
        for i in range(4):
            taps.append(make((32, self.C), i))
            taps[-1][0] = self.taps[i]
        wide = lambda x: x.reshape(1, 1, *x.shape)  # noqa: E731
        return [(wide(x), t.bfloat16) for x in (P, db, win, *taps)] + [(wide(gc), t.float32)]

    def olds(self, case, poison):
        t, H, R = self.b.ttnn, self.heads, 3 * self.N
        shapes = [((1, 1, 32, self.C), t.bfloat16), *(((1, R, w), d) for w, d in ((H * 128, t.bfloat16), (H * 128, t.bfloat16), (H * 64, t.bfloat16), (32, t.float32), (32, t.float32)))]
        return [(rubbish(s, i) if poison else torch.full(s, self.b.OLD), d) for i, (s, d) in enumerate(shapes)]

    def results(self, case, after, before):
        r = {n: x.reshape(-1, x.shape[-1]).contiguous() for n, x in zip(self.NAMES, after)}
        if case[0]:
            return r, 0
        # Without a token there is no next window: the tensor keeps what it has.
        return {n: x for n, x in r.items() if n != "window"}, different(after[0], before[0])

    def launch(self, arm, ins, outs, case, cores=None):
        b, (real, front, row0) = self.b, case
        P, db, win, *taps, gc = ins
        if cores:
            b.rust.pre(P, db, win, taps, gc, *outs, heads=self.heads, tb0=row0, rows=self.rows, real=real, front=front, cores=cores)
        else:
            os.environ[b.rust.SWITCH] = str(int(arm == "rust"))
            b.gp.pre2(P, db, win, taps, gc, *outs, heads=self.heads, tb0=row0, n=self.n, real=real, front=front)

    def want(self, case):
        (real, front, _), H, N = case, self.heads, self.N
        x = torch.cat([torch.zeros(front, self.C), self.win, self.x[front:]]).double()  # x[t + 3] is token t's
        y = sum(self.taps[i].double() * x[i : i + N] for i in range(4))
        y = (y * torch.sigmoid(y)).float().bfloat16().float().double()  # through fp32, as C++'s own rounding
        s = torch.nn.functional.softplus(self.db[:, :H].double() + self.dt.double(), threshold=40)
        live, r = self.live(case), {}

        def rows(rule, name, at, width):
            """at(i): (the channels of householder i, tokens x n) or None"""
            full, on = torch.zeros(3 * N, width).double(), torch.zeros(3 * N, width, dtype=torch.bool)
            for i in range(3):
                if (v := at(i)) is not None:
                    full[i::3, : v.shape[1]] = v
                    on[i::3, : v.shape[1]] = live.view(-1, 1)
            r[name] = (rule, full, on)

        k, v = y[:, H * 128 : H * 512].reshape(N, H, 3, 128), y[:, H * 512 :].reshape(N, H, 3, 64)
        rows("rounded", "q", lambda i: y[:, : H * 128] if i == 2 else None, H * 128)
        rows("rounded", "k", lambda i: k[:, :, i].reshape(N, -1), H * 128)
        rows("rounded", "v", lambda i: v[:, :, i].reshape(N, -1), H * 64)
        rows("error", "g", lambda i: self.a.double() * s if i == 0 else None, 32)
        rows("error", "beta", lambda i: torch.sigmoid(self.db[:, H + i :: 3].double()), 32)
        if real:
            w, on = torch.zeros(32, self.C).double(), torch.zeros(32, self.C, dtype=torch.bool)
            w[:3], on[:3] = x[real : real + 3], True
            r["window"] = ("exact", w, on)
        return r

    def planted(self, case):
        """what the three errors of --wrong do: see kernels/pre.rs"""
        t, r = torch.arange(case[1], case[0]), set()
        if (t % 4 == 3).any():
            r |= {"k: error", "v: error"}
        zero, four = (t % 32 == 0).any(), (t % 32 == 4).any()
        if zero or four:
            r.add("q: error")
        # They change places in each tile row, so if only one of them counts, its values are where 0 belongs.
        rows = lambda x: {int(i) // 32 for i in t if i % 32 == x}  # noqa: E731
        if rows(0) != rows(4):
            r.add("q: padding not 0")
        if case[0] % 32:
            r |= {"k: padding not 0", "v: padding not 0"}
        return r


KERNELS = {k.name: k for k in (Post, Pre)}


class Bench:
    OLD = 7.0

    def __init__(self, mesh, tp, seed):
        import ttnn

        from models.demos.blackhole.nc95.tt.fused import gdp_prefill as gp, l1_fill
        from models.demos.blackhole.nc95.tt.fused.gdp_prefill import rust

        self.ttnn, self.mesh, self.tp, self.gp, self.rust, self.l1_fill = ttnn, mesh, tp, gp, rust, l1_fill
        self.g, self.fills = torch.Generator().manual_seed(seed), 0

    def host(self, x, dtype):
        t = self.ttnn
        return t.from_torch(x.contiguous(), dtype=dtype, layout=t.TILE_LAYOUT, **({"mesh_mapper": t.ReplicateTensorToMesh(self.mesh)} if self.tp == 2 else {}))

    def dev(self, x, dtype):
        return self.ttnn.to_device(self.host(x, dtype), self.mesh, memory_config=self.ttnn.DRAM_MEMORY_CONFIG)

    def dirty(self):
        self.l1_fill.fill(self.mesh, 1 << 20, pattern=FILLS[self.fills % 3])
        self.fills += 1

    def read(self, t):
        return [x.cpu().to_torch_with_padded_shape() for x in self.ttnn.get_device_tensors(t)]


def steps(got, want):
    """the largest distance in steps of bf16, both rounded to it"""
    at = lambda x: (lambda i: torch.where(i < 0, -(i & 0x7FFF), i))(bits(x.float().bfloat16().contiguous()).int())  # noqa: E731
    return int((at(got) - at(want)).abs().max()) if torch.isfinite(got).all() else 1 << 16


def errors(got, want):
    d = (got.double() - want).abs()
    if not torch.isfinite(d).all():
        return float("inf"), float("inf")
    size = want.pow(2).mean().sqrt()
    return float(d.pow(2).mean().sqrt() / size), float(d.max() / size)


def judge(cpp, rust, want, same_bits):
    """what is wrong, and the numbers of the record. cpp, rust: (each card's results, numbers changed elsewhere)"""
    bad, seen = {}, {}
    for card, (cs, rs) in enumerate(zip(cpp[0], rust[0])):
        for name, (rule, y, live) in want.items():
            c, r, what = cs[name], rs[name], f"card {card}, {name}"
            if n := int((bits(r[~live]) != 0).sum()):
                bad[f"{what}: padding not 0"] = n
            if not live.any():
                continue
            c, r, y = c[live], r[live], y[live]
            (ec, mc), (er, mr) = errors(c, y), errors(r, y)
            x = seen[what] = {"rule": rule, "numbers": r.numel(), "other bits": different(c, r), "rms": [ec, er], "largest": [mc, mr],
                              "wrong": [int((c.double() != y).sum()), int((r.double() != y).sum())]}
            if rule == "rounded":
                x["steps"] = [steps(c, y), steps(r, y)]
            # Of rounded numbers a few are one step off, where the true one is halfway. How many is judged for all cases together.
            if not {"error": lambda: er <= RMS * ec and mr <= LARGEST * mc, "rounded": lambda: x["steps"][1] <= max(1, x["steps"][0]), "exact": lambda: x["wrong"][1] == 0}[rule]():
                bad[f"{what}: error"] = x
            if same_bits and x["other bits"]:
                bad[f"{what}: other bits than C++"] = x["other bits"]
    if rust[1]:
        bad["written elsewhere"] = rust[1]
    return bad, seen


def one(b, k, case, a, keep):
    r = {"case": k.label, "real, front, row": case}
    cpp, rust, want = k.call("cpp", case), k.call("rust", case), k.want(case)
    r["bad"], r["seen"] = judge(cpp, rust, want, a.same_bits)

    def same(what, other):
        for card, (x, y) in enumerate(zip(rust[0], other[0])):
            for name in x:
                if n := different(x[name], y[name]):
                    r["bad"][f"{what}, card {card}, {name}"] = n
        if other[1]:
            r["bad"][f"{what}, elsewhere"] = other[1]

    same("poison", k.call("rust", case, poison=True))
    if a.again:
        for _ in range(2):
            same("again", k.call("rust", case))
    for n in {max(n, k.at_least()) for n in a.cores}:
        same(f"{n} cores", k.call("rust", case, cores=n))
    if not keep and case[1] < case[0] < k.N:
        keep.append((cpp, rust, want, case, k.label))
    r["ok"] = not r["bad"]
    return r


def trace(b, k, cases):
    """the cases one after the other in a trace, then twice with other inputs"""
    t, r, got = b.ttnn, {"case": k.label, "part": "trace", "bad": {}}, {}
    given = []
    for _ in range(3):
        k.data()
        given.append([k.inputs(c, False) for c in cases])
    for traced in (False, True):
        ins, runs, tid = [[b.dev(*x) for x in one] for one in given[0]], [], None
        outs = [[b.dev(*x) for x in k.olds(c, False)] for c in cases]
        launch = lambda: [k.launch("rust", i, o, c) for i, o, c in zip(ins, outs, cases)]  # noqa: E731
        launch()
        n = b.mesh.num_program_cache_entries()
        if traced:
            tid = t.begin_trace_capture(b.mesh, cq_id=0)
            launch()
            t.end_trace_capture(b.mesh, tid, cq_id=0)
        for new in given[1:]:
            for to, x in zip([x for one in ins for x in one], [x for one in new for x in one]):
                t.copy_host_to_device_tensor(b.host(*x), to)
            if traced:
                t.execute_trace(b.mesh, tid, cq_id=0, blocking=True)
            else:
                launch()
            runs.append([x for one in outs for out in one for x in b.read(out)])
        if traced:
            t.release_trace(b.mesh, tid)
        if b.mesh.num_program_cache_entries() != n:
            r["bad"]["new programs"] = b.mesh.num_program_cache_entries() - n
        got[traced] = runs
        for x in [x for one in (*ins, *outs) for x in one]:
            t.deallocate(x)
    for s, (p, q) in enumerate(zip(got[False], got[True])):
        if any(different(x, y) for x, y in zip(p, q)):
            r["bad"][f"replay {s}"] = "other bits than without a trace"
    if not any(different(x, y) for x, y in zip(*got[True])):
        r["bad"]["replays"] = "did nothing"
    r["ok"] = not r["bad"]
    return r


def controls(kept, same_bits):
    """a wrong number, a wrong bit and a number in padding of each output, and one written elsewhere, have to be noticed"""
    cpp, rust, want, _, label = kept
    r = {"part": "controls", "case": label, "bad": {}, "tried": 0}
    for name, (rule, _, live) in want.items():
        # The largest number of C++: a flipped exponent bit there is an error by any rule.
        big = int(torch.where(live, cpp[0][0][name].abs(), -1.0).argmax())
        for what, at, by in (("a live number", big, 1 << (28 if rust[0][0][name].dtype == torch.float32 else 12)), ("a live bit", big, 1), ("padding", int((~live).flatten().nonzero()[0]) if (~live).any() else None, 1)):
            if at is None or what == "a live bit" and not same_bits and rule != "exact":
                continue
            wrong = [dict(x) for x in rust[0]]
            wrong[0][name] = wrong[0][name].clone()
            bits(wrong[0][name]).view(-1)[at] ^= by
            r["tried"] += 1
            if not judge(cpp, (wrong, 0), want, same_bits)[0]:
                r["bad"][f"{name}, {what}"] = "not noticed"
    if not judge(cpp, (rust[0], 1), want, same_bits)[0]:
        r["bad"]["elsewhere"] = "not noticed"
    r["ok"] = not r["bad"]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", nargs="*", default=list(KERNELS), choices=list(KERNELS))
    ap.add_argument("--sizes", type=int, nargs="*", default=[256], help="tokens of a span")
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--cores", type=int, nargs="*", default=[1, 5], help="Rust also on so many cores, or the fewest that can do it")
    ap.add_argument("--cases", nargs="*", help="real:front:row instead of all")
    ap.add_argument("--wide", action="store_true", help="a full span before each front too")
    ap.add_argument("--same-bits", action="store_true", help="also stop at other bits than C++'s in live rows")
    ap.add_argument("--again", action="store_true")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--tp", type=int, default=1, choices=[1, 2])
    ap.add_argument("--expect-diff", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.tp == 2:
        R.set_tp(2)
    mesh = R.open_mesh(a.tp, trace_region_size=(16 << 20) if a.trace else 0)
    res = {"args": vars(a), "load": os.getloadavg(), "cases": []}

    def done(r):
        res["cases"].append(r)
        print(json.dumps(r), flush=True)

    try:
        b = Bench(mesh, a.tp, a.seed)
        for name in a.kernels:
            keep = []
            for n in a.sizes:
                k = KERNELS[name](b, n, a.heads)
                cases = [tuple(int(x) for x in c.split(":")) for c in a.cases] if a.cases else spans(n, wide=a.wide)
                for case in cases:
                    t0 = time.time()
                    k.data()
                    r = one(b, k, case, a, keep)
                    if a.expect_diff:
                        found = {x.split(", ")[-1] for x in r["bad"] if x.startswith("card") and "other bits" not in x}
                        r["ok"] = found == k.planted(case)
                    done(r | {"s": round(time.time() - t0, 1)})
                if a.trace:
                    done(trace(b, k, cases[:6]))
            if not a.expect_diff and keep:
                done(controls(keep[0], a.same_bits))
        res["ran"], res["plans"], res["programs"] = b.rust.RAN, b.rust.STATS, mesh.num_program_cache_entries()
        seen = [s for c in res["cases"] for s in c.get("seen", {}).values()]
        res["numbers"], res["other bits"] = sum(s["numbers"] for s in seen), sum(s["other bits"] for s in seen)
        rounded = [s for s in seen if s["rule"] == "rounded"]
        res["rounded"] = {"numbers": sum(s["numbers"] for s in rounded), "wrong": [sum(s["wrong"][i] for s in rounded) for i in (0, 1)],
                          "steps": [max((s["steps"][i] for s in rounded), default=0) for i in (0, 1)]}
    finally:
        R.close_mesh(mesh)
    # A plan that is never used again has not shown that its numbers are changed
    res["n"], res["ok"] = len(res["cases"]), all(c["ok"] for c in res["cases"]) and (len(res["cases"]) < 3 or res["plans"]["used_again"] > 0)
    x = res["rounded"]
    # Below 10^7 numbers there are too few wrong ones to compare how many: only a much larger share stops the check.
    if not a.expect_diff and (x["wrong"][1] > (WRONG * x["wrong"][0] if x["numbers"] >= 1e7 else 2 * x["wrong"][0] + 10) or x["steps"][1] > max(x["steps"][0], 1)):
        res["ok"] = False
        print("more wrong numbers than C++, or further off:", x, flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("RESULT", "ALL OK" if res["ok"] else "FAIL", res["n"], "cases,", res["other bits"], "of", res["numbers"], "numbers with other bits, rounded ones", res["rounded"], res["plans"], flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
