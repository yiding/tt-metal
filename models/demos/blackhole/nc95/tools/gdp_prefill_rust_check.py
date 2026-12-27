# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""gdp_prefill's programs in Rust (tt/fused/gdp_prefill/rust.py) against the C++ kernels and float64, on one card or two, or the simulator.

--kernels post. Each of --sizes is N, the tokens of a span, and the cases of a size are tokens that count (real), tokens of an
earlier turn (front) and the span's first tile row, one after the other in the same program, so that a number that is left
over from the call before is noticed: a full span comes before each smaller one. On the same inputs in the same job:

  error     the live rows of C++ and Rust against float64: rms at most 1.02 times C++'s, the largest at most 1.1 times
  bits      how many numbers differ from C++'s (no rule for them, but for --same-bits)
  padding   the rows of all other tokens are exactly 0, and nothing is written outside of the span
  poison    the same with NaN, inf and 3e38 in all that doesn't count: tokens, rows, columns, free L1, the old output: the same bits
  again     the same call twice more
  cores     the same on --cores cores (default 2 and 5), whose runs are longer
--trace: a trace of the calls, replayed with other inputs, gives what calls without a trace give, and no program is built after the first ones.
Then `controls`: a wrong bit in a live row, in padding and outside of the span have to be noticed.
--expect-diff: with TT_METAL_RUST_FLAGS=--wrong, each case has to fail, but only by the error's rule or --same-bits.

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
RMS, LARGEST = 1.02, 1.1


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


class Post:
    """o rows 3 t + 2, z, weight -> out"""

    name = "post"

    def __init__(self, b, n, heads):
        self.b, self.n, self.heads, self.rows = b, n, heads, -(-n // 32)
        self.C = heads * 704
        self.label = f"post {n}, {heads} heads"
        g = b.g
        self.weight = (1 + 0.1 * torch.randn(1, 1, 1, heads * 64, generator=g)).bfloat16().float()
        self.data()

    def data(self):
        g, N, H = self.b.g, 32 * self.rows, self.heads
        size = torch.logspace(-3, 2, N)[torch.randperm(N, generator=g)].view(1, N, 1)
        o = torch.randn(H, 3 * N, 64, generator=g)
        o[:, 2::3] *= size
        self.o, self.z = o, (2 * torch.randn(N, H * 64, generator=g)).bfloat16().float()

    def tensors(self, real, front, row0, poison):
        """on the device: o, P, weight. poison: rubbish in all that doesn't count"""
        b, t, N, H = self.b, self.b.ttnn, 32 * self.rows, self.heads
        live = torch.zeros(N, dtype=torch.bool)
        live[front:real] = True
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
        return b.dev(o, t.float32), b.dev(P.view(1, 1, T, -1), t.bfloat16), b.dev(w, t.float32), T

    def call(self, arm, case, *, poison=False, cores=None):
        """(each card's output, all rows of the pass)"""
        b, t, (real, front, row0) = self.b, self.b.ttnn, case
        o, P, w, T = self.tensors(real, front, row0, poison)
        old = torch.full((1, 1, T, self.heads * 64), b.OLD) if not poison else rubbish((1, 1, T, self.heads * 64))
        out = b.dev(old, t.bfloat16)
        before = b.read(out)
        if poison:
            b.dirty()
        self.launch(arm, o, P, w, out, case, cores)
        r = b.read(out)
        outside = torch.ones(T, dtype=torch.bool)
        outside[32 * row0 : 32 * (row0 + self.rows)] = False
        spoilt = max(different(x[0, 0, outside].contiguous(), y[0, 0, outside].contiguous()) for x, y in zip(r, before))
        for x in (o, P, w, out):
            t.deallocate(x)
        return [x[0, 0, ~outside].contiguous() for x in r], spoilt

    def launch(self, arm, o, P, w, out, case, cores=None):
        b, (real, front, row0) = self.b, case
        if cores:
            b.rust.post(o, P, w, out, heads=self.heads, tb0=row0, rows=self.rows, z=self.C // 32, real=real, front=front, cores=cores)
        else:
            os.environ[b.rust.SWITCH] = str(int(arm == "rust"))
            b.gp.post(o, P, w, out, heads=self.heads, tb0=row0, n=self.n, C=self.C, real=real, front=front)

    def reference(self):
        o, z = self.o[:, 2::3].double(), self.z.double().view(-1, self.heads, 64).transpose(0, 1)
        g = o * z * torch.sigmoid(z)
        y = g / torch.sqrt((g * g).mean(-1, keepdim=True) + 1e-5) * self.weight.double().view(self.heads, 1, 64)
        return y.transpose(0, 1).reshape(-1, self.heads * 64)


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


def errors(got, want):
    d = (got.double() - want).abs()
    if not torch.isfinite(d).all():
        return float("inf"), float("inf")
    size = want.pow(2).mean().sqrt()
    return float(d.pow(2).mean().sqrt() / size), float(d.max() / size)


def judge(cpp, rust, want, case, same_bits):
    """what is wrong, and the numbers of the record. cpp, rust: (each card's rows of the span, numbers changed outside of it)"""
    (real, front, _), bad, seen = case, {}, {}
    live = torch.zeros(want.shape[0], dtype=torch.bool)
    live[front:real] = True
    for card, (c, r) in enumerate(zip(cpp[0], rust[0])):
        if n := int((bits(r[~live].contiguous()) != 0).sum()):
            bad[f"card {card}: padding not 0"] = n
        if not live.any():
            continue
        c, r, y = c[live].contiguous(), r[live].contiguous(), want[live]
        (ec, mc), (er, mr) = errors(c, y), errors(r, y)
        seen[card] = {"numbers": r.numel(), "other bits": different(c, r), "rms": [ec, er], "largest": [mc, mr]}
        if not (er <= RMS * ec and mr <= LARGEST * mc):
            bad[f"card {card}: error"] = seen[card]
        if same_bits and seen[card]["other bits"]:
            bad[f"card {card}: other bits than C++"] = seen[card]["other bits"]
    if rust[1]:
        bad["written outside of the span"] = rust[1]
    return bad, seen


def one(b, k, case, a, keep):
    r = {"case": k.label, "real, front, row": case}
    cpp, rust, want = k.call("cpp", case), k.call("rust", case), k.reference()
    r["bad"], r["seen"] = judge(cpp, rust, want, case, a.same_bits)

    def same(what, other):
        for card, (x, y) in enumerate(zip(rust[0], other[0])):
            if n := different(x, y):
                r["bad"][f"{what}, card {card}"] = n
        if other[1]:
            r["bad"][f"{what}, outside"] = other[1]

    same("poison", k.call("rust", case, poison=True))
    if a.again:
        for _ in range(2):
            same("again", k.call("rust", case))
    for n in a.cores:
        same(f"{n} cores", k.call("rust", case, cores=n))
    keep.append((cpp, rust, want, case))
    r["ok"] = not r["bad"]
    return r


def trace(b, k, cases):
    """the cases one after the other in a trace, then twice with other inputs"""
    t, r, got = b.ttnn, {"case": k.label, "part": "trace", "bad": {}}, {}
    given = []
    for _ in range(3):
        k.data()
        given.append((k.o.clone(), k.z.clone()))
    for traced in (False, True):
        k.o, k.z = given[0]
        dev, runs, tid = [k.tensors(*c, False)[:3] for c in cases], [], None
        outs = [b.dev(torch.full((1, 1, int(d[1].shape[2]), k.heads * 64), b.OLD), t.bfloat16) for d in dev]
        launch = lambda: [k.launch("rust", *d, out, c) for d, out, c in zip(dev, outs, cases)]  # noqa: E731
        launch()
        n = b.mesh.num_program_cache_entries()
        if traced:
            tid = t.begin_trace_capture(b.mesh, cq_id=0)
            launch()
            t.end_trace_capture(b.mesh, tid, cq_id=0)
        for o, z in given[1:]:
            k.o, k.z = o, z
            for c, d in zip(cases, dev):
                N, row0 = 32 * k.rows, c[2]
                P = torch.zeros(int(d[1].shape[2]), k.C + k.heads * 64)
                P[32 * row0 : 32 * row0 + N, k.C :] = z
                t.copy_host_to_device_tensor(b.host(o, t.float32), d[0])
                t.copy_host_to_device_tensor(b.host(P.view(1, 1, *P.shape), t.bfloat16), d[1])
            if traced:
                t.execute_trace(b.mesh, tid, cq_id=0, blocking=True)
            else:
                launch()
            runs.append([x for out in outs for x in b.read(out)])
        if traced:
            t.release_trace(b.mesh, tid)
        if b.mesh.num_program_cache_entries() != n:
            r["bad"]["new programs"] = b.mesh.num_program_cache_entries() - n
        got[traced] = runs
        for x in [*outs, *(x for d in dev for x in d)]:
            t.deallocate(x)
    for s, (p, q) in enumerate(zip(got[False], got[True])):
        if any(different(x, y) for x, y in zip(p, q)):
            r["bad"][f"replay {s}"] = "other bits than without a trace"
    if not different(got[True][0][0], got[True][1][0]):
        r["bad"]["replays"] = "did nothing"
    r["ok"] = not r["bad"]
    return r


def controls(keep, same_bits):
    """each has to be noticed"""
    r = {"part": "controls", "bad": {}}
    cpp, rust, want, case = next(x for x in keep if 0 < x[3][0] < x[2].shape[0])
    for name, row, by in (("a live number", case[0] - 1, 1 << 12), ("a live bit", case[0] - 1, 1), ("padding", case[0], 1)):
        if name == "a live bit" and not same_bits:
            continue
        wrong = [x.clone() for x in rust[0]]
        bits(wrong[0])[row, 5] ^= by
        if not judge(cpp, (wrong, 0), want, case, same_bits)[0]:
            r["bad"][name] = "not noticed"
    if not judge(cpp, (rust[0], 1), want, case, same_bits)[0]:
        r["bad"]["outside"] = "not noticed"
    r["ok"] = not r["bad"]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", nargs="*", default=["post"], choices=["post"])
    ap.add_argument("--sizes", type=int, nargs="*", default=[256], help="tokens of a span")
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--cores", type=int, nargs="*", default=[2, 5], help="Rust also on so many cores")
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
    res, keep = {"args": vars(a), "load": os.getloadavg(), "cases": []}, []

    def done(r):
        res["cases"].append(r)
        print(json.dumps(r), flush=True)

    try:
        b = Bench(mesh, a.tp, a.seed)
        for n in a.sizes:
            k = Post(b, n, a.heads)
            cases = [tuple(int(x) for x in c.split(":")) for c in a.cases] if a.cases else spans(n, wide=a.wide)
            for case in cases:
                t0 = time.time()
                r = one(b, k, case, a, keep)
                if a.expect_diff:
                    live = case[0] > case[1]
                    r["ok"] = all("error" in x or "other bits" in x for x in r["bad"]) and bool(r["bad"]) == live
                done(r | {"s": round(time.time() - t0, 1)})
            if a.trace:
                done(trace(b, k, cases[:6]))
        if not a.expect_diff:
            done(controls(keep, a.same_bits))
        res["ran"], res["plans"], res["programs"] = b.rust.RAN, b.rust.STATS, mesh.num_program_cache_entries()
        seen = [s for c in res["cases"] for s in c.get("seen", {}).values()]
        res["numbers"], res["other bits"] = sum(s["numbers"] for s in seen), sum(s["other bits"] for s in seen)
    finally:
        R.close_mesh(mesh)
    # A plan that is never used again has not shown that its numbers are changed
    res["n"], res["ok"] = len(res["cases"]), all(c["ok"] for c in res["cases"]) and (len(res["cases"]) < 3 or res["plans"]["used_again"] > 0)
    json.dump(res, open(a.out, "w"), indent=1)
    print("RESULT", "ALL OK" if res["ok"] else "FAIL", res["n"], "cases,", res["other bits"], "of", res["numbers"], "numbers with other bits", res["plans"], flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
