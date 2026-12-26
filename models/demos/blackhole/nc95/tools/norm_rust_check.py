# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The norms in Rust (tt/fused/resid/rust.py) against the C++ kernels, bit by bit, on one card or two, or the simulator.

--kernels ln: LayerNorm of --widths (the DSA index's query and key norms) with and without the shard copy.
For each of --rows:
  bits    the rows of the step have the bits of the C++ kernels; the shard copy is the output; the errors of both against
          float64 are in the record
  padding every other number of the Rust output is 0, padding rows included
  poison  the same call with NaN, inf and 3e38 in the unused rows of all inputs, in free L1 and in the summer's page from
          before: the same bits
  again   the same call twice more: the same bits
--kernels rows: the residual program's prompt form, each of --forms, also with NaN, inf and 3e38 in the last 5 rows: the others keep their bits.
--trace: a trace of the calls replayed with other inputs gives what calls without a trace give, and no program is built after the first call.
Then `controls`: one number of a result changed in its last bit, and one number of padding, have to be noticed.
--expect-diff: with TT_METAL_RUST_FLAGS=--wrong, each case has to differ from C++.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_RUST_TOOLCHAIN=DIR PYTHONPATH=$PWD:DIR/python \
        python models/demos/blackhole/nc95/tools/rs_run.py models/demos/blackhole/nc95/tools/norm_rust_check.py --out x.json
"""

import argparse
import json
import os
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R

FILLS = (0x7FC07F80, 0x7F61FF80, 0xFFFF7F61)  # NaN, inf and 3e38, as bf16 pairs and as fp32
RUBBISH = (float("nan"), 3e38, float("inf"), -3e38, 1.0)
EPS = 1e-6


class Bench:
    def __init__(self, mesh, tp, seed):
        import ttnn

        from models.demos.blackhole.nc95.tt.fused import l1_fill, ln, resid
        from models.demos.blackhole.nc95.tt.fused.resid import rust

        self.ttnn, self.mesh, self.tp, self.ln, self.resid, self.rust, self.l1_fill = ttnn, mesh, tp, ln, resid, rust, l1_fill
        self.g, self.fills = torch.Generator().manual_seed(seed), 0

    def host(self, x, dtype, layout=None):
        t = self.ttnn
        return t.from_torch(x.contiguous(), dtype=dtype, layout=layout or t.TILE_LAYOUT,
                            **({"mesh_mapper": t.ReplicateTensorToMesh(self.mesh)} if self.tp == 2 else {}))

    def rows_host(self, x, dtype, planted):
        """[a, b, n, w] in tiles whose other rows are 0, or rubbish"""
        a, b, n, w = x.shape
        full = torch.zeros(a, b, 32, w)
        if planted:
            full = torch.tensor(RUBBISH)[torch.arange(full.numel()) % len(RUBBISH)].reshape(full.shape).clone()
        full[:, :, :n] = x
        return self.host(full, dtype)

    def rows_dev(self, x, dtype, planted=False):
        t, (a, b, n, w) = self.ttnn, x.shape
        d = t.to_device(self.rows_host(x, dtype, planted), self.mesh, memory_config=t.DRAM_MEMORY_CONFIG)
        return t.reshape(d, t.Shape([a, b, n, w]), t.Shape([a, b, 32, w]))

    def switch(self, arm, name):
        os.environ[self.rust.SWITCHES[name]] = "1" if arm == "rust" else "0"

    def dirty(self):
        """rubbish in free L1, and in the pages in which the summer gets the sums"""
        pattern = FILLS[self.fills % 3]
        self.l1_fill.fill(self.mesh, 1 << 20, pattern=pattern)
        for (_, page) in list(self.rust._SUMS._entries.values()):
            word = pattern - (1 << 32) if pattern >> 31 else pattern
            x = torch.full((1, 1, 1, self.rust.PAGE), word, dtype=torch.int32).view(torch.float32)
            h = self.host(x, self.ttnn.float32, self.ttnn.ROW_MAJOR_LAYOUT)
            self.ttnn.copy_host_to_device_tensor(h, page)
            back = self.read(page)[0]
            assert not torch.isfinite(back).all() or back.abs().max() > 1e38, "the page has no rubbish"
        self.fills += 1

    def read(self, t):
        """each card's numbers, with padding"""
        return [x.cpu().to_torch_with_padded_shape() for x in self.ttnn.get_device_tensors(t)]


def bits(x):
    return x.view(torch.int32 if x.dtype == torch.float32 else torch.int16)


def different(a, b):
    return int((bits(a) != bits(b)).sum())


class Ln:
    name = "ln"

    def __init__(self, b, width, shard):
        self.b, self.width, self.shard = b, width, shard
        g = b.g
        self.w, self.bias = torch.rand(width, generator=g) + 0.5, torch.randn(width, generator=g) * 0.1
        self.wr, self.br = b.resid.replicate_rows(self.w, b.mesh), b.resid.replicate_rows(self.bias, b.mesh)
        self.label = f"ln {width}{' shard' if shard else ''}"

    def data(self, rows):
        g = self.b.g
        # Rows of different sizes, and one with a few large numbers, as the hidden has
        x = torch.randn(1, 1, rows, self.width, generator=g) * torch.logspace(-2, 2, rows).view(1, 1, rows, 1) + 0.3
        x[0, 0, -1, :: max(1, self.width // 7)] *= 50
        return [x.bfloat16().float()]

    def dev(self, xs, planted=False):
        return [self.b.rows_dev(x, self.b.ttnn.bfloat16, planted) for x in xs]

    def hosts(self, xs):
        return [self.b.host(x, self.b.ttnn.bfloat16) for x in xs]

    def config(self):
        t = self.b.ttnn
        if not self.shard:
            return None
        per, cards = 12, [t.CoreCoord(x, 0) for x in range(self.width // 32 // 12)]
        spec = t.ShardSpec(t.CoreRangeSet([t.CoreRange(cards[0], cards[-1])]), [32, 32 * per], t.ShardOrientation.ROW_MAJOR)
        return t.MemoryConfig(t.TensorMemoryLayout.WIDTH_SHARDED, t.BufferType.L1, spec)

    def call(self, arm, dev):
        self.b.switch(arm, self.name)
        r = self.b.ln.run(dev[0], self.wr, self.br, EPS, shard=self.config())
        return list(r) if self.shard else [r]

    def reference(self, xs):
        x = xs[0].double()
        mu = x.mean(-1, keepdim=True)
        y = (x - mu) / torch.sqrt(((x - mu) ** 2).mean(-1, keepdim=True) + EPS) * self.w.double() + self.bias.double()
        return [y] * (2 if self.shard else 1)


class Rows:
    """the residual program's prompt form: --prompt-rows, on as many cores as --cores says, so that some have more row tiles than others"""

    name = "rows"
    FORMS = {"w0": (3, 2, 0), "w1": (3, 2, 1), "w2": (3, 2, 2), "w1 one part": (3, 1, 1), "w2 one part": (3, 1, 2), "r1": (3, 0, 1),
             "r2": (3, 0, 2), "1 stream r1": (1, 0, 1), "1 stream r2": (1, 0, 2)}  # streams, parts of y (0: no write), reads

    def __init__(self, b, form, cores):
        self.b, self.cores, (self.ns, self.parts, self.reads) = b, cores, self.FORMS[form]
        self.w = [(1 + 0.1 * torch.randn(3072, generator=b.g)).bfloat16().float() for _ in range(self.reads)]
        self.wr = [b.resid.replicate_rows(w, b.mesh) for w in self.w]
        self.ret, self.wrt, self.f = (0.9, 1.1, 0.7), (0.3, 0.5, 1.2), ((0.2, 0.5, 0.9)[: self.ns], (0.6, 0.1, 0.33)[: self.ns])
        self.label = f"rows {form}{f' {cores} cores' if cores else ''}"

    def data(self, rows):
        g = self.b.g
        size = torch.logspace(-2, 2, rows).view(1, 1, rows, 1)
        x = [torch.randn(1, self.ns, rows, 3072, generator=g) * size]
        return x + ([torch.randn(self.parts, 1, rows, 3072, generator=g) * size.flip(2)] if self.parts else [])

    def hosts(self, xs):
        return [self.b.host(x, self.b.ttnn.float32) for x in xs]

    def dev(self, xs, planted=False):
        t, r = self.b.ttnn, []
        for x in xs:
            a, b, n, w = x.shape
            full = torch.zeros(a, b, -(-n // 32) * 32, w)
            if planted:
                full = torch.tensor(RUBBISH)[torch.arange(full.numel()) % len(RUBBISH)].reshape(full.shape).clone()
            full[:, :, :n] = x
            d = t.to_device(self.b.host(full, t.float32), self.b.mesh, memory_config=t.DRAM_MEMORY_CONFIG)
            r.append(d if n % 32 == 0 else t.reshape(d, t.Shape([a, b, n, w]), t.Shape(list(full.shape))))
        return r

    def call(self, arm, dev):
        self.b.switch(arm, self.name)
        y = dict(y=dev[1], ret=self.ret, wr=self.wrt) if self.parts else {}
        new, reads = self.b.resid.run_rows(dev[0], reads=list(zip(self.f, self.wr)), cores=self.cores, **y)
        return ([new] if self.parts else []) + reads

    def reference(self, xs):
        s, out = xs[0].double(), []
        three = lambda f: torch.tensor(f, dtype=torch.float64).view(1, -1, 1, 1)  # noqa: E731
        if self.parts:
            s = s * three(self.ret) + xs[1].double().sum(0, keepdim=True) * three(self.wrt)
            out.append(s)
        for f, w in zip(self.f, self.w):
            x = (s * three(f)).sum(1, keepdim=True)
            out.append(x / torch.sqrt((x**2).mean(-1, keepdim=True) + 1e-5) * w.double())
        return out


def outs(b, case, arm, dev, dirty=False):
    if dirty:
        b.dirty()
    ts = case.call(arm, dev)
    r = [b.read(t) for t in ts]
    for t in ts:
        b.ttnn.deallocate(t)
    return r


def judge(cpp, rust, rows):
    """what is wrong: names of outputs, cards"""
    bad = {}
    for o, (cs, rs) in enumerate(zip(cpp, rust)):
        for card, (c, r) in enumerate(zip(cs, rs)):
            if n := different(c[..., :rows, :].contiguous(), r[..., :rows, :].contiguous()):
                bad[f"output {o}, card {card}: other bits than C++"] = n
            if n := int((bits(r[..., rows:, :].contiguous()) != 0).sum()):
                bad[f"output {o}, card {card}: padding not 0"] = n
    return bad


def one(b, case, rows, keep):
    xs = case.data(rows)
    dev = case.dev(xs)
    cpp, rust = outs(b, case, "cpp", dev), outs(b, case, "rust", dev)
    r = {"case": case.label, "rows": rows, "bad": judge(cpp, rust, rows)}
    for arm, o in (("cpp", cpp), ("rust", rust)):
        e = [(x[0][..., :rows, :].double() - y).abs().max() / y.abs().max() for x, y in zip(o, case.reference(xs))]
        r[f"error {arm}"] = float(max(e))
    if not all(torch.isfinite(x).all() for o in cpp for x in [o[0][..., :rows, :]]):
        r["bad"]["the C++ output isn't finite"] = True
    same = lambda what, other: r["bad"].update({f"{what}, output {o}, card {c}": n for o, (p, q) in enumerate(zip(rust, other))  # noqa: E731
                                                for c, (x, y) in enumerate(zip(p, q)) if (n := different(x, y))})
    for _ in range(2):
        same("again", outs(b, case, "rust", dev))
    same("poison", outs(b, case, "rust", case.dev(xs, planted=True), dirty=True))
    if case.name == "rows":  # the last rows of a chunk that is longer than its text: what they have doesn't reach the others
        spoilt, k = [x.clone() for x in xs], max(1, rows - 5)
        for x in spoilt:
            x[:, :, k:] = torch.tensor(RUBBISH)[torch.arange(x[:, :, k:].numel()) % len(RUBBISH)].reshape(x[:, :, k:].shape)
        other = outs(b, case, "rust", case.dev(spoilt))
        cut = lambda o: [[x[..., :k, :].contiguous() for x in t] for t in o]  # noqa: E731
        r["bad"] |= {f"rubbish in the last rows, {n}": x for n, x in judge(cut(rust), cut(other), k).items()}
        if all(torch.isfinite(x).all() for t in other for x in t):
            r["bad"]["rubbish in the last rows"] = "did nothing"
    if len(rust) > 1 and case.name == "ln" and different(rust[0][0], rust[1][0]):
        r["bad"]["the shard isn't the output"] = True
    keep.append((cpp, rust, rows))
    r["ok"] = not r["bad"]
    return r


def trace(b, case, rows):
    t, r = b.ttnn, {"case": case.label, "rows": rows, "part": "trace", "bad": {}}
    steps, got = [case.data(rows) for _ in range(3)], {}
    for traced in (False, True):
        dev = case.dev(steps[0])
        first = [case.call("rust", dev) for _ in range(2)]
        runs, n, tid = [], b.mesh.num_program_cache_entries(), None
        if traced:
            tid = t.begin_trace_capture(b.mesh, cq_id=0)
            o = [case.call("rust", dev) for _ in range(2)]
            t.end_trace_capture(b.mesh, tid, cq_id=0)
        for xs in steps[1:]:
            for h, d in zip(case.hosts(xs), dev):
                t.copy_host_to_device_tensor(h, d)
            if traced:
                t.execute_trace(b.mesh, tid, cq_id=0, blocking=True)
            else:
                o = [case.call("rust", dev) for _ in range(2)]
            runs.append([b.read(x) for y in o for x in y])
        if traced:
            t.release_trace(b.mesh, tid)
        if b.mesh.num_program_cache_entries() != n:
            r["bad"]["new programs"] = b.mesh.num_program_cache_entries() - n
        got[traced] = runs
        del first
    for s, (p, q) in enumerate(zip(got[False], got[True])):
        if any(different(x, y) for i, j in zip(p, q) for x, y in zip(i, j)):
            r["bad"][f"step {s}"] = "other bits than without a trace"
    if not different(got[True][0][0][0], got[True][1][0][0]):
        r["bad"]["replays"] = "did nothing"
    r["ok"] = not r["bad"]
    return r


def controls(keep):
    """each has to be noticed"""
    cpp, rust, rows = keep[0]
    r = {"part": "controls", "bad": {}}
    for name, row in (("a live number", rows - 1), ("padding", rows)):
        if row >= rust[0][0].shape[-2]:
            continue  # no padding with whole tiles
        wrong = [[x.clone() for x in o] for o in rust]
        bits(wrong[0][0])[0, 0, row, 5] ^= 1
        if not judge(cpp, wrong, rows):
            r["bad"][name] = "not noticed"
    r["ok"] = not r["bad"]
    return r


def cases(b, a):
    for k in a.kernels:
        if k == "ln":
            for w in a.widths:
                for shard in ((False, True) if w == 3072 else (False,)):
                    yield Ln(b, w, shard)
        if k == "rows":
            for form in a.forms:
                yield Rows(b, form, a.cores)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", nargs="*", default=["ln"], choices=["ln", "rows"])
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 2, 3, 4, 5, 6, 8, 9, 12, 13, 16])
    ap.add_argument("--prompt-rows", type=int, nargs="*", default=[64], help="for rows")
    ap.add_argument("--cores", type=int, help="for rows: at most so many (default: all)")
    ap.add_argument("--forms", nargs="*", default=list(Rows.FORMS), choices=list(Rows.FORMS))
    ap.add_argument("--widths", type=int, nargs="*", default=[3072, 128])
    ap.add_argument("--tp", type=int, default=1, choices=[1, 2])
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--expect-diff", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.tp == 2:
        R.set_tp(2)
    mesh = R.open_mesh(a.tp, trace_region_size=(16 << 20) if a.trace else 0)
    res, keep = {"args": vars(a), "load": os.getloadavg(), "cases": []}, []
    try:
        b = Bench(mesh, a.tp, a.seed)
        for case in cases(b, a):
            counts = a.prompt_rows if case.name == "rows" else a.rows
            for rows in counts:
                t0 = time.time()
                r = one(b, case, rows, keep)
                if a.expect_diff:
                    r["ok"] = any("other bits than C++" in k for k in r["bad"]) and not any("padding" in k or "again" in k or "poison" in k for k in r["bad"])
                res["cases"].append(r | {"s": round(time.time() - t0, 1)})
                print(json.dumps(res["cases"][-1]), flush=True)
            if a.trace:
                res["cases"].append(trace(b, case, counts[-1]))
                print(json.dumps(res["cases"][-1]), flush=True)
        if not a.expect_diff:
            res["cases"].append(controls(keep))
            print(json.dumps(res["cases"][-1]), flush=True)
        res["ran"] = b.rust.RAN
    finally:
        R.close_mesh(mesh)
    res["n"], res["ok"] = len(res["cases"]), all(c["ok"] for c in res["cases"])
    json.dump(res, open(a.out, "w"), indent=1)
    print("RESULT", "ALL OK" if res["ok"] else "FAIL", res["n"], "cases", flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
