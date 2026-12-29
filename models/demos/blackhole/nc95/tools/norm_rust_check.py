# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The norms (tt/fused/resid/rust.py) against float64 and their recorded results (recorded.py), on one card or two, or the simulator.

--kernels ln: LayerNorm of --widths (the DSA index's query and key norms) with and without the shard copy.
For each of --rows:
  error   against float64, the largest over the largest number: at most LIMITS
  bits    the live rows as recorded; the shard copy is the output
  padding every other number of the output is 0, padding rows included
  poison  the same call with NaN, inf and 3e38 in the unused rows of all inputs, in free L1 and in the summer's page from
          before: the same bits
  again   the same call twice more: the same bits
--kernels step: the same for the residual program of a step, each of --step-forms.
For its forms with `extra` also `former`: the same bits as ttnn.add of extra and then the form without it, which the model had before.
--kernels rows: the residual program's prompt form, each of --forms, also with NaN, inf and 3e38 in the last 5 rows: the others keep their bits.
For ln and step also `programs`: all these row counts need one program for each number of groups of 4 rows, here and on the card.
--trace: a trace of the calls replayed with other inputs gives what calls without a trace give, and no program is built after the first call.
Then `controls`: one number of a result changed in its last bit, and one number of padding, have to be noticed.
--expect-diff: with TT_METAL_RUST_FLAGS=--wrong, each case has to have other bits than recorded.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_RUST_TOOLCHAIN=DIR PYTHONPATH=$PWD:DIR/python \
        python models/demos/blackhole/nc95/tools/rs_run.py models/demos/blackhole/nc95/tools/norm_rust_check.py --out x.json
"""

import argparse
import json
import os
import time
import zlib

import torch

from models.demos.blackhole.nc95.tools import recorded
from models.demos.blackhole.nc95.tools.ar_pages import to_pages
from models.demos.blackhole.nc95.tt import runtime as R

FILLS = (0x7FC07F80, 0x7F61FF80, 0xFFFF7F61)  # NaN, inf and 3e38, as bf16 pairs and as fp32
RUBBISH = (float("nan"), 3e38, float("inf"), -3e38, 1.0)
EPS = 1e-6
# 1.5 times the largest error that the C++ kernels had (3.6e-3, 6.8e-3, 6.6e-3 in 1500 cases)
LIMITS = {"ln": 5.4e-3, "step": 1.0e-2, "rows": 1.0e-2}


class Bench:
    def __init__(self, mesh, tp, seed):
        import ttnn

        from models.demos.blackhole.nc95.tt.fused import l1_fill, ln, resid
        from models.demos.blackhole.nc95.tt.fused.resid import rust

        self.ttnn, self.mesh, self.tp, self.ln, self.resid, self.rust, self.l1_fill = ttnn, mesh, tp, ln, resid, rust, l1_fill
        self.g, self.fills, self.start = torch.Generator(), 0, seed
        self.records = None

    def seed(self, what):
        """The numbers of a case don't depend on the cases before it, as the recorded results have to fit any choice of them"""
        self.g.manual_seed(zlib.crc32(f"{self.start} {what}".encode()))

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

    def programs(self):
        """(built here, kept by ttnn)"""
        return self.rust.PROGRAMS.stats["built"], self.mesh.num_program_cache_entries()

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
        b.seed(f"ln {width}")
        g = b.g
        self.w, self.bias = torch.rand(width, generator=g) + 0.5, torch.randn(width, generator=g) * 0.1
        self.wr, self.br = b.resid.replicate_rows(self.w, b.mesh), b.resid.replicate_rows(self.bias, b.mesh)
        self.label, self.weights = f"ln {width}{' shard' if shard else ''}", [self.w, self.bias]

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

    def call(self, dev):
        r = self.b.ln.run(dev[0], self.wr, self.br, EPS, shard=self.config())
        return list(r) if self.shard else [r]

    def reference(self, xs):
        x = xs[0].double()
        mu = x.mean(-1, keepdim=True)
        y = (x - mu) / torch.sqrt(((x - mu) ** 2).mean(-1, keepdim=True) + EPS) * self.w.double() + self.bias.double()
        return [y] * (2 if self.shard else 1)


class Step:
    """the residual program of a step"""

    name = "step"
    # streams or parts of the one stream, parts of y (0: none), reads; m: these parts are row-major, as their producers make them: in ar_rows.pages those of y and a fold's, a page for each row the latents'; e: with extra, in the latents' form; z, a: with one; keep; shard: so many reads are written twice; d: the hidden
    FORMS = {"w1": dict(y=1, r=1), "w1pr": dict(y=2, m=True, r=1), "w2": dict(y=1, r=2), "w2pr": dict(y=2, m=True, r=2), "w2p": dict(y=2, r=2),
             "w1z": dict(y=2, m=True, z=True, r=1), "w2z": dict(y=2, m=True, z=True, r=2), "w1 shard": dict(y=2, m=True, r=1, shard=1),
             "w2 shard": dict(y=2, m=True, r=2, shard=2), "w2 one shard": dict(y=2, m=True, r=2, shard=1), "r1": dict(r=1), "r2": dict(r=2), "n1": dict(s=1, r=1), "n2": dict(s=1, r=2),
             "n1p": dict(s=2, r=1), "n1pr": dict(s=2, m=True, r=1, d=768), "n1pr shard": dict(s=2, m=True, r=1, d=768, shard=1),
             "n1pe": dict(s=2, m=True, e=True, r=1, d=768), "n1pe shard": dict(s=2, m=True, e=True, r=1, d=768, shard=1),
             "f1": dict(s=2, m=True, a=True, keep=True, r=1), "f1 gone": dict(s=2, m=True, a=True, r=1), "f2": dict(s=2, m=True, a=True, keep=True, r=2),
             "f1z": dict(s=2, m=True, a=True, z=True, keep=True, r=1)}

    def __init__(self, b, form):
        f = dict(s=0, y=0, m=False, e=False, z=False, a=False, keep=False, shard=0, d=3072) | self.FORMS[form]
        self.b, self.label, self.D, self.f = b, f"step {form}", f["d"], f
        b.seed(self.label)
        self.w = self.weights = [(1 + 0.1 * torch.randn(self.D, generator=b.g)) for _ in range(f["r"])]
        self.wr = [b.resid.replicate_rows(w, b.mesh) for w in self.w]
        self.ret, self.wrt, self.by = (0.9, 1.1, 0.7), (0.3, 0.5, 1.2), 0.5
        self.mix = ((0.2, 0.5, 0.9), (0.6, 0.1, 0.33)) if not f["s"] else ((1.0,), (0.7,))

    def data(self, rows):
        g, f = self.b.g, self.f
        size = torch.logspace(-2, 2, rows).view(1, 1, rows, 1)
        x = [torch.randn(f["s"] or 1, 1 if f["s"] else 3, rows, self.D, generator=g) * size]
        if f["y"]:
            x.append(torch.randn(f["y"], 1, rows, self.D, generator=g) * size.flip(2))
        if f["e"]:  # the CPU's part of the experts: only part 0 has numbers
            x.append(torch.cat([torch.randn(1, 1, rows, self.D, generator=g) * size.flip(2), torch.zeros(f["s"] - 1, 1, rows, self.D)]))
        return x + [torch.randn(1, 1, rows, self.D, generator=g) * size for n in ("a", "z") if f[n]]

    def lines(self, i):
        """whether input i is row-major: it has no other rows then"""
        return self.f["m"] and (i == (0 if self.f["s"] else 1) or self.f["e"] and i == 1)

    def laid(self, i, x):
        """a row-major input as its producer lays it out"""
        return to_pages(x) if self.lines(i) and (self.f["y"] or self.f["a"]) else x

    def hosts(self, xs):
        t = self.b.ttnn
        return [self.b.host(self.laid(i, x), t.float32, t.ROW_MAJOR_LAYOUT if self.lines(i) else None) for i, x in enumerate(xs)]

    def dev(self, xs, planted=False):
        t = self.b.ttnn
        if planted and self.f["e"]:  # the pages behind the rows of extra's part 0
            xs = [xs[0], xs[1].clone(), *xs[2:]]
            xs[1][1:] = torch.tensor(RUBBISH)[torch.arange(xs[1][1:].numel()) % len(RUBBISH)].reshape(xs[1][1:].shape)
        return [t.to_device(self.b.host(self.laid(i, x), t.float32, t.ROW_MAJOR_LAYOUT), self.b.mesh, memory_config=t.DRAM_MEMORY_CONFIG) if self.lines(i)
                else self.b.rows_dev(x, t.float32, planted) for i, x in enumerate(xs)]

    def config(self):
        t = self.b.ttnn
        per, cards = self.D // 32 // 8, [t.CoreCoord(x, 0) for x in range(8)]
        spec = t.ShardSpec(t.CoreRangeSet([t.CoreRange(cards[0], cards[-1])]), [32, 32 * per], t.ShardOrientation.ROW_MAJOR)
        return t.MemoryConfig(t.TensorMemoryLayout.WIDTH_SHARDED, t.BufferType.L1, spec)

    def call(self, dev):
        resid, f, rest = self.b.resid, self.f, list(dev[1:])
        s, kw = dev[0], {}
        if f["e"]:
            kw = dict(extra=rest.pop(0))
        if f["y"]:
            kw = dict(y=rest.pop(0), ret=self.ret, wr=self.wrt)
        if f["a"]:
            kw = dict(add=rest.pop(0), keep=f["keep"])
        if f["z"]:
            z = rest.pop(0)
            if f["y"]:
                kw["y"] = resid.ZParts(kw["y"], z, self.by)
            else:
                s = resid.ZParts(s, z, self.by)
        new, outs_ = resid.run(s, reads=list(zip(self.mix, self.wr)), shards=[self.config()] * f["shard"], **kw)
        return ([new] if new is not None else []) + [t for o in outs_ for t in (o if isinstance(o, tuple) else (o,))]

    def former(self, dev):
        """what the model did before `extra`"""
        s = self.b.ttnn.add(dev[0], dev[1])
        outs_ = self.b.resid.run(s, reads=list(zip(self.mix, self.wr)), shards=[self.config()] * self.f["shard"])[1]
        self.b.ttnn.deallocate(s)
        return [t for o in outs_ for t in (o if isinstance(o, tuple) else (o,))]

    def reference(self, xs):
        f, xs, out = self.f, [x.double() for x in xs], []
        s, rest = xs[0], xs[1:]
        if f["e"]:
            s = s + rest.pop(0)
        three = lambda f: torch.tensor(f, dtype=torch.float64).view(1, -1, 1, 1)  # noqa: E731
        y = rest.pop(0) if f["y"] else None
        a = rest.pop(0) if f["a"] else None
        z = rest.pop(0) * self.by if f["z"] else 0.0
        if y is not None:
            s = s * three(self.ret) + (y + z).sum(0, keepdim=True) * three(self.wrt)
            out.append(s)
        elif f["s"]:
            s = (s + z).sum(0, keepdim=True)
            if a is not None:
                s = s + a
                out += [s] if f["keep"] else []
        for i, (m, w) in enumerate(zip(self.mix, self.w)):
            x = (s * three(m)).sum(1, keepdim=True)
            out += [x / torch.sqrt((x**2).mean(-1, keepdim=True) + 1e-5) * w.double()] * (2 if i < f["shard"] else 1)
        return out


class Rows:
    """the residual program's prompt form: --prompt-rows, on as many cores as --cores says, so that some have more row tiles than others"""

    name = "rows"
    FORMS = {"w0": (3, 2, 0), "w1": (3, 2, 1), "w2": (3, 2, 2), "w1 one part": (3, 1, 1), "w2 one part": (3, 1, 2), "r1": (3, 0, 1),
             "r2": (3, 0, 2), "1 stream r1": (1, 0, 1), "1 stream r2": (1, 0, 2)}  # streams, parts of y (0: no write), reads

    def __init__(self, b, form, cores):
        self.b, self.cores, (self.ns, self.parts, self.reads) = b, cores, self.FORMS[form]
        b.seed(f"rows {form}")
        self.w = self.weights = [(1 + 0.1 * torch.randn(3072, generator=b.g)).bfloat16().float() for _ in range(self.reads)]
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

    def call(self, dev):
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


def outs(b, case, dev, dirty=False, call=None):
    if dirty:
        b.dirty()
    ts = (call or case.call)(dev)
    r = [b.read(t) for t in ts]
    for t in ts:
        b.ttnn.deallocate(t)
    return r


def judge(got, rows, reference, limit, recorded):
    """(what is wrong, by output and card; the largest error). recorded(live): whether these are the recorded bits of one card's outputs"""
    bad, worst = {}, 0.0
    for o, (cards, y) in enumerate(zip(got, reference)):
        for card, x in enumerate(cards):
            e = float((x[..., :rows, :].double() - y).abs().max() / y.abs().max())
            worst = max(worst, e) if e == e else e
            if not e <= limit:
                bad[f"output {o}, card {card}: error"] = e
            if n := int((bits(x[..., rows:, :].contiguous()) != 0).sum()):
                bad[f"output {o}, card {card}: padding not 0"] = n
    for card in range(len(got[0])):
        if not recorded([cards[card][..., :rows, :].contiguous() for cards in got]):
            bad[f"card {card}: other bits than recorded"] = True
    return bad, worst


def one(b, case, rows, keep):
    b.seed(f"{case.label.split(' shard')[0] if case.name == 'ln' else case.label} {rows}")
    xs = case.data(rows)
    dev = case.dev(xs)
    got, reference = outs(b, case, dev), case.reference(xs)
    recorded_ = lambda live: b.records.same(f"{case.label}, {rows} rows, seed {b.start}", [*xs, *case.weights], live)  # noqa: E731
    bad, worst = judge(got, rows, reference, LIMITS[case.name], recorded_)
    r = {"case": case.label, "rows": rows, "bad": bad, "error": worst}
    same = lambda what, other: r["bad"].update({f"{what}, output {o}, card {c}": n for o, (p, q) in enumerate(zip(got, other))  # noqa: E731
                                                for c, (x, y) in enumerate(zip(p, q)) if (n := different(x, y))})
    for _ in range(2):
        same("again", outs(b, case, dev))
    same("poison", outs(b, case, case.dev(xs, planted=True), dirty=True))
    if case.name == "step" and case.f["e"]:
        same("former", outs(b, case, dev, call=case.former))
        for i, v in enumerate((0.0, -0.0)):  # nothing was missed; a part 0 of zeros of either sign
            zero = [torch.full_like(xs[0], v) if i else xs[0], torch.zeros_like(xs[1])]
            dz = case.dev(zero)
            for o, (p, q) in enumerate(zip(outs(b, case, dz), outs(b, case, dz, call=case.former))):
                for c, (x, y) in enumerate(zip(p, q)):
                    if n := different(x, y):
                        r["bad"][f"former, extra 0, output {o}, card {c}"] = n
    if case.name == "rows":  # the last rows of a chunk that is longer than its text: what they have doesn't reach the others
        spoilt, k = [x.clone() for x in xs], max(1, rows - 5)
        for x in spoilt:
            x[:, :, k:] = torch.tensor(RUBBISH)[torch.arange(x[:, :, k:].numel()) % len(RUBBISH)].reshape(x[:, :, k:].shape)
        other = outs(b, case, case.dev(spoilt))
        for o, (p, q) in enumerate(zip(got, other)):
            for card, (x, y) in enumerate(zip(p, q)):
                if n := different(x[..., :k, :].contiguous(), y[..., :k, :].contiguous()):
                    r["bad"][f"rubbish in the last rows, output {o}, card {card}"] = n
        if all(torch.isfinite(x).all() for t in other for x in t):
            r["bad"]["rubbish in the last rows"] = "did nothing"
    if len(got) > 1 and case.name == "ln" and different(got[0][0], got[1][0]):
        r["bad"]["the shard isn't the output"] = True
    keep.append((got, rows, reference, LIMITS[case.name], recorded_))
    r["ok"] = not r["bad"]
    return r


def trace(b, case, rows):
    t, r = b.ttnn, {"case": case.label, "rows": rows, "part": "trace", "bad": {}}
    b.seed(f"trace {case.label} {rows}")
    steps, got = [case.data(rows) for _ in range(3)], {}
    for traced in (False, True):
        dev = case.dev(steps[0])
        first = [case.call(dev) for _ in range(2)]
        runs, n, tid = [], b.mesh.num_program_cache_entries(), None
        if traced:
            tid = t.begin_trace_capture(b.mesh, cq_id=0)
            o = [case.call(dev) for _ in range(2)]
            t.end_trace_capture(b.mesh, tid, cq_id=0)
        for xs in steps[1:]:
            for h, d in zip(case.hosts(xs), dev):
                t.copy_host_to_device_tensor(h, d)
            if traced:
                t.execute_trace(b.mesh, tid, cq_id=0, blocking=True)
            else:
                o = [case.call(dev) for _ in range(2)]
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


def programs(b, case, counts, before):
    """The number of rows is an argument. (Two forms may share a program of ttnn's cache, so there it can be fewer; the fill's own program is one more for the first case.)"""
    built, kept = (n - m for n, m in zip(b.programs(), before))
    want, more = len({b.rust.fours(n) for n in counts}), 1
    ok = built == want
    if case.name == "step" and case.f["e"]:  # one program with and without extra, so none is built if the form without it came before; ttnn.add in `former` has at most one for each row count
        ok, more = built in (0, want), 1 + len(set(counts))
    ok = ok and kept <= want + more
    return {"case": case.label, "part": "programs", "row counts": len(set(counts)), "built": built, "kept": kept, "bad": {} if ok else {"programs": want}, "ok": ok}


def controls(keep):
    """each has to be noticed"""
    got, rows, *rest = keep[0]
    r = {"part": "controls", "bad": {}}
    for name, row in (("a live number", rows - 1), ("padding", rows)):
        if row >= got[0][0].shape[-2]:
            continue  # no padding with whole tiles
        wrong = [[x.clone() for x in o] for o in got]
        bits(wrong[0][0])[0, 0, row, 5] ^= 1
        if not judge(wrong, rows, *rest)[0]:
            r["bad"][name] = "not noticed"
    r["ok"] = not r["bad"]
    return r


def cases(b, a):
    for k in a.kernels:
        if k == "ln":
            for w in a.widths:
                for shard in ((False, True) if w == 3072 else (False,)):
                    yield Ln(b, w, shard)
        if k == "step":
            for form in a.step_forms:
                yield Step(b, form)
        if k == "rows":
            for form in a.forms:
                yield Rows(b, form, a.cores)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", nargs="*", default=["ln"], choices=["ln", "step", "rows"])
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 2, 3, 4, 5, 6, 8, 9, 12, 13, 16])
    ap.add_argument("--prompt-rows", type=int, nargs="*", default=[64, 59], help="for rows; 59: the last tile has 5 rows of padding")
    ap.add_argument("--cores", type=int, help="for rows: at most so many (default: all)")
    ap.add_argument("--forms", nargs="*", default=list(Rows.FORMS), choices=list(Rows.FORMS))
    ap.add_argument("--step-forms", nargs="*", default=list(Step.FORMS), choices=list(Step.FORMS))
    ap.add_argument("--widths", type=int, nargs="*", default=[3072, 128])
    ap.add_argument("--tp", type=int, default=1, choices=[1, 2])
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--expect-diff", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    recorded.arguments(ap)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.tp == 2:
        R.set_tp(2)
    mesh = R.open_mesh(a.tp, trace_region_size=(16 << 20) if a.trace else 0)
    res, keep = {"args": vars(a), "load": os.getloadavg(), "cases": []}, []
    try:
        b = Bench(mesh, a.tp, a.seed)
        b.records = recorded.Records("norm", a.record, a.unrecorded)
        for case in cases(b, a):
            counts = a.prompt_rows if case.name == "rows" else a.rows
            before = b.programs()
            for rows in counts:
                t0 = time.time()
                r = one(b, case, rows, keep)
                if a.expect_diff:
                    r["ok"] = any("other bits than recorded" in k for k in r["bad"]) and not any("padding" in k or "again" in k or "poison" in k for k in r["bad"])
                res["cases"].append(r | {"s": round(time.time() - t0, 1)})
                print(json.dumps(res["cases"][-1]), flush=True)
            if case.name != "rows":
                res["cases"].append(programs(b, case, counts, before))
                print(json.dumps(res["cases"][-1]), flush=True)
            if a.trace:
                res["cases"].append(trace(b, case, counts[-1]))
                print(json.dumps(res["cases"][-1]), flush=True)
        if not a.expect_diff and not a.record and not a.unrecorded:
            res["cases"].append(controls(keep))
            print(json.dumps(res["cases"][-1]), flush=True)
        b.records.close()
    finally:
        R.close_mesh(mesh)
    res["n"], res["ok"] = len(res["cases"]), all(c["ok"] for c in res["cases"])
    json.dump(res, open(a.out, "w"), indent=1)
    print("RESULT", "ALL OK" if res["ok"] else "FAIL", res["n"], "cases", flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
