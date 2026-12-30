# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Rows that nobody reads: rubbish there before the kernels write them, and proof that they hold what they should after each call. For
tools/pad_poison_gate.py in the whole model and for the kernels' own checks. The gate's other fills are before a pass or a step, and the
programs in between write over them, so these places never had its numbers when their kernel ran:

  sorted   moe_grouped's sorted rows in DRAM behind the last expert's: 0 after the call
  tokens   the same for its sorted tokens: "none"
  buffers  experts_idx's circular buffers, rows from LIVE on: 0 in `weights`, `ranked`, `partial`, `out` and in the other cores' partial sums

A short prompt pass (tt/short_pass.py) has a fourth place, which this tool looks at from the host:

  host     the missed experts' rows that the CPU writes: 0 outside the pass's new rows and on all cards but the first one

Before: all of `sorted`, `tokens` and the L1 from the buffers' start on get the number `value`. After: programs of this tool look at every number
of these rows and count (rows_count.rs in DRAM, buffers_count.cpp in L1, which nothing has written since). What they count adds up
in a tensor, also when a recording is replayed; `counts` reads it. For `host`: the buffer on the cards gets `value` before the CPU's rows are written and is read back after it,
and the host's buffers for what the CPU reads get rubbish before each read. No recording has a short pass.

read: planted reads of some places, which spoil a real row if the number there isn't finite. The kernels write the rows, so they find nothing.
leak: a planted read of one place, whose rows do hold rubbish: this has to be noticed, by the result and by the count.
Nothing of it is in tt/, so no served program can have it: for DRAM they are programs of this tool, and for the buffers, which are only there while
the program runs, a changed copy of experts_idx.rs, made here from the served file, in a folder of its own outside the repository.

`install` has to come before the model's open: all of this is in the recordings, too."""

from __future__ import annotations

import hashlib
import os
import struct
import tempfile

KERNELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
L1_BYTES = 640 << 10  # more than all buffers of experts_idx (checked at each program that is built)
PLACES = ("sorted", "tokens", "buffers")
BUFFERS = ("weights", "ranked", "partial", "partials", "out")  # those of experts_idx with rows that nobody reads
CORES, NUMBERS = 110, 16  # `counts` has a page of NUMBERS for each core and place: launches, then for each buffer numbers seen, wrong ones, and numbers of the rows before that aren't 0


def word(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def experts_source(served: str, unfilled: bool) -> str:
    """A copy of the served kernel with a planted read: if row 31 of `out` isn't finite, the result's last row is row 0. A wrong row, but a finite one, as no server opens with NaN there.
    With one row there is no other to take, and nothing is read. unfilled: the rows from LIVE on keep what L1 had. The path of the copy"""
    text = open(served).read()

    def change(old, new, n):
        nonlocal text
        if text.count(old) != n:
            raise RuntimeError(f"experts_idx.rs has {text.count(old)} times, not {n}: {old}")
        text = text.replace(old, new)

    change("dm.writes(|w| for row in 0..ROWS {", "let found = ROWS > 1 && !from.view(dm, 0).get(31, 0).value().is_finite();\n        dm.writes(|w| for row in 0..ROWS { let of = if found && row == ROWS - 1 { 0 } else { row };", 2)
    change("w.segment(from, (0, row),", "w.segment(from, (0, of),", 3)
    if unfilled:
        change("const FILLED: u32 = 32;", "const FILLED: u32 = LIVE;", 1)
    change('#[path = "../../kernels/', f'#[path = "{os.path.abspath(os.path.join(os.path.dirname(served), "../../kernels"))}/', 1)  # the copy is elsewhere
    folder = os.path.join(tempfile.gettempdir(), f"nc95-unused-rows-{os.getuid()}", hashlib.sha256(text.encode()).hexdigest()[:16])
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "experts_idx.rs")
    with tempfile.NamedTemporaryFile("w", dir=folder, delete=False) as f:
        f.write(text)
    os.replace(f.name, path)
    return path


def places_of(cbs, wanted) -> dict:
    """{name: (offset, tiles)} of circular buffers in L1, from the first one's start. All on the same cores, so tt-metal puts one behind the other, at multiples
    of 64. cbs: [(buffer index, bytes, cores)] in the program's order; wanted: {name: index}"""
    at, out, names = 0, {}, {i: n for n, i in wanted.items()}
    for index, size, cores in cbs:
        if cores != cbs[0][2]:
            raise RuntimeError("experts_idx's buffers aren't all on the same cores")
        if index in names:
            out[names[index]] = (at, size // 4096)
        at += -(-size // 64) * 64
    if set(out) != set(wanted):
        raise RuntimeError(f"experts_idx has no buffers {set(wanted) - set(out)}")
    return out


def outside(cards, first: int, stop: int) -> tuple:
    """(numbers, those that aren't 0) of the host's rows on the cards ([rows, columns] of each) where a pass with new rows first..stop has none"""
    rest = [x[a:b] for i, x in enumerate(cards) for a, b in ([(0, first), (stop, len(x))] if i == 0 else [(0, len(x))])]
    return sum(x.numel() for x in rest), sum(int((x != 0).sum()) for x in rest)  # NaN != 0


def wrong(counts, leak=None) -> list:
    """What `UnusedRows.counts` gave, judged: every place looked at and right; the leaked one looked at and with rubbish. [] if so"""
    bad = [f"{p}: never looked at" for p in (*PLACES, "host") if not counts.get(p, {}).get("launches")]
    for p, c in counts.items():
        for name, (seen, off, before) in c["numbers"].items():
            if not seen or p == "buffers" and not before:
                bad.append(f"{p} {name}: nothing seen")
            if off and p != leak:
                bad.append(f"{p} {name}: {off} of {seen} numbers are wrong")
        if p == leak and not any(off for _, off, _ in c["numbers"].values()):
            bad.append(f"{p}: the rubbish isn't noticed")
    return bad


class UnusedRows:
    def __init__(self, value: float | None, read=(), leak: str | None = None):
        """value: the rubbish, None for none (then `leak` has none to find, unless the caller puts it into L1)"""
        assert leak in (None, *PLACES, "host") and set(read) <= set(PLACES), (read, leak)
        self.value, self.read, self.leak = value, tuple(read), leak
        self.stats, self.undo = {"sorted fills": 0, "token fills": 0, "leaks": 0, "buffer fills": 0, "host fills": 0, "largest buffers": 0}, []
        self.short = {"launches": 0, "numbers": {"all": [0, 0, 0]}}  # `host`, as in `counts`
        self.tensor, self.buffers = None, {}  # buffers: {rows of a call: (the cores of its parts, places_of)}

    # ---------------------------------------------------------------- this tool's programs

    def launch(self, name, tensors, constants, shared, cores):
        from models.demos.blackhole.nc95.tt import fused as F
        from models.demos.blackhole.nc95.tt.fused.rust_toolchain import helper, kernel_of

        rust = helper()
        k = kernel_of(rust, os.path.join(KERNELS, f"{name}.rs"), **constants)
        args = [(c, k.Args(core=i) if "core" in k.KERNEL["args"] else k.Args()) for i, c in enumerate(cores)]
        F.run([*tensors.values()] * (2 if len(tensors) == 1 else 1), rust.fused([k.part(tensors, args, shared=k.Shared(**shared))], {}))

    def fill(self, x, what, first=0):
        """x: sorted rows (fp32) or sorted tokens (uint32), from page `first` on"""
        from models.demos.blackhole.nc95.tt.fused.moe_grouped import rust

        cores = rust.grid(x.device())
        self.launch("rows_fill", dict(to=x), dict(WORD=word(self.value), TOKENS=int(what == "token fills")), dict(cores=len(cores), first=first, pages=int(x.shape[-2])), cores)
        self.stats[what] += 1

    def planted(self, place, out_sorted, d, out):
        self.launch("rows_leak", dict(sorted=out_sorted, tokens=d.sorted_tokens, out=out), dict(TOKENS=int(place == "tokens")),
                    dict(page=d.geo.cap_rows - 1, tokens=d.geo.cap_tiles - 1, row=d.geo.tokens - 1), [(0, 0)])
        self.stats["leaks"] += 1

    def counted(self, mesh):
        """the tensor in which the counts add up"""
        if self.tensor is None:
            import torch

            import ttnn

            self.tensor = ttnn.from_torch(torch.zeros(1, 1, len(PLACES) * CORES, NUMBERS, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                          memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        return self.tensor

    def count_rows(self, place, x, d):
        from models.demos.blackhole.nc95.tt.fused.moe_grouped import rust

        cores, g = rust.grid(x.device()), d.geo
        assert len(cores) <= CORES
        self.launch("rows_count", dict(of=x, jobs=d.schedule, counts=self.counted(x.device())), dict(TOKENS=int(place == "tokens")),
                    dict(cores=len(cores), columns=g.columns, capacity=g.cap_tiles, first=PLACES.index(place) * CORES), cores)

    def count_buffers(self, mesh, rows):
        import ttnn

        from models.demos.blackhole.nc95.tt import fused as F
        from models.demos.blackhole.nc95.tt.fused import experts_idx as XI

        cores, at = self.buffers[rows]
        counts, live = self.counted(mesh), -(-rows // 4) * 4
        args = []
        for i, c in enumerate(cores):  # the first quarter's cores own the result, the others send them their partial sums (rust.core_args)
            mine = ("weights", "ranked", "partials", "out") if i < XI.rust.LT else ("weights", "ranked", "partial")
            args.append((ttnn.CoreCoord(int(c.x), int(c.y)), [counts.buffer_address(), PLACES.index("buffers") * CORES + i, live, *(x for b in BUFFERS for x in (at[b] if b in mine else (0, 0)))]))
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _ in args])
        k = F.reader(os.path.join(KERNELS, "buffers_count.cpp"), crs, F.accessor_args(counts), args)
        F.run([counts, counts], F.program([k], [F.cb(0, ttnn.uint32, 4096, L1_BYTES // 4096, crs), F.cb(1, ttnn.uint32, 4 * NUMBERS, 1, crs)]))

    def counts(self) -> dict:
        """{place: launches on all cards, and for each buffer (numbers seen, wrong ones, numbers in the rows before that aren't 0)}"""
        host = {"host": self.short} if self.short["launches"] else {}
        if self.tensor is None:
            return host
        import torch

        import ttnn

        x = sum((ttnn.to_torch(t).to(torch.int64) & 0xFFFFFFFF).view(len(PLACES), CORES, NUMBERS) for t in ttnn.get_device_tensors(self.tensor))
        return {p: {"launches": int(x[i, 0, 0]), "numbers": {b: [int(v) for v in x[i, :, 1 + 3 * j : 4 + 3 * j].sum(0)] for j, b in enumerate(BUFFERS if p == "buffers" else ("all",))}}
                for i, p in enumerate(PLACES)} | host

    # ---------------------------------------------------------------- around the model's

    def patch(self, module, name, new):
        self.undo.append((module, name, getattr(module, name)))
        setattr(module, name, new)

    def install(self):
        import torch

        import ttnn

        from models.demos.blackhole.nc95.tt import short_pass as SP
        from models.demos.blackhole.nc95.tt.fused import experts_idx as XI, l1_fill, line_gather as LG, moe_grouped as MG

        gemm, combine, run, program, gather, launch = MG.gemm, MG.combine, XI.run, XI.rust.program, XI.rust.gather, LG.launch
        dispatched = MG.rust.program

        def dispatched_(name, tensors, *a, **kw):
            if name == "map" and self.value is not None:
                self.fill(tensors["sorted"], "token fills")
            return dispatched(name, tensors, *a, **kw)

        def gemm_(lat, d, rl, w1, w2, out_sorted, **kw):
            if self.value is not None:
                self.fill(out_sorted, "sorted fills")
            got = gemm(lat, d, rl, w1, w2, out_sorted, **kw)
            if self.value is not None:  # the last page again, which no expert ever has
                if self.leak == "sorted":
                    self.fill(out_sorted, "sorted fills", first=d.geo.cap_rows - 1)
                if self.leak == "tokens":
                    self.fill(d.sorted_tokens, "token fills", first=d.geo.cap_tiles - 1)
            return got

        def combine_(out_sorted, d, out, **kw):
            combine(out_sorted, d, out, **kw)
            for place in ("sorted", "tokens"):
                if place in self.read or place == self.leak:
                    self.planted(place, out_sorted, d, out)
            self.count_rows("sorted", out_sorted, d)
            self.count_rows("tokens", d.sorted_tokens, d)

        def run_(lat, *a, **kw):
            mesh, rows = lat.device(), int(lat.shape[-2])
            if self.value is not None:
                l1_fill.fill(mesh, L1_BYTES, pattern=word(self.value))
                self.stats["buffer fills"] += 1
            out = run(lat, *a, **kw)
            self.count_buffers(mesh, rows)
            return out

        def program_(tensors, cs, *a, **kw):
            d = program(tensors, cs, *a, **kw)
            self.note(tensors, cs, *self.cbs_of(d.cbs))
            return d

        pending = []  # the form with the gather: line_gather puts its program together, with the senders and for both cards

        def gather_(tensors, cs, *a, **kw):
            pending[:] = [(tensors, cs)]
            return gather(tensors, cs, *a, **kw)

        def launch_(*a, **kw):
            if not pending:  # unshard's
                return launch(*a, **kw)
            (tensors, cs), start = pending.pop(), LG.fp.run_program

            def noted(io, programs):
                for _, d in programs:  # one for each card
                    self.note(tensors, cs, *self.cbs_of(self.on(d.cbs, cs), "those of the parts"))
                return start(io, programs)

            LG.fp.run_program = noted
            try:
                return launch(*a, **kw)
            finally:
                LG.fp.run_program = start

        start, finish = SP.Layer.start, SP.Layer.finish

        def start_(layer, *a):
            f = layer.form
            if self.value is not None:
                f.ids[:], f.weights[:] = -1, self.value
                f.lat.fill_(self.value)
            start(layer, *a)

        def finish_(layer):
            f = layer.form
            if self.value is not None:
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.full(tuple(f.out.shape), self.value), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(f.out.device())), f.out)
                self.stats["host fills"] += 1
            finish(layer)
            cards = lambda: [ttnn.to_torch(x).view(f.F, f.latent) for x in ttnn.get_device_tensors(f.out)]  # noqa: E731
            if self.leak == "host":  # rubbish in the last row, on the card that should have only 0
                x = cards()
                x[-1][layer.real - 1] = 1e3
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.stack(x)[:, None], dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(f.out.device(), dim=0)), f.out)
            x = cards()
            seen, off = outside(x, layer.front, layer.real)
            off += int(not torch.equal(x[0][layer.front : layer.real], f.rows[layer.front : layer.real]))
            for i, n in enumerate((seen, off, int((x[0] != 0).sum()))):
                self.short["numbers"]["all"][i] += n
            self.short["launches"] += 1

        for m, name, new in ((SP.Layer, "start", start_), (SP.Layer, "finish", finish_), (MG, "gemm", gemm_), (MG, "combine", combine_), (MG.rust, "program", dispatched_), (XI, "run", run_), (XI.rust, "program", program_), (XI.rust, "gather", gather_), (LG, "launch", launch_)):
            self.patch(m, name, new)
        if "buffers" in self.read or self.leak == "buffers":
            self.patch(XI.rust, "SOURCE", experts_source(XI.rust.SOURCE, self.leak == "buffers"))
        return self

    @staticmethod
    def on(cbs, cs):
        """The buffers on the cores of experts_idx's parts, of a program that has senders, too. The library puts a link's buffers on all of a program's cores. They come first,
        so the others follow them on these cores (tt-metal puts a buffer behind those that it has put on its cores before)"""
        there = [(c, sum(c.core_ranges.contains(x) for x in cs)) for c in cbs]
        found = [c for c, n in there if n]
        width = [c.core_ranges.num_cores() for c in found]
        if any(n not in (0, len(cs)) for _, n in there) or width != sorted(width, reverse=True):
            raise RuntimeError("experts_idx's buffers aren't all on the cores of its parts, those on more cores first")
        return found

    def note(self, tensors, cs, cbs, wanted):
        """where this program of experts_idx has its buffers (cbs_of). It hasn't run yet"""
        size = sum(n for _, n, _ in cbs)
        self.stats["largest buffers"] = max(self.stats["largest buffers"], size)
        if size > L1_BYTES:
            raise RuntimeError(f"experts_idx has {size} bytes of buffers, unused_rows fills only {L1_BYTES}")
        self.buffers[int(tensors["latent"].shape[-2])] = cs, places_of(cbs, wanted)

    @staticmethod
    def cbs_of(cbs, cores=None):
        """the arguments of `places_of` for the buffers of a program of experts_idx. cores: that they are on the same ones is known"""
        import re

        from models.demos.blackhole.nc95.tt.fused.experts_idx import rust

        text = open(rust.SOURCE).read()
        wanted = {b: int(re.search(rf"^        {b}:\s+\w+\s*= (\d+),", text, re.M)[1]) for b in BUFFERS}
        return [(int(c.format_descriptors[0].buffer_index), int(c.total_size), cores or str(c.core_ranges)) for c in cbs], wanted

    def remove(self):
        while self.undo:
            setattr(*self.undo.pop())
