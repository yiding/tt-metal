# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A program that the Rust library keeps (ttnn_rust.kept) is changed in place for the next call if nobody else has it. Is a launch that is still
queued, or in a recording, then as it was when it was made? On the simulator or a card, with moe_grouped's dispatch and its kernel `count` alone:

  twice     launches of the same kept program directly after each other, with other addresses and sizes each, nothing read or waited for in
            between: the pages are those of the same launches with a wait after each
  recorded  the same launches in a recording; then others from Python; then the recording is replayed over rubbish, twice, with other ids
  dispatch  count, expert and map for several sizes, nothing read in between, then recorded and replayed (moe_grouped_rust_check's `traced`)

Each launch is spoiled as soon as it has returned: rubbish in all common arguments of the Python object, which is more than `renew` does. (A program
for both cards at once: as soon as ttnn has its copy.) So a launch that looks at the object later has rubbish addresses.
  --control changes the program before the second launch of `twice`: that has to be noticed
  --tool X  another check of this folder with all its arguments (last on the line), each launch of a kept program spoiled as above: its own judgement
            has to be the same. So every caller of `kept` can be tried: route_rust_check, gdp_rust_check, norm_rust_check, rs_xidx_check, ...

At the end how many calls of `renew` gave the same object again and how many a copy: with a library that changes in place, no copy may be left,
or a caller holds a program longer than its launch (--in-place).

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_RUST_TOOLCHAIN=DIR PYTHONPATH=$PWD:DIR/python QWEN38_TP=1 \\
        python models/demos/blackhole/nc95/tools/rust_kept_check.py --out x.json
"""

import argparse
import json
import sys

from models.demos.blackhole.nc95.tools import rust_words
from models.demos.blackhole.nc95.tools.capture import capture

RUBBISH = 0x5A5A5A40


class Watch:
    """Counts what the kept programs give, and spoils each as soon as its launch has returned, or as soon as ttnn has copied it into the program
    of both cards. install() before the first program"""

    def __init__(self):
        self.given = []  # the Kept objects whose program is not launched yet. Not the programs: with a reference more the library would have to copy
        self.n = {"built": 0, "same object": 0, "copies": 0, "launches spoiled": 0}

    def spoil(self, which):
        mine, self.given = [k for k in self.given if which(k)], [k for k in self.given if not which(k)]
        for k in mine:
            part = 0
            while 3 * part < len(k.program.kernels) and rust_words.is_rust(k.program, 3 * part):
                rust_words.set_common(k.program, part, [RUBBISH] * len(rust_words.common_of(k.program, 3 * part)))
                part += 1
        self.n["launches spoiled"] += len(mine)

    def install(self, ttnn, kept):
        """kept: the library's class Kept"""
        init, launch, me = kept.__init__, ttnn.generic_op, self

        def __init__(self, *a, **kw):
            init(self, *a, **kw)
            me.n["built"] += 1
            me.given.append(self)

        def counted(real):
            def call(self, *a, **kw):
                before = id(self.program)
                program = real(self, *a, **kw)
                me.n["same object" if id(program) == before else "copies"] += 1
                me.given = [k for k in me.given if k is not self] + [self]
                return program

            return call

        def generic_op(tensors, descriptor, *a, **kw):
            out = launch(tensors, descriptor, *a, **kw)
            me.spoil(lambda k: k.program is descriptor)
            return out

        class Mesh(ttnn.MeshProgramDescriptor):
            def __setitem__(self, at, program):
                super().__setitem__(at, program)
                if rust_words.is_rust(program, 0):  # it can be a copy already, with a transfer's kernels added
                    me.spoil(lambda k: True)

        kept.__init__, kept.renew, kept.shared = __init__, counted(kept.renew), counted(kept.shared)
        ttnn.generic_op, ttnn.MeshProgramDescriptor = generic_op, Mesh


def counts(b, G, forms):
    """[(tensors, sizes)] for launches of count: other ids, addresses and sizes each"""
    t, F, rust, out = b.ttnn, G.F, b.rust, []
    make = lambda pages, words, dtype: F.allocate((1, 1, pages, words), dtype, t.ROW_MAJOR_LAYOUT, b.mesh)  # noqa: E731
    for rows in forms:
        geo = b.geometry(rows, rows - 5)
        ids = b.ids(G.check.routes("mixed", rows, b.rng), geo.tokens, True)
        out.append((dict(ids=ids, hist=make(geo.cores, rust.EXPERTS, t.uint32), lists=make(geo.cores, rust.LIST, t.uint16)),
                    dict(chunks=geo.cores, chunk=geo.chunk, rows=geo.rows, real=geo.tokens)))
    return out


def count(b, G, call, other=False):
    tensors, sizes = call
    sizes = {**sizes, "real": sizes["real"] - 7} if other else sizes
    sizes = {**sizes, "front": 0, "entry": 0}  # both only count with an expert cache's table
    G.F.run([*tensors.values()], b.rust.program("count", {**tensors, "table": None}, dict(BYTES=4, CACHE=0), sizes, b.rust.grid(b.mesh), b.mesh))


def pages(b, calls):
    return [[b.read(c[0][n]) for n in ("hist", "lists")] for c in calls]


def rubbish(b, calls):
    """in the outputs, so that a launch that does nothing is noticed"""
    import torch

    t = b.ttnn
    for tensors, _ in calls:
        for n in ("hist", "lists"):
            x = tensors[n]
            t.copy_host_to_device_tensor(t.from_torch(torch.full(tuple(x.shape), 0x5A5A, dtype=torch.int32), dtype=x.dtype, layout=t.ROW_MAJOR_LAYOUT), x)


def differ(got, want):
    """words that differ, for each call"""
    return [int(sum((x != y).sum() for x, y in zip(g, w))) for g, w in zip(got, want)]


def one_by_one(b, G, calls):
    """the pages with a wait after each launch"""
    rubbish(b, calls)
    for c in calls:
        count(b, G, c)
        b.ttnn.synchronize_device(b.mesh)
    return pages(b, calls)


def twice(b, G, forms, control):
    calls = counts(b, G, forms)
    want = one_by_one(b, G, calls)
    rubbish(b, calls)
    for i, c in enumerate(calls):
        count(b, G, c, other=control and i == 1)
    bad = differ(pages(b, calls), want)
    b.free([x for c in calls for x in c[0].values()])
    return {"forms": forms, "other words": bad, "ok": [n > 0 for n in bad] == [control and i == 1 for i in range(len(bad))]}


def recorded(b, G, forms):
    t, calls, more = b.ttnn, counts(b, G, forms), counts(b, G, forms[:1])
    one_by_one(b, G, calls)
    n = b.mesh.num_program_cache_entries()
    with capture(b.mesh) as tid:
        for c in calls:
            count(b, G, c)
    bad = []
    for _ in range(2):
        for tensors, sizes in calls:
            ids = G.check.routes("mixed", sizes["rows"], b.rng)
            t.copy_host_to_device_tensor(b.ids(ids, sizes["real"], True, host=True), tensors["ids"])
        want = one_by_one(b, G, calls)  # from Python, so the kept program changes; and once more for tensors that the recording doesn't have
        one_by_one(b, G, more)
        rubbish(b, calls)
        t.execute_trace(b.mesh, tid, cq_id=0, blocking=True)
        bad += differ(pages(b, calls), want)
    t.release_trace(b.mesh, tid)
    b.free([x for c in calls + more for x in c[0].values()])
    new = b.mesh.num_program_cache_entries() - n
    return {"forms": forms, "other words": bad, "new programs": new, "ok": not any(bad) and not new}


def dispatches(b, G, sizes):
    """as the model has them: several sizes, no read in between"""
    calls = []
    for rows in sizes:
        geo = b.geometry(rows, rows - 5)
        ids = G.check.routes("mixed", rows, b.rng)
        calls.append((geo, ids, b.ids(ids, geo.tokens, True)))
    outs = [b.dispatch(x, geo) for geo, _, x in calls]
    bad = [G.check.judge([b.read(y) for y in out], G.check.model(ids, geo, b.limit, b.rust.JOBS_PAGE)) for (geo, ids, _), out in zip(calls, outs)]
    b.free([*(x for _, _, x in calls), *(y for out in outs for y in out)])
    return {"sizes": sizes, "bad": bad, "ok": not any(bad)}


def other_tool(name, args):
    """0 if the check's own judgement is good though each launch was spoiled, and nobody held a program"""
    import os
    import runpy

    import ttnn

    from models.demos.blackhole.nc95.tt.fused import small_rust

    watch = Watch()
    watch.install(ttnn, small_rust.helper().safe_program.Kept)
    tool = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{name}.py")
    sys.argv, code = [tool, *args], 0
    try:
        runpy.run_path(tool, run_name="__main__")
    except SystemExit as e:
        code = e.code
    ok = not code and watch.n["launches spoiled"] > 0 and not watch.n["copies"]
    print("KEPT", "OK" if ok else "FAIL", name, "its exit", code, json.dumps(watch.n), flush=True)
    return 0 if ok else 1


def main():
    if sys.argv[1:2] == ["--tool"]:
        return other_tool(sys.argv[2], sys.argv[3:])
    ap = argparse.ArgumentParser()
    ap.add_argument("--forms", type=int, nargs="*", default=[256, 64, 128, 256, 32], help="rows of each launch of count")
    ap.add_argument("--sizes", type=int, nargs="*", default=[256, 64, 128])
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--in-place", action="store_true", help="the library changes programs in place: a copy is an error")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from types import SimpleNamespace

    import ttnn

    from models.demos.blackhole.nc95.tools import moe_grouped_rust_check as check
    from models.demos.blackhole.nc95.tt import fused as F
    from models.demos.blackhole.nc95.tt import runtime as R

    mesh = R.open_mesh(1, trace_region_size=32 << 20)
    res, watch = {"args": vars(a), "ok": False}, Watch()
    try:
        G, b = SimpleNamespace(F=F, check=check), check.Bench(mesh, a.seed)
        watch.install(ttnn, b.rust.helper().safe_program.Kept)
        parts = {"twice": lambda: twice(b, G, a.forms, a.control)}
        if not a.control:
            parts |= {"recorded": lambda: recorded(b, G, a.forms), "dispatch": lambda: dispatches(b, G, a.sizes),
                      "dispatch recorded": lambda: check.traced(b, a.sizes, "mixed", False)}
        for name, part in parts.items():
            res[name] = part()
            print("PART", name, json.dumps(res[name]), json.dumps(watch.n), flush=True)
        res["kept"] = watch.n
        res["ok"] = all(res[p]["ok"] for p in parts) and watch.n["launches spoiled"] > 0 and not (a.in_place and watch.n["copies"])
    finally:
        R.close_mesh(mesh)
        json.dump(res, open(a.out, "w"), indent=1)
    print("OK" if res["ok"] else "FAIL", json.dumps(watch.n), flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
