# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of moe_grouped's programs in Rust (tt/fused/moe_grouped/rust.py): the switch, the forms that take the C++
path, errors without the toolchain, the kept programs and what they are kept under, the constants that Python and the kernels
share, the rule of deal.rs, and that the check tools notice what they have to. The kernels themselves: those tools, on the
simulator or a card."""

import os
import re
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tools import moe_grouped_rust_check as check  # noqa: E402
from models.demos.blackhole.nc95.tools import moe_grouped_rust_combine as combine  # noqa: E402
from models.demos.blackhole.nc95.tools import moe_grouped_rust_gemm as product  # noqa: E402
from models.demos.blackhole.nc95.tools import moe_grouped_rust_routed as routed  # noqa: E402
from models.demos.blackhole.nc95.tools import moe_grouped_rust_time as timing  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import moe_grouped as MG  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.moe_grouped import rust  # noqa: E402

KERNELS = sorted(f for f in os.listdir(rust.KDIR) if f.endswith(".rs"))
IDS = SimpleNamespace(layout=ttnn.TILE_LAYOUT, dtype=ttnn.uint32)  # what the model's router gives


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.setattr(rust, "RAN", {n: {"rust": 0, "cpp": 0, "cpp_because": {}} for n in rust.STEPS})
    monkeypatch.delenv(rust.SWITCH, raising=False)


def test_switch(monkeypatch):
    assert rust.wanted() == () and not rust.select("dispatch", None)
    for v in ("1", "dispatch"):
        monkeypatch.setenv(rust.SWITCH, v)
        assert "dispatch" in rust.wanted() and rust.select("dispatch", None)
    assert not rust.select("dispatch", "another form")
    assert rust.RAN["dispatch"] == {"rust": 2, "cpp": 2, "cpp_because": {"another form": 1}}
    for v in ("yes", "dispatch,x", ""):
        monkeypatch.setenv(rust.SWITCH, v)
        with pytest.raises(ValueError):
            rust.wanted()


def geometry(tokens, **kw):
    return MG.geometry(tokens, **dict(local_experts=256, columns=110) | kw)


def test_forms():
    why = lambda geo, x=IDS, limit=2, words=MG.SCHED_WORDS, k=MG.TOP_K, cores=110: rust.unsupported_dispatch(x, geo, limit, words, k, cores)  # noqa: E731
    assert len(check.FORMS) == 21 and not any(why(geometry(n)) or why(geometry(n), limit=0) for n in check.FORMS)
    assert why(geometry(1024), SimpleNamespace(layout=ttnn.TILE_LAYOUT, dtype=ttnn.uint16)) is None
    ok = geometry(1024)
    for kw in (dict(limit=-1), dict(limit=5), dict(words=1024), dict(k=8), dict(cores=ok.cores - 1), dict(x=SimpleNamespace(layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.uint16)),
               dict(x=SimpleNamespace(layout=ttnn.TILE_LAYOUT, dtype=ttnn.int32)), dict(x=SimpleNamespace(layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16))):
        assert why(ok, **kw), kw
    assert why(geometry(1024, local_experts=264)) and why(geometry(1024, local_experts=512)) and why(geometry(16384)) and why(geometry(8192, columns=10))
    assert why(geometry(8192), limit=1) is None and why(geometry(8192, columns=30), limit=1) and why(geometry(8192, columns=30), limit=0) is None


def test_combine_forms():
    row = lambda **kw: SimpleNamespace(**dict(layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.float32) | kw)  # noqa: E731
    why = lambda *t, k=MG.TOP_K, latent=MG.LATENT: rust.unsupported_combine(t, k, latent)  # noqa: E731
    assert why(row(), row()) is None
    assert why(row(), row(), k=8) and why(row(), row(), latent=1024) and why(row(dtype=ttnn.bfloat16), row()) and why(row(), row(layout=ttnn.TILE_LAYOUT))


def test_gemm_forms(monkeypatch):
    from models.demos.blackhole.nc95.tt.fused import xlayout as XL

    lat = SimpleNamespace(dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    rl = SimpleNamespace(dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
    w = lambda KT, NT, KS, **kw: XL.Banked(None, XL.Layout(**dict(E=256, KT=KT, NT=NT, BW=1, KS=KS, order=0) | kw))  # noqa: E731
    w1, w2 = w(24, 128, 1), w(128, 24, 4)
    ok = dict(lat_rm=lat, routing=rl, w1=w1, w2=w2, geo=geometry(1024), sched_words=MG.SCHED_WORDS, clamp=16.0, hifi3=True)
    assert rust.unsupported_gemm(**ok) is None and all(rust.unsupported_gemm(**ok | dict(geo=geometry(n))) is None for n in check.FORMS)
    for kw in (dict(w1=w1.t), dict(w2=w(128, 24, 1)), dict(w1=w(24, 128, 1, BW=2)), dict(w2=w(128, 24, 4, order=1)), dict(lat_rm=rl), dict(routing=lat), dict(clamp=8.0), dict(hifi3=False),
               dict(sched_words=1024), dict(geo=geometry(1024, local_experts=16)), dict(geo=geometry(1024, columns=120))):
        assert rust.unsupported_gemm(**ok | kw), kw


def test_jobs_are_as_long_as_the_gemm_takes_them(monkeypatch):
    """For the Rust gemm map.rs chooses, for the C++ one the limit is RMAX, as before, whatever the size. The C++ dispatch gets one limit for all."""
    got = []
    monkeypatch.setattr(MG.F, "grid_cores", lambda mesh, n=None: [None] * (n or 110))
    monkeypatch.setattr(rust, "dispatch", lambda idx, owner, geo, limit: got.append(limit) or (1, 2, 3, 4))
    idx = SimpleNamespace(**vars(IDS), device=lambda: "mesh")
    for v in ("1", "dispatch,gemm", "dispatch", "dispatch,combine"):
        monkeypatch.setenv(rust.SWITCH, v)
        MG.dispatch(idx, None, geometry(1024))
    assert got == [0, 0, 2, 2] and MG.RMAX == 2 and rust.JOB == 3


def test_the_limit_that_map_chooses():
    assert [rust.chosen(n, 110) for n in (0, 1, 110, 111, 220, 221, 2047)] == [1, 1, 1, 2, 2, 3, 3] and rust.chosen(21, 10) == rust.JOB
    text = open(os.path.join(rust.KDIR, "map.rs")).read()
    assert "if a.limit > 0 { a.limit } else { 1 + (all > a.columns) as u32 + (all > 2 * a.columns) as u32 }" in text
    ids, owned, _ = case()
    for real, columns in ((64, 110), (64, 30), (64, 9)):  # the model of the check tool has it from another form of the rule
        geo = geometry(real, columns=columns)
        page = check.model(ids, owned, geo, 0, MG.SCHED_WORDS)["jobs"][0]
        n = int(page[:, 1].sum())
        assert (page == check.model(ids, owned, geo, rust.chosen(n, columns), MG.SCHED_WORDS)["jobs"][0]).all()


def test_no_column_has_more_jobs_than_most_jobs():
    """rust.py refuses a form by this number, so that the kernel never has more than it can deal: against deals, many of them with just as many tile rows as a limit goes up to"""
    rng = np.random.default_rng(3)
    for i in range(200):
        columns, experts, limit = int(rng.integers(1, 111)), int(rng.integers(1, 17)) * 16, int(rng.integers(0, 4))
        geo = SimpleNamespace(cap_tiles=int(rng.integers(1, 600)), columns=columns, local_experts=experts)
        n = min(int(rng.choice([columns, 2 * columns, geo.cap_tiles])), geo.cap_tiles)
        tiles = np.bincount(rng.integers(0, experts, n), minlength=experts)
        jobs = check.deal((tiles * 32).tolist(), [0] * experts, columns, limit or rust.chosen(n, columns))
        assert max(map(len, jobs)) <= rust.most_jobs(geo, limit), i


def test_the_rule_for_the_product_is_the_sum_of_the_layers():
    run = lambda rows, cpp, rs: {"rows": rows, "us": {a: {"median": x} for a, x in (("cpp", cpp), ("rust", rs), ("rust2", rs), ("cpp2", cpp + 1.0))}}  # noqa: E731
    runs = [run(256, 100.0, 104.0), run(256, 100.0, 97.0), run(32, 100.0, 102.0)]
    assert product.over(runs, [256]) == [] and product.over(runs, [256, 32]) == [[32, 100.5, 102.0]]


def test_gemm_notices():
    tokens = np.array([5, 9, check.NONE, check.NONE])  # the last row is of no expert
    cpp = np.arange(1, 4 * 768 + 1).reshape(4, 768)
    ok = cpp.copy()
    ok[2], ok[3] = 0, check.OLD
    assert not product.differences(cpp, ok, tokens, 3)
    for at, what in (((1, 767), "other bits"), ((2, 3), "rows without a token"), ((3, 0), "rows of no expert")):
        other = ok.copy()
        other[at] ^= 1
        assert product.differences(cpp, other, tokens, 3) == {what: 1}
    assert "nothing to compare" in product.differences(cpp * 0, cpp * 0, tokens, 3)
    x = product.latent(64, 1).float()
    assert torch.isfinite(x).all() and x[3::8].abs().max() > 1e30 and 100 < x[7::8].abs().max() <= 128 and x[7::8].abs().min() < 1e-36


def test_one_step_alone(monkeypatch):
    monkeypatch.setenv(rust.SWITCH, "combine")
    assert rust.wanted() == ("combine",) and rust.select("combine", None) and not rust.select("dispatch", None)
    monkeypatch.setenv(rust.SWITCH, "1")
    assert rust.wanted() == rust.STEPS


def test_combine_gives_the_kernel_the_sizes_of_its_tensors(monkeypatch):
    """and nothing of the prompt is a constant"""
    from models.demos.blackhole.nc95.tt import fused as F

    got = []
    monkeypatch.setattr(rust, "grid", lambda mesh, cores: [(0, i) for i in range(cores or 110)])
    monkeypatch.setattr(rust, "program", lambda *a, **kw: got.append(a) or "program")
    monkeypatch.setattr(F, "run", lambda io, d: got.append((io, d)))
    t = lambda pages: SimpleNamespace(shape=(1, 1, pages, 768), device=lambda: "mesh")  # noqa: E731
    sorted_, map_, rounds, out = t(1888), t(256), t(3), t(256)
    rust.combine(sorted_, map_, rounds, out, 2, cores=7)
    (name, tensors, constants_, numbers, cores, mesh), (io, _) = got
    assert name == "combine" and constants_ == {} and mesh == "mesh" and len(cores) == 7 and io == [sorted_, map_, rounds, out]
    assert numbers == dict(cores=7, round=2, rounds=3, rows=256, sorted=1888) and tensors == dict(sorted=sorted_, map=map_, rounds=rounds, out=out)


def test_missing_toolchain(monkeypatch, tmp_path):
    for root in (None, str(tmp_path)):
        monkeypatch.delenv("TT_METAL_RUST_TOOLCHAIN", raising=False)
        if root:
            monkeypatch.setenv("TT_METAL_RUST_TOOLCHAIN", root)
        with pytest.raises(RuntimeError, match="TT_METAL_RUST_TOOLCHAIN"):
            rust.helper()
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "tt-rust-kernel").write_text("")
    monkeypatch.setitem(sys.modules, "ttnn_rust", None)  # as if it can't be imported
    with pytest.raises(RuntimeError, match="PYTHONPATH"):
        rust.helper()


def test_switch_off_needs_no_toolchain():
    code = ("import sys; from models.demos.blackhole.nc95.tt.fused.moe_grouped import rust\n"
            "assert not rust.select('dispatch', None) and 'ttnn_rust' not in sys.modules")
    env = {k: v for k, v in os.environ.items() if k not in ("TT_METAL_RUST_TOOLCHAIN", rust.SWITCH)}
    env["PYTHONPATH"] = ":".join(p for p in env.get("PYTHONPATH", "").split(":") if "toolchain" not in p)
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


# ---------------------------------------------------------------- kept programs


class Library:
    """The parts of ttnn_rust that `program` uses. A tensor here is (layout, address, pages)."""

    def __init__(self):
        self.builds, self.forgets = 0, False

    def kernel(self, source, **constants):
        names = ["rows", "real"]
        part = lambda tensors, cores, compute, shared: SimpleNamespace(tensors=tensors, cores=cores, shared=shared)  # noqa: E731
        return SimpleNamespace(KERNEL={"args": ["core"], "shared": names}, constants=constants, Args=lambda core: [core], Shared=lambda **kw: [kw[n] for n in names], part=part)

    def fused(self, parts):
        (p,), words = parts, {}
        self.builds += 1
        for (x, y), w in p.cores:
            words.setdefault(x, {})[y] = list(w)
        common = [w for t in p.tensors.values() for w in t[1:]] + p.shared
        return SimpleNamespace(kernels=[SimpleNamespace(common_runtime_args=list(common), runtime_args=words) for _ in range(3)], custom_program_hash=5)

    def kept(self, parts, sizes):
        lib, layouts = self, [t[0] for t in parts[0].tensors.values()]

        class Kept:
            program = lib.fused(parts)

            def renew(self, parts, sizes):
                (p,) = parts
                assert p.cores is None and sizes == {"cores": sum(map(len, self.program.kernels[0].runtime_args.values()))}
                if [t[0] for t in p.tensors.values()] != layouts:
                    raise ValueError("another layout than the kept program has")
                for k in self.program.kernels:
                    k.common_runtime_args = k.common_runtime_args if lib.forgets else [w for t in p.tensors.values() for w in t[1:]] + p.shared
                return self.program

        return Kept()


@pytest.fixture
def library(monkeypatch):
    lib = Library()
    monkeypatch.setattr(rust, "helper", lambda: lib)
    monkeypatch.setattr(rust, "PLANS", rust.fp.MeshCache())
    monkeypatch.setattr(rust.fp, "plans_mode", lambda: "on")
    return lib


def test_one_program_for_all_sizes(library):
    """another size, address or number of tokens is no other program, and each call writes all of them; another layout, constant or core is one"""
    mesh, cores = SimpleNamespace(id=lambda: 0), [(0, 0), (0, 1), (1, 0)]

    def call(address, rows, real, layout=2, local=256, cores=cores):
        d = rust.program("count", dict(x=(layout, address, rows // 32)), dict(LOCAL=local), dict(rows=rows, real=real), cores, mesh)
        assert len(d.kernels) == 3 and d.custom_program_hash == 5
        for k in d.kernels:
            assert k.common_runtime_args == [address, rows // 32, rows, real]
            assert [k.runtime_args[x][y] for x, y in cores] == [[i] for i in range(len(cores))]
        return library.builds

    assert [call(7, 8192, 8000), call(8, 32, 1), call(7, 8192, 8000), call(7, 8192, 31)] == [1] * 4
    assert call(7, 8192, 31, layout=3) == 2 and call(7, 8192, 31, local=128) == 3 and call(7, 8192, 31, cores=cores[:2]) == 4
    assert call(9, 64, 64) == 4 and call(9, 64, 64, layout=3) == 4


def test_the_grid_is_made_once():
    """each launch asks for the cores and has them in its plan's key; a caller can change its list of cores, not the next one's"""
    mesh = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))
    for n in (None, 1, 9, 10, 64, 110, 200):
        work, cores = MG.F.grid_cores(mesh, n), rust.grid(mesh, n)
        assert [(w.core.x, w.core.y, w.index) for w in work] == [(i // 10, i % 10, i) for i in range(min(n or 110, 110))]
        assert cores == tuple((w.core.x, w.core.y) for w in work) and cores is rust.grid(mesh, n) and hash(cores) == hash(tuple(cores))
        work.pop()
        assert len(MG.F.grid_cores(mesh, n)) == min(n or 110, 110)
    assert rust.Cores([(0, 1), (1, 0)]) != rust.Cores([(1, 0), (0, 1)])


def test_a_kernel_with_other_arguments_is_refused(library):
    with pytest.raises(RuntimeError, match="has the arguments"):
        rust.program("count", dict(x=(2, 7, 1)), dict(LOCAL=16), dict(rows=32), [(0, 0)], SimpleNamespace(id=lambda: 0))


def test_check_mode_notices_a_wrong_kept_program(library, monkeypatch):
    mesh = SimpleNamespace(id=lambda: 0)
    monkeypatch.setattr(rust.fp, "plans_mode", lambda: "check")
    monkeypatch.setattr(rust.fp, "describe", lambda d: str([(k.common_runtime_args, k.runtime_args) for k in d.kernels]))
    call = lambda rows: rust.program("count", dict(x=(2, 7, rows)), dict(LOCAL=16), dict(rows=rows, real=1), [(0, 0)], mesh)  # noqa: E731
    call(32)
    call(64)
    library.forgets = True
    with pytest.raises(RuntimeError, match="is not the one that a new build gives"):
        call(96)


# ---------------------------------------------------------------- the kernels' sources


def constants(name):
    text = open(os.path.join(rust.KDIR, name)).read()
    return {n: v for n, v in re.findall(r"^(?:pub )?const (\w+): \w+ = ([^;]+);", text, re.M)}


def test_the_division_by_the_limit():
    """deal.rs has a product in its place: exact for all tile rows that a round can have"""
    text = open(os.path.join(rust.KDIR, "deal.rs")).read()
    assert "part: (1 << 16) / tiles + 1 }" in text and "tiles * self.part >> 16" in text
    for job in (1, 2, 3, 4):
        assert all(n * ((1 << 16) // job + 1) >> 16 == n // job for n in range(rust.CAPACITY))


def test_the_kernels_constants():
    p, m = constants("pages.rs"), constants("map.rs")
    assert [int(p[n]) for n in ("SLOTS", "EXPERTS", "CHUNKS", "RUNS")] == [rust.SLOTS, rust.EXPERTS, rust.CHUNKS, rust.RUNS]
    assert int(p["CHUNK_TILES"]) * 32 == rust.CHUNK and p["LIST"] == "CHUNK as u32 * SLOTS" and rust.LIST == rust.CHUNK * rust.SLOTS
    assert [int(m[n]) for n in ("JOBS_PAGE", "MOST")] == [rust.JOBS_PAGE, rust.MOST] and rust.JOBS_PAGE == MG.SCHED_WORDS
    c = constants("combine.rs")
    assert [int(c[n]) for n in ("K", "LATENT")] == [rust.SLOTS, rust.LATENT] == [MG.TOP_K, MG.LATENT] and c["NONE"] == "u32::MAX" and MG.UNOWNED == 0xFFFFFFFF
    g, r = constants("gemm.rs"), constants("relu_square.rs")
    assert [int(g[n]) for n in ("LATENT", "HIDDEN", "JOB", "JOBS_PAGE", "MOST")] == [MG.LATENT_TILES, MG.HIDDEN_TILES, rust.JOB, rust.JOBS_PAGE, rust.MOST] and float(r["LIMIT"]) == rust.LIMIT
    assert f"a.capacity < {rust.CAPACITY}" in open(os.path.join(rust.KDIR, "map.rs")).read()


@pytest.mark.parametrize("name", KERNELS)
def test_kernels_are_safe(name):
    text = open(os.path.join(rust.KDIR, name)).read()
    assert "unsafe {" not in text and "unsafe fn" not in text
    assert name in ("deal.rs", "pages.rs", "relu_square.rs") or "#![forbid(unsafe_code)]" in text  # those are modules of the others


def closed_form(count, first, column, columns, job):
    """deal.rs, line by line"""
    out, next_, before = [], column, 0
    for e, n in enumerate(count):
        full = check.tiles_of(n) // job
        while next_ < before + full:
            at = (next_ - before) * job
            out.append((e, first[e] + at, min(n - at * 32, job * 32)))
            next_ += columns
        before += full
    tiles = [check.tiles_of(n) for n in count]
    groups = [[before % columns, job + 3], [columns, 0]]  # (end, load) of columns with the same work
    for rest in range(job - 1, 0, -1):
        left, mine, i = sum(t % job == rest for t in tiles), [], 0
        while i < left:
            level, start, g = min(load for _, load in groups), 0, 0
            while g < len(groups) and i < left:
                end, load = groups[g]
                if load == level:
                    if end - start > left - i:
                        groups.insert(g, [start + left - i, load])
                        assert len(groups) <= 5  # what the kernel has room for
                    if start <= column < groups[g][0]:
                        mine.append(i + column - start)
                    groups[g][1] += rest + 3
                    i += min(end - start, left - i)
                start, g = end, g + 1
        of = [e for e, t in enumerate(tiles) if t % job == rest]
        out += [(e, first[e] + tiles[e] - rest, count[e] - (tiles[e] - rest) * 32) for e in (of[i] for i in mine)]
    return out


def test_the_deal_said_for_each_column_alone():
    """is the deal that gives each job to the column with the least work"""
    rng = np.random.default_rng(0)
    for i in range(300):
        columns, job, experts = int(rng.integers(1, 111)), int(rng.integers(1, 5)), int(rng.integers(1, 17)) * 16
        count = (rng.exponential(rng.choice([5, 40, 300]), experts) * (rng.random(experts) < rng.choice([0.1, 0.6, 1.0]))).astype(int).tolist()
        first = (np.cumsum(check.tiles_of(np.array(count))) - check.tiles_of(np.array(count))).tolist()
        assert [closed_form(count, first, c, columns, job) for c in range(columns)] == check.deal(count, first, columns, job), i


# ---------------------------------------------------------------- the tools


def case(rows=64, real=40, kind="mixed", capacity=None):
    rng = np.random.default_rng(1)
    owned = np.sort(rng.choice(512, 256, replace=False))
    geo = geometry(real, rows=rows)
    ids = check.routes(kind, rows, owned, rng)
    return ids, owned, geo


@pytest.mark.parametrize("kind", check.ROUTES)
def test_routes_and_model(kind):
    """the model's pages against a slow form"""
    ids, owned, geo = case(kind=kind)
    assert all(len(set(r)) == 10 for r in ids.tolist())
    m = check.model(ids, owned, geo, 2, MG.SCHED_WORDS)
    rows, tokens = m["row map"][0], m["sorted tokens"][0]
    lists = {e: [t for t in range(geo.tokens) if e in ids[t]] for e in owned}
    at = 0
    for e in owned:
        for i, t in enumerate(lists[e]):
            slot = ids[t].tolist().index(e)
            assert rows[t, slot] == at * 32 + i and tokens[at + i // 32, i % 32] == t
        at += check.tiles_of(len(lists[e]))
    pairs = sum(map(len, lists.values()))
    assert (rows != check.NONE).sum() == pairs == (tokens != check.NONE).sum() and m["sorted tokens"][1].sum() == at
    page = m["jobs"][0]
    assert page[:, 1].sum() == at and sum(page[c, 4 + 3 * j] for c in range(110) for j in range(page[c, 0])) == pairs


def test_the_check_notices():
    ids, owned, geo = case()
    want = check.model(ids, owned, geo, 2, MG.SCHED_WORDS)
    pages = lambda: [np.where(want[n][1][:, None], want[n][0], check.OLD) for n in check.NAMES]  # noqa: E731
    assert not check.judge(pages(), want, True)
    for i, name in enumerate(check.NAMES):
        got = pages()
        got[i][0, -1] ^= 1
        assert check.judge(got, want, True) == {name: 1}
    got = pages()
    got[1][-1, 3] = 0  # a page that no expert has
    assert check.judge(got, want, True) == {"sorted tokens, unused pages": 1} and not check.judge(got, want, False)
    assert check.judge([want[n][0] for n in check.NAMES], check.model(ids, owned, geo, 2, MG.SCHED_WORDS, wrong=True), False)


def test_combine_total():
    """the host's sum against a slow one: the slots' order, and +0 for a missing slot"""
    rng = np.random.default_rng(2)
    x = combine.values(64, np.arange(64) < 60, rng)
    assert not np.isfinite(x[60:]).all() or (x[60:] == np.float32(3e38)).all()
    rows = np.full((5, 10), combine.NONE)
    rows[0] = rng.permutation(60)[:10]
    rows[1, [2, 5, 9]], rows[2, 3], rows[3, :9] = (7, 1, 30), 4, rng.permutation(60)[:9]
    got = combine.total(rows, x)
    for t in range(5):
        for i in (*range(20), *range(100, 110)):
            y = np.float32(0) if rows[t, 0] == combine.NONE else x[rows[t, 0], i]
            for r in rows[t, 1:]:
                y = y + (np.float32(0) if r == combine.NONE else x[r, i])
            assert combine.bits(np.array([y]))[0] == combine.bits(got[t, i : i + 1])[0]
    assert (combine.bits(got[0, 100:110]) == 0x80000000).all() and not combine.bits(got[1:, 100:110]).any() and not combine.bits(got[4]).any()


def test_combine_notices():
    old = np.full((32, 768), combine.OLD, np.uint32).view(np.float32)
    want = [(0, 16, np.ones((16, 768), np.float32)), (16, 32, np.full((16, 768), 2, np.float32))]
    got = old.copy()
    got[:16] = 1
    assert not combine.judge(got, want, 1) and combine.judge(got, want, 2) == {"round 1": 16 * 768}
    got[20, 5] = 2
    assert combine.judge(got, want, 1) == {"others": 1}
    good = np.concatenate([w[2] for w in want])
    assert combine.planted(good, good, want) == {"rows": 0}
    for row, what in ((17, "rows"), (9, "not as planted")):
        bad = good.copy()
        bad[row, 0] += 1
        assert what in combine.planted(bad, good, want)


def test_routed_notices():
    x = torch.randn(2, 64, 768)
    x[:, 40:] = 0
    assert not routed.differences(x, x.clone(), 40)
    for at, value, what in (((1, 3, 5), None, "other bits"), ((0, 50, 1), -0.0, "rows that don't count"), ((0, 0, 0), float("nan"), "not finite")):
        y = x.clone()
        y[at] = torch.nextafter(y[at], torch.tensor(9.0)) if value is None else value  # the next number: one bit or more
        assert what in routed.differences(x, y, 40)
    zero = torch.zeros(1, 32, 768)
    assert routed.differences(zero, zero, 32) == {"all 0": 1}


def test_times_are_compared():
    us = lambda **kw: {"us": {a: {"median": x} for a, x in kw.items()}}  # noqa: E731
    r = timing.compared(us(cpp=10.0, rust=12.0, rust2=12.5, cpp2=10.2))
    assert (r["cpp"], r["rust"], r["noise"]) == (10.1, 12.25, 0.5)


def test_the_rule_is_for_the_sum_of_dispatch():
    def run(program, cpp, rust, rows=256):
        return {"rows": rows, "layer": 2, "program": program} | timing.compared({"us": {a: {"median": x} for a, x in (("cpp", cpp), ("rust", rust), ("rust2", rust), ("cpp2", cpp + 0.1))}})

    runs = lambda map_, rows=256: [run("count", 30.0, 26.0, rows), run("expert", 32.0, 78.0, rows), run("map", 460.0, map_, rows)]  # noqa: E731
    assert timing.longer(runs(167.0)[1]) and timing.over(runs(167.0), 450.0) == []
    assert timing.over(runs(419.0), 450.0) == [["dispatch", 256, 2, 522.15, 523.0]] and timing.over(runs(418.2), 450.0) == []  # the noise of the sum is 0.3
    assert [x[0] for x in timing.over(runs(410.0, 8192), 400.0)] == ["map"]
    assert timing.over([run("combine", 60.0, 61.0)], 450.0) == [["combine", 256, 2, 60.05, 61.0]]
    assert timing.over([{"rows": 256, "layer": 2, "program": "gemm", "us": {}}], 450.0) == []
