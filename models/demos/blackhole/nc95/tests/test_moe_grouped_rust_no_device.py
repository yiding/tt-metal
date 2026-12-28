# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of moe_grouped's programs (tt/fused/moe_grouped): the forms that they are refused for, the kept programs and what
they are kept under, the constants that Python and the kernels share, the rule of deal.rs, and that the check tools notice what they
have to. The kernels themselves: those tools, on the simulator or a card."""

import os
import re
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


def geometry(tokens, **kw):
    return MG.geometry(tokens, **dict(local_experts=256, columns=110) | kw)


def test_forms():
    why = lambda geo, x=IDS, limit=2, cores=110: rust.unsupported_dispatch(x, geo, limit, cores)  # noqa: E731
    assert len(check.FORMS) == 21 and not any(why(geometry(n)) or why(geometry(n), limit=0) for n in check.FORMS)
    assert why(geometry(1024), SimpleNamespace(layout=ttnn.TILE_LAYOUT, dtype=ttnn.uint16)) is None
    ok = geometry(1024)
    for kw in (dict(limit=-1), dict(limit=6), dict(cores=ok.cores - 1), dict(x=SimpleNamespace(layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.uint16)),
               dict(x=SimpleNamespace(layout=ttnn.TILE_LAYOUT, dtype=ttnn.int32)), dict(x=SimpleNamespace(layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16))):
        assert why(ok, **kw), kw
    assert why(geometry(1024, local_experts=264)) and why(geometry(1024, local_experts=384)) and why(geometry(16384)) and why(geometry(8192, columns=10))
    assert why(geometry(8192), limit=1) is None and why(geometry(8192, columns=30), limit=1) and why(geometry(8192, columns=30), limit=0) is None


def test_a_part_of_every_expert():
    """has one round, with room for all slots of all tokens wherever they go, and a kernel for each size; more slots than that are refused"""
    rng = np.random.default_rng(5)
    for n in check.FORMS:
        for tokens in (n, n - 5):
            geo = geometry(tokens, local_experts=512, rows=n)
            assert geo.max_passes == 1 and all(rust.unsupported_dispatch(IDS, geo, limit, 110) is None for limit in (0, 1, 2, 3)), n
            for slots in (rng.integers(0, 512, 10 * n), np.arange(10 * n) % 512, np.zeros(10 * n, int), np.concatenate([np.arange(512) % (10 * n), np.zeros(max(0, 10 * n - 512), int)])[: 10 * n]):
                assert check.tiles_of(np.bincount(slots, minlength=512)).sum() <= geo.cap_tiles, n
    assert geometry(8192, local_experts=512).cap_tiles == 3056 and geometry(32, local_experts=512).cap_tiles == 320
    # the worst case is reached: 31 rows without a token for each expert
    worst = np.full(512, 1 + 32 * ((81920 - 512) // (32 * 512)))
    assert 0 <= 3056 - check.tiles_of(worst).sum() - (81920 - worst.sum()) // 32 <= 16
    x = lambda *shape: SimpleNamespace(shape=shape, device=lambda: SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10)))  # noqa: E731
    with pytest.raises(AssertionError):
        MG.routed(x(1, 1, 32, 768), x(1, 1, 32, 11), x(1, 1, 32, 512), None, x(1, 512, 768, 2048), x(1, 512, 2048, 768), clamp=16.0)
    with pytest.raises(AssertionError):
        MG.routed(x(1, 1, 32, 768), x(1, 1, 32, 10), x(1, 1, 32, 512), None, x(1, 512, 768, 4096), x(1, 512, 4096, 768), clamp=16.0)


def test_combine_forms():
    row = lambda **kw: SimpleNamespace(**dict(layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.float32, shape=(1, 1, 64, MG.LATENT)) | kw)  # noqa: E731
    why = lambda *t: rust.unsupported_combine(t)  # noqa: E731
    assert why(row(), row()) is None
    assert why(row(), row(shape=(1, 1, 64, 1024))) and why(row(dtype=ttnn.bfloat16), row()) and why(row(), row(layout=ttnn.TILE_LAYOUT))


def test_gemm_forms():
    from models.demos.blackhole.nc95.tt.fused import xlayout as XL

    lat = SimpleNamespace(dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    rl = SimpleNamespace(dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
    w = lambda KT, NT, KS, **kw: XL.Banked(None, XL.Layout(**dict(E=256, KT=KT, NT=NT, BW=1, KS=KS, order=0) | kw))  # noqa: E731
    w1, w2 = w(24, 128, 1), w(128, 24, 4)
    ok = dict(lat_rm=lat, routing=rl, w1=w1, w2=w2, geo=geometry(1024), clamp=16.0)
    assert rust.unsupported_gemm(**ok) is None and all(rust.unsupported_gemm(**ok | dict(geo=geometry(n))) is None for n in check.FORMS)
    half = dict(w1=w(24, 64, 1, E=512), w2=w(64, 24, 2, E=512), geo=geometry(1024, local_experts=512))
    assert rust.unsupported_gemm(**ok | half) is None
    assert all(rust.unsupported_gemm(**ok | half | kw) for kw in (dict(w1=w1), dict(w2=w2), dict(w2=w(64, 24, 4)), dict(w1=w(24, 32, 1), w2=w(32, 24, 1))))
    for kw in (dict(w1=w1.t), dict(w2=w(128, 24, 1)), dict(w1=w(24, 128, 1, BW=2)), dict(w2=w(128, 24, 4, order=1)), dict(lat_rm=rl), dict(routing=lat), dict(clamp=8.0),
               dict(geo=geometry(1024, local_experts=16)), dict(geo=geometry(1024, columns=120))):
        assert rust.unsupported_gemm(**ok | kw), kw


def test_a_form_without_a_kernel_is_an_error(monkeypatch):
    """before anything is launched, with the form's name; the server's forms go through, and map.rs chooses the length of a job"""
    got = []
    monkeypatch.setattr(MG.F, "grid_cores", lambda mesh, n=None: [None] * (n or 110))
    monkeypatch.setattr(rust, "dispatch", lambda idx, owner, geo, limit: got.append(limit) or (1, 2, 3, 4))
    monkeypatch.setattr(rust, "gemm", lambda *a: got.append("gemm"))
    monkeypatch.setattr(rust, "combine", lambda *a: got.append("combine"))
    idx = SimpleNamespace(**vars(IDS), device=lambda: "mesh")
    for rows in (32, 1024, 8192):
        assert MG.dispatch(idx, None, geometry(rows)).passes == 4
    assert got == [0, 0, 0]
    with pytest.raises(ValueError, match="moe_grouped: there is no kernel for this form: 16384 rows in chunks of"):
        MG.dispatch(idx, None, geometry(16384))
    row = SimpleNamespace(dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, shape=(1, 1, 64, MG.LATENT))
    with pytest.raises(ValueError, match="moe_grouped: .* weights that aren't in banks"):
        MG.gemm(row, MG.Dispatch(geometry(64), 1, 2, 3, 4), None, "w1", "w2", None, pass_index=0, clamp=16.0)
    with pytest.raises(ValueError, match="moe_grouped: .* rows of 768 numbers"):
        MG.combine(row, MG.Dispatch(geometry(64), 1, 2, 3, 4), row, pass_index=0)
    assert got == [0, 0, 0]


def test_a_prompts_pieces_have_a_kernel(monkeypatch):
    """the model refuses larger ones at the open, by the same limit"""
    from models.demos.blackhole.nc95.tt import model as M

    assert M.PREFILL_SEG_FIXED == max(check.FORMS) == 8192 and M.check_seg(8192) == 8192 and M.check_seg(4096) == 4096
    for seg in (16384, 8224, -32):
        with pytest.raises(ValueError, match=f"a prefill segment of {seg} rows: .* at most 8192 rows"):
            M.check_seg(seg)
    m = object.__new__(M.NC95Device)
    monkeypatch.setattr(M, "PREFILL_SEG", 16384)
    with pytest.raises(ValueError, match="16384 rows"):
        m.prefill_seg()


def test_the_limit_that_map_chooses():
    assert [rust.chosen(n, 110) for n in (0, 1, 110, 111, 220, 221, 2047)] == [1, 1, 1, 2, 2, 3, 3] and rust.chosen(21, 10) == rust.job(256) == 3
    assert [rust.chosen(n, 110, 512) for n in (0, 110, 111, 220, 330, 331, 440, 441, 3056)] == [1, 1, 2, 2, 3, 4, 4, 5, 5] and rust.job(512) == 5
    text = open(os.path.join(rust.KDIR, "map.rs")).read()
    assert "if a.limit > 0 { a.limit } else { (1..most_of_a_job(LOCAL)).map(|n| (all > n * a.columns) as u32).sum::<u32>() + 1 }" in text
    for real, columns, experts in ((64, 110, 256), (64, 30, 256), (64, 9, 256), (64, 110, 512), (64, 90, 512), (64, 60, 512)):  # the model of the check tool has it from another form of the rule
        ids, owned, _ = case(experts=experts)
        geo = geometry(real, columns=columns, local_experts=experts)
        page = check.model(ids, owned, geo, 0, rust.JOBS_PAGE)["jobs"][0]
        n = int(page[:, 1].sum())
        assert (page == check.model(ids, owned, geo, rust.chosen(n, columns, experts), rust.JOBS_PAGE)["jobs"][0]).all()


def test_no_column_has_more_jobs_than_most_jobs():
    """rust.py refuses a form by this number, so that the kernel never has more than it can deal: against deals, many of them with just as many tile rows as a limit goes up to"""
    rng = np.random.default_rng(3)
    for i in range(200):
        columns, experts, limit = int(rng.integers(1, 111)), int(rng.choice([*range(1, 17), 32])) * 16, int(rng.integers(0, 6))
        geo = SimpleNamespace(cap_tiles=int(rng.integers(1, 600)), columns=columns, local_experts=experts)
        n = min(int(rng.choice([columns, 2 * columns, geo.cap_tiles])), geo.cap_tiles)
        tiles = np.bincount(rng.integers(0, experts, n), minlength=experts)
        jobs = check.deal((tiles * 32).tolist(), [0] * experts, columns, limit or rust.chosen(n, columns, experts))
        assert max(map(len, jobs)) <= rust.most_jobs(geo, limit), i


def test_the_limit_of_map():
    run = lambda name, rows, us: {"program": name, "rows": rows, "layer": 2, "us of a launch": us}  # noqa: E731
    runs = [run("map", 8192, 440.0), run("map", 1024, 500.0), run("gemm", 8192, 9000.0)]
    assert timing.over(runs, 450) == [] and timing.over([*runs, run("map", 8192, 451.0)], 450) == [[8192, 2, 451.0]]


def test_gemm_notices():
    tokens = np.array([5, 9, check.NONE, check.NONE])  # the last row is of no expert
    ok = np.arange(1, 4 * 768 + 1).reshape(4, 768)
    ok[2], ok[3] = 0, check.OLD
    assert not product.differences(ok, tokens, 3)
    for at, value, what in (((2, 3), 1, "rows without a token"), ((3, 0), 0, "rows of no expert"), (1, check.OLD, "rows not written")):
        other = ok.copy()
        other[at] = value
        assert product.differences(other, tokens, 3) == {what: 1}
    assert "nothing to compare" in product.differences(ok * 0, tokens, 3)
    x = product.latent(64, 1).float()
    assert torch.isfinite(x).all() and x[3::8].abs().max() > 1e30 and 100 < x[7::8].abs().max() <= 128 and x[7::8].abs().min() < 1e-36


def test_the_whole_against_float64():
    """the reference against a slow form, and what its judge notices"""
    g = torch.Generator().manual_seed(0)
    lat, w1, w2 = (torch.randn(5, 6, generator=g) * 2).bfloat16(), torch.randn(routed.FEW, 6, 7, generator=g), torch.randn(routed.FEW, 7, 4, generator=g)
    experts, weight = np.arange(3, 3 + 2 * routed.FEW), torch.rand(5, 2 * routed.FEW, generator=g)
    ids = torch.stack([torch.randperm(24, generator=g)[:10] for _ in range(5)])
    want = torch.zeros(5, 4, dtype=torch.float64)
    for t in range(5):
        for e in ids[t].tolist():
            if 3 <= e < 3 + 2 * routed.FEW:
                i = e - 3
                h = torch.tensor([sum(float(a) * float(b) for a, b in zip(lat[t], w1[i % routed.FEW][:, n])) for n in range(7)], dtype=torch.float64).float().bfloat16().double()
                h = (torch.relu(16 * torch.tanh(h / 16)) ** 2).float().bfloat16().double()
                want[t] += float(weight[t, i]) * (h @ w2[i % routed.FEW].double())
    got = routed.reference(lat, ids, weight, experts, w1, w2)
    assert torch.allclose(got, want, rtol=1e-12, atol=1e-12) and want.abs().max() > 0.1
    ref = torch.cat([want, torch.zeros(3, 4, dtype=torch.float64)])[None]
    ok = ref.float()
    assert not routed.differences(ok, ref, 5)
    swapped = ok.clone()
    swapped[0, :2] = ok[0, [1, 0]]
    assert list(routed.differences(swapped, ref, 5)) == ["error"]
    pad, nan = ok.clone(), ok.clone()
    pad[0, 6, 1], nan[0, 2, 2] = -0.0, float("nan")
    assert routed.differences(pad, ref, 5) == {"rows that don't count": 1} and {"not finite", "error"} == set(routed.differences(nan, ref, 5))
    assert "all 0" in routed.differences(ok * 0, ref * 0, 5)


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


# ---------------------------------------------------------------- kept programs


class Library:
    """The parts of ttnn_rust that `program` uses. A tensor here is (layout, address, pages). A program has `words`, which its cores share, and `own`, by core;
    where a real one has them is the library's business."""

    def __init__(self):
        self.builds, self.forgets = 0, False

    def kernel(self, source, **constants):
        names = ["rows", "real"]
        part = lambda tensors, cores, compute, shared: SimpleNamespace(tensors=tensors, cores=cores, shared=shared)  # noqa: E731
        return SimpleNamespace(KERNEL={"args": ["core"], "shared": names}, constants=constants, Args=lambda core: [core], Shared=lambda **kw: [kw[n] for n in names], part=part)

    def fused(self, parts):
        (p,) = parts
        self.builds += 1
        return SimpleNamespace(words=[w for t in p.tensors.values() for w in t[1:]] + p.shared, own={c: list(w) for c, w in p.cores}, custom_program_hash=5)

    def kept(self, parts, sizes):
        lib, layouts = self, [t[0] for t in parts[0].tensors.values()]

        class Kept:
            program = lib.fused(parts)

            def renew(self, parts, sizes):
                (p,) = parts
                assert p.cores is None and sizes == {"cores": len(self.program.own)}
                if [t[0] for t in p.tensors.values()] != layouts:
                    raise ValueError("another layout than the kept program has")
                if not lib.forgets:
                    self.program.words = [w for t in p.tensors.values() for w in t[1:]] + p.shared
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
        assert d.custom_program_hash == 5 and d.words == [address, rows // 32, rows, real] and d.own == {c: [i] for i, c in enumerate(cores)}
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
    monkeypatch.setattr(rust.fp, "describe", lambda d: str((d.words, d.own)))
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
    for job in (1, 2, 3, 4, 5):
        assert all(n * ((1 << 16) // job + 1) >> 16 == n // job for n in range(rust.capacity(512)))


def test_the_kernels_constants():
    p, m = constants("pages.rs"), constants("map.rs")
    assert [int(p[n]) for n in ("SLOTS", "EXPERTS", "CHUNKS", "RUNS")] == [rust.SLOTS, rust.EXPERTS, rust.CHUNKS, rust.RUNS]
    assert int(p["CHUNK_TILES"]) * 32 == rust.CHUNK and p["LIST"] == "CHUNK as u32 * SLOTS" and rust.LIST == rust.CHUNK * rust.SLOTS
    assert [int(m[n]) for n in ("JOBS_PAGE", "MOST")] == [rust.JOBS_PAGE, rust.MOST]
    c = constants("combine.rs")
    assert [int(c[n]) for n in ("K", "LATENT")] == [rust.SLOTS, rust.LATENT] == [MG.TOP_K, MG.LATENT] and c["NONE"] == "u32::MAX"
    g, r = constants("gemm.rs"), constants("relu_square.rs")
    assert g["JOB"] == f"if HIDDEN == 64 {{ {rust.job(512)} }} else {{ {rust.job(256)} }}" and int(g["GROUP"]) == 3
    assert f"if local == EXPERTS {{ {rust.job(512)} }} else {{ {rust.job(256)} }}" in open(os.path.join(rust.KDIR, "pages.rs")).read()
    assert [int(g[n]) for n in ("LATENT", "JOBS_PAGE", "MOST")] == [MG.LATENT // 32, rust.JOBS_PAGE, rust.MOST] and g["HIDDEN"] == "WIDE" and int(g["PIECE"]) == 32 and float(r["LIMIT"]) == rust.LIMIT
    text = open(os.path.join(rust.KDIR, "pages.rs")).read()
    assert f"if local == EXPERTS {{ {rust.capacity(512)} }} else {{ {rust.capacity(256)} }}" in text and "a.capacity < most_tiles(LOCAL)" in open(os.path.join(rust.KDIR, "map.rs")).read()
    # A row's number + 1 has 16 bits, or 17 for a card with a part of every expert
    assert (rust.capacity(256) - 1) * 32 < 1 << 16 and (rust.capacity(512) - 1) * 32 < 1 << 17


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
                        assert len(groups) <= 6  # what the kernel has room for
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
        columns, job, experts = int(rng.integers(1, 111)), int(rng.integers(1, 6)), int(rng.integers(1, 17)) * 16
        count = (rng.exponential(rng.choice([5, 40, 300]), experts) * (rng.random(experts) < rng.choice([0.1, 0.6, 1.0]))).astype(int).tolist()
        first = (np.cumsum(check.tiles_of(np.array(count))) - check.tiles_of(np.array(count))).tolist()
        assert [closed_form(count, first, c, columns, job) for c in range(columns)] == check.deal(count, first, columns, job), i


# ---------------------------------------------------------------- the tools


def case(rows=64, real=40, kind="mixed", experts=256):
    rng = np.random.default_rng(1)
    owned = np.sort(rng.choice(512, experts, replace=False))
    geo = geometry(real, rows=rows, local_experts=experts)
    ids = check.routes(kind, rows, owned, rng)
    return ids, owned, geo


@pytest.mark.parametrize("kind, experts", [*((k, 256) for k in check.ROUTES), *((k, 512) for k in ("mixed", "one", "equal", "rests"))])
def test_routes_and_model(kind, experts):
    """the model's pages against a slow form"""
    ids, owned, geo = case(kind=kind, experts=experts)
    assert all(len(set(r)) == 10 for r in ids.tolist())
    m = check.model(ids, owned, geo, 2, rust.JOBS_PAGE)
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
    want = check.model(ids, owned, geo, 2, rust.JOBS_PAGE)
    pages = lambda: [np.where(want[n][1][:, None], want[n][0], check.OLD) for n in check.NAMES]  # noqa: E731
    assert not check.judge(pages(), want, True)
    for i, name in enumerate(check.NAMES):
        got = pages()
        got[i][0, -1] ^= 1
        assert check.judge(got, want, True) == {name: 1}
    got = pages()
    got[1][-1, 3] = 0  # a page that no expert has
    assert check.judge(got, want, True) == {"sorted tokens, unused pages": 1} and not check.judge(got, want, False)
    assert check.judge([want[n][0] for n in check.NAMES], check.model(ids, owned, geo, 2, rust.JOBS_PAGE, wrong=True), False)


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
    assert combine.planted(good, want) == {"rows": 0}
    for row, what in ((17, "rows"), (9, "not as planted")):
        bad = good.copy()
        bad[row, 0] += 1
        assert what in combine.planted(bad, want)


def test_the_time_of_a_program():
    """two traces of one program: their mean, and their difference as the noise"""
    def measure(b, arms, calls, reps):
        assert list(arms) == ["one", "two"] and arms["one"] is arms["two"]
        return {"us": {"one": {"median": 10.0}, "two": {"median": 10.5}}, "new_programs": 0}

    was, timing.measure = timing.measure, measure
    try:
        assert timing.twice(None, ("io", "d"), 10, 3) == {"us": {"one": {"median": 10.0}, "two": {"median": 10.5}}, "new_programs": 0, "us of a launch": 10.25, "noise": 0.5}
    finally:
        timing.measure = was
