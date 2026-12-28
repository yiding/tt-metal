# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of the small kernels in Rust (tt/fused/small_rust.py): the switch, what each call gives the kernels, which forms stay
with C++, and when a program is used again. The kernels themselves: tools/small_rust_check.py, on the simulator or a card."""

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tests.test_sample_rust_no_device import Tensor, library  # noqa: E402,F401
from models.demos.blackhole.nc95.tt import fused as F  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import kv_rows, kv_write, small_rust  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.gdp_commit import rust as commit  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.kv_rows import rust as copies  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.kv_write import rust as kv  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.row_pick import rust as pick  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.sparse_attend import rust as attend  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.xcache import rust as copier  # noqa: E402

NONE = kv.NONE


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(small_rust, "RAN", {n: {"rust": 0, "cpp": 0, "cpp_because": {}} for n in small_rust.PARTS})
    monkeypatch.delenv(small_rust.SWITCH, raising=False)


@pytest.fixture
def small(library, monkeypatch):  # noqa: F811
    class Kept:
        """A program that `renew` gives other tensors and shared numbers; only its first tensors' formats don't change"""

        def __init__(self, parts, sizes):
            self.program, self.sizes, self.formats = library.fused(parts), sizes, formats(parts)

        def renew(self, parts, sizes):
            ((*_, tensors, cores, shared),) = parts
            assert cores is None and sizes == self.sizes
            if formats(parts) != self.formats:
                raise ValueError("another layout than the kept program has")
            for k in self.program.kernels:
                k.common_runtime_args = list(library.safe_program.tensor_args(None, tensors, shared)[1])
            library.renewed += 1
            return self.program

    formats = lambda parts: [getattr(t, "format", None) for t in parts[0][2].values()]  # noqa: E731
    library.kept, library.renewed = Kept, 0
    monkeypatch.setattr(small_rust, "helper", lambda: library)
    monkeypatch.setattr(small_rust, "PLANS", small_rust.fp.MeshCache())
    monkeypatch.setattr(small_rust.fp, "plans_mode", lambda: "on")
    return library


def test_the_switch(monkeypatch):
    assert small_rust.wanted() == () and not small_rust.select("kv")
    for v, parts in (("0", ()), ("1", small_rust.PARTS), ("kv", ("kv",)), ("attend,kv", ("attend", "kv"))):
        monkeypatch.setenv(small_rust.SWITCH, v)
        assert small_rust.wanted() == parts and small_rust.select("kv") == bool(parts)
    assert not small_rust.select("kv", "a form") and small_rust.RAN["kv"] == {"rust": 3, "cpp": 3, "cpp_because": {"a form": 1}}
    for v in ("", "yes", "kv,", "attend kv"):
        monkeypatch.setenv(small_rust.SWITCH, v)
        with pytest.raises(ValueError, match=small_rust.SWITCH):
            small_rust.select("kv")


def test_a_prompts_kernels_are_parts_of_their_own(monkeypatch):
    monkeypatch.setenv(small_rust.SWITCH, "attend,kv,chunk_rows,pick,commit,prefix,layout")
    assert [n for n in small_rust.PARTS if not small_rust.select(n)] == ["slots", "tile_rows", "keep_front"]
    monkeypatch.setenv(small_rust.SWITCH, "prompt")
    with pytest.raises(ValueError, match="prompt"):
        small_rust.wanted()


def test_nothing_needs_the_toolchain_with_the_switch_off():
    code = ("import sys; from models.demos.blackhole.nc95.tt.fused import kv_write, small_rust, sparse_attend\n"
            "assert not small_rust.select('kv') and 'ttnn_rust' not in sys.modules")
    env = {k: v for k, v in os.environ.items() if k not in ("TT_METAL_RUST_TOOLCHAIN", small_rust.SWITCH)}
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


def test_attend_is_one_program_for_any_calls(small):
    q, outs = Tensor((1, 1, 6, 1024), 8), [Tensor((1, 32, 3, 512), 16 * i) for i in range(1, 5)]
    attend.q_rows(q, outs[:2], [3, 3], 4)
    source, constants, tensors, at, shared = small.built[0]
    assert source == attend.Q_ROWS and constants == {} and tensors == dict(q=q, outs=[*outs[:2], None, None])
    assert at == [((h, 0), {"head": h}) for h in range(4)] and shared == dict(heads=4, rows=[3, 3, 0, 0])
    # A program is kept under the layouts: as one tensor is a list of one, the library's stand-in has another number of them for another number of calls
    attend.q_rows(q, outs[2:], [1, 6], 4)
    assert len(small.built) == 1
    attend.o_rows([Tensor((1, 32, 3, 256), 5)], q, [3], 4)
    assert small.built[1][0] == attend.O_ROWS and small.built[1][4] == dict(rows=[3, 0, 0, 0])
    for tensors, rows in ((outs, [6, 6, 6, 6]), (outs[:1], [0]), (outs[:2], [3]), (outs + outs[:1], [1] * 5)):
        with pytest.raises(ValueError, match="calls of"):
            attend.q_rows(q, tensors, rows, 4)


def lanes_of(count, *, rows=3, small_rows=2048, paged=True):
    """as dsa._write_pairs makes them"""
    k, v, ki = (Tensor((1, 1, count * rows, w), i) for i, w in ((1, 256), (2, 256), (3, 128)))
    table, ik, kvp = Tensor((1, 1, 32, 128), 4), Tensor((1, 1, 1 << 19, 128), 5), Tensor((1, 1, 1 << 19, 512), 6)
    lanes = []
    for l in range(count):
        pv = SimpleNamespace(table=table, lane=l, lbs=11, rows=262144)
        more = (pv,) if paged else ()
        if not paged:
            ik, kvp = Tensor((1, 1, 131072, 128), 50 + l), Tensor((1, 1, 131072, 512), 60 + l)
        lanes.append(([(k, Tensor((1, 1, small_rows, 256), 10 + l)), (v, Tensor((1, 1, small_rows, 256), 20 + l)), (ki, ik, *((None, pv) if paged else ())),
                       (v, kvp, 0, *more), (k, kvp, 512, *more)], Tensor((1,), 30 + l), l * rows))
    return lanes, (k, v, ki)


@pytest.mark.parametrize("paged", [True, False])
def test_kv_form_of_the_servers_lanes(paged):
    lanes, (k, v, ki) = lanes_of(4, paged=paged)
    tensors, shared = kv.form(lanes, 3)
    assert tensors["inputs"] == [k, v, ki] and [t.address for t in tensors["position"]] == [30, 31, 32, 33]
    ik = [5] * 4 if paged else [50, 51, 52, 53]
    assert [t.address for t in tensors["caches"]] == [a for l in range(4) for a in (10 + l, 20 + l, ik[l])]
    assert [t.address for t in tensors["packed"]] == ([6] * 4 if paged else [60, 61, 62, 63]) and (tensors["table"] is not None) == paged
    # k is the second half of a packed row, v the first one, in numbers; the small caches have no page table
    assert shared["column"] == [256, 0, NONE] and shared["first"] == [0, 3, 6, 9] and shared["rows"] == 3 and shared["lanes"] == 4 and shared["inputs"] == 3
    assert shared["limit"] == [2048, 2048, 262144 if paged else 131072] * 4 and shared["paged"] == (0b100100100100 if paged else 0) and shared["pages"] == paged
    assert (shared["entry"], shared["shift"]) == (([0, 1, 2, 3], 11) if paged else ([0] * 4, 0))


def test_kv_form_without_a_packed_cache():
    (pairs, pos, _), = lanes_of(1, paged=False)[0]
    tensors, shared = kv.form([(pairs[:3], pos, 0)], 3)
    assert tensors["packed"] == [None] * 4 and shared["column"] == [NONE] * 3 and shared["limit"][3:] == [0] * 9 and tensors["caches"][3:] == [None] * 9


def test_kv_forms_that_stay_with_cpp(small, monkeypatch):
    lanes, _ = lanes_of(4)
    other = Tensor((1, 1, 32, 128), 99)
    assert kv.form(lanes + lanes[:1], 3) == "5 lanes"
    pairs, pos, row0 = lanes[1]
    assert kv.form([lanes[0], ([(other, pairs[0][1]), *pairs[1:]], pos, row0)], 3) == "other inputs"
    assert kv.form([lanes[0], (pairs[:3], pos, row0)], 3) == "lanes of different forms"
    assert kv.form([([*pairs, pairs[3]], pos, row0)], 3) == "two packed caches for an input"
    assert kv.form([(pairs[:2] + pairs[3:] + [(other, pairs[3][1], 0)], pos, row0)], 3) == "an input without a cache"
    two = SimpleNamespace(table=other, lane=1, lbs=11, rows=262144)
    assert kv.form([lanes[0], ([*pairs[:2], (pairs[2][0], pairs[2][1], None, two), *((x, c, n, two) for x, c, n, _ in pairs[3:])], pos, row0)], 3) == "two page tables"
    with pytest.raises(ValueError, match="rows 9 to 12"):
        kv.form([(lanes[3][0], lanes[3][1], 9)], 4)


def test_kv_runs_all_lanes_in_one_program(small, monkeypatch):
    monkeypatch.setenv(small_rust.SWITCH, "kv")
    ran = []
    monkeypatch.setattr(kv_write.fp, "run_program", lambda io, d: ran.append((io, d)) or io[-1])
    lanes, _ = lanes_of(4)
    last = kv_write.run_lanes(lanes, 3)
    ((source, constants, _, at, shared),) = small.built
    assert source == kv.KERNEL and constants == dict(TABLE=128) and len(ran) == 1 and last.address == 6
    # 20 tiles of each lane, two for each core
    assert [a for _, a in at] == [dict(core=i) for i in range(40)] and len({c for c, _ in at}) == 40
    assert sorted(t.address for t in ran[0][0]) == sorted([1, 2, 3, 4, 5, 6, *(10 * i + l for i in (1, 2, 3) for l in range(4))])
    # Another number of rows is the same program, another number of lanes isn't
    kv_write.run_lanes(lanes_of(4, rows=1)[0], 1)
    assert len(small.built) == 1
    kv_write.run_lanes(lanes_of(2)[0], 3)
    assert len(small.built) == 2 and len(small.built[1][3]) == 20
    assert small_rust.RAN["kv"] == {"rust": 3, "cpp": 0, "cpp_because": {}}


class Padded(Tensor):
    @property
    def padded_shape(self):
        return self.shape


@pytest.fixture
def ran(small, monkeypatch):
    """[(the tensors of a launch, its program)]"""
    out = []
    monkeypatch.setattr(F, "run", lambda io, d: out.append((io, d)) or io[-1])
    return out


def test_a_prompts_rows(small, ran):
    pv = SimpleNamespace(table=Tensor((1, 1, 32, 128), 9), lane=3, lbs=11, rows=262144, width=128)
    k, v, x, small_cache, pool, kvp = (Padded((1, 1, r, w), i) for i, (r, w) in enumerate([(8192, 256), (8192, 256), (8192, 128), (2048, 256), (1 << 19, 128), (1 << 19, 512)], 1))
    kv.chunk_rows(k, v, kvp, 4096, 700, 17, pv, 64)
    kv.tile_rows(x, pool, 4096, 8192, pv, 16)
    kv.tile_rows(k, small_cache, 1024, 512, None, 16)
    kv.keep_front(x, pool, 4096, 17, pv)
    where = dict(paged=True, entry=3, shift=11)
    want = [(kv.CHUNK_ROWS, 128, 64, dict(cores=64, start=4096, lo=17, end=700, **where)), (kv.TILE_ROWS, 128, 16, dict(cores=16, columns=4, rows=256, start=128, **where)),
            (kv.TILE_ROWS, 16, 16, dict(cores=16, columns=8, rows=16, start=32, paged=False, entry=0, shift=0)), (kv.KEEP_FRONT, 128, 4, dict(columns=4, start=128, rows=17, **where))]
    assert [(s, c["TABLE"], len(at), shared) for s, c, _, at, shared in small.built] == want
    # The target is the last one of each launch, as in C++
    assert [io[-1].address for io, _ in ran] == [6, 5, 4, 5] and [len(io) for io, _ in ran] == [4, 3, 2, 3]
    # Other rows are the same program
    kv.chunk_rows(k, v, kvp, 0, 8192, 0, pv, 64)
    kv.keep_front(x, pool, 64, 1, pv)
    assert len(small.built) == 4


def test_pick_is_one_program_for_any_row(small):
    x, out = Tensor((1, 1, 64, 1024), 1), Tensor((1, 1, 1, 1024), 2)
    x.dtype = ttnn.float32
    work = F.grid_cores(x.device(), 32)
    for r in (0, 37):
        pick.program(x, out, r, work)
    ((source, constants, _, at, shared),) = small.built
    assert (source, constants, len(at), shared) == (pick.KERNEL, dict(BYTES=4), 32, dict(cores=32, row=0))


def test_another_layout_is_another_program_and_check_notices_an_old_one(small, monkeypatch):
    made = lambda t, row=0: small_rust.program("a.rs", dict(N=1), dict(x=t), dict(row=row), 2, lambda: [((0, i), dict(core=i)) for i in range(2)], t.device())  # noqa: E731
    a, b = Tensor((1, 1, 32, 32), 8), Tensor((1, 1, 32, 32), 16)
    b.format = "sharded"
    words = [made(t, r).kernels[0].common_runtime_args for t, r in ((a, 0), (b, 1), (a, 2), (b, 3))]
    assert words == [[8, 0], [16, 1], [8, 2], [16, 3]] and len(small.built) == 2 and small.renewed == 2
    monkeypatch.setattr(small_rust.fp, "plans_mode", lambda: "check")
    monkeypatch.setattr(small_rust.fp, "describe", lambda d: str([k.common_runtime_args for k in d.kernels]))
    made(a, 5)
    monkeypatch.setattr(small.kept, "renew", lambda self, parts, sizes: self.program)
    with pytest.raises(RuntimeError, match="not the one that a new build gives: a.rs"):
        made(a, 6)


def test_a_call_without_a_tensor_has_a_kept_program_of_its_own(small):
    x, table = Tensor((1, 1, 32, 32), 8), Tensor((1, 1, 32, 16), 16)
    for t in (table, None, table, None):
        small_rust.program("a.rs", dict(TABLE=16), dict(x=x, table=t), dict(row=0), 1, lambda: [((0, 0), dict(core=0))], x.device())
    assert [b[2]["table"] for b in small.built] == [table, None] and small.renewed == 2


def test_commit_has_two_cores_for_a_state(small):
    states = [{k: Tensor((1,), 10 * i + j) for j, k in enumerate(("S", "snap", "win", "hist"))} for i in range(32)]
    commit.program(states, [1] * 32, None)
    commit.program(states, [3] * 32, Tensor((1, 32), 999))
    (_, constants, tensors, at, shared), told = small.built[0], small.built[-1]
    assert constants == dict(STATES=32) and [t.address for t in tensors["snapshots"]] == [10 * i + 1 for i in range(32)] and tensors["accepted"] is None
    assert [x for _, x in at] == [dict(state=i // 2, half=i % 2) for i in range(64)] and len({c for c, _ in at}) == 64
    assert shared == dict(told=False, row=[1] * 32) and told[4] == dict(told=True, row=[3] * 32) and told[2]["accepted"].address == 999


def test_prefix_jobs_have_numbers_of_caches(small):
    pairs = [kv_rows.Pair(Tensor((1, 1, 8192, 512), 100 + i), Tensor((1, 1, 8192, 128), 200 + i)) for i in range(26)]
    stage = pairs[-1]
    jobs = [kv_rows.Job(p, 4096, stage, 2048 * i, 2048) for i, p in enumerate(pairs[:9])]
    copies.program(jobs, 64, kv_rows._coords, 32)
    (_, constants, tensors, at, shared), = small.built
    assert constants == dict(WIDTH=512, PAIRS=24) and len(at) == 64 and shared["cores"] == 64 and shared["count"] == 9
    for i, (word, first, to, n) in enumerate(shared["jobs"][:9]):
        assert tensors["packed"][word & 0xFFFF] is pairs[i].kv and tensors["keys"][word >> 16] is stage.ik and (first, to, n) == (128, 64 * i, 64)
    assert len(tensors["packed"]) == len(tensors["keys"]) == 24 and shared["jobs"][9:] == [[0] * 4] * 31
    copies.program(jobs[:9][::-1], 64, kv_rows._coords, 32)
    assert len(small.built) == 1  # other jobs of as many caches
    assert copies.unsupported(jobs) is None and copies.unsupported([kv_rows.Job(p, 0, stage, 0, 32) for p in pairs[:24]]) == "25 caches"


def test_the_copier_refuses_a_tensor_that_it_does_not_know(small):
    banked = lambda i: SimpleNamespace(t=Tensor((1,), i), buffer_address=lambda: 1000 + i)  # noqa: E731
    staging, slots = [banked(i) for i in range(4)], [banked(i) for i in range(10, 16)]
    c = SimpleNamespace(run=576 * 24, row_words=16, list=Tensor((1,), 0), mesh=Tensor((1,), 0).device(), cores=64)
    p = copier.Program(c, staging, slots, 576 * 8)
    assert [p.place(staging[1], 0), p.place(slots[0], 77), p.place(slots[5], 1)] == [1 << 16, 4 << 16 | 77, 9 << 16 | 1]
    assert small.built[0][1] == dict(STAGING=4, SLOTS=6, RUN=24, CHUNK=2, WORDS=16)
    with pytest.raises(ValueError, match="not one that the copy program has"):
        p.place(banked(99), 0)
    with pytest.raises(ValueError, match="addresses"):
        copier.Program(c, staging, [*slots, staging[0]], 576 * 8)
    with pytest.raises(ValueError, match="pairs"):
        copier.Program(c, staging, slots, 576 * 32)
