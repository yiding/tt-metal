# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The programs that the Rust library keeps (ttnn_rust.kept; used by moe_grouped/rust.py and small_rust.py) are changed in place for the next launch
if nobody else has them. No-device checks that our callers bear that:

  - nobody holds a program longer than its launch, else the library has to copy it each time
  - the same object with other numbers is what a launch gets, and each launch sees its own numbers at the time of its call
  - what ttnn makes of a ProgramDescriptor is a copy: also one in a MeshProgramDescriptor, the form of a program with a transfer inside

That a queued launch and a recording don't look at the object later: tools/rust_kept_check.py, on the simulator or a card."""

import os
import re
import sys
from types import SimpleNamespace

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tests import rust_library  # noqa: E402
from models.demos.blackhole.nc95.tests.test_sample_rust_no_device import MESH, Tensor  # noqa: E402
from models.demos.blackhole.nc95.tt import fused as F  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import kv_rows, rust_kept, rust_toolchain, small_rust  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.kv_write import rust as kv  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.moe_grouped import rust  # noqa: E402


class Part(SimpleNamespace):
    def words(self):
        """the addresses, then the shared numbers"""
        flat = [t for x in self.tensors.values() for t in (x if isinstance(x, list) else [x]) if t is not None]
        return [t.address for t in flat] + list((self.shared or {}).values())


class Library:
    """ttnn_rust as far as the two `program` functions use it, with programs changed in place as the library does it"""

    def __init__(self):
        lib, self.kepts = self, []

        class Kept:
            def __init__(self, parts, sizes):
                (p,), self.sizes, self.copies, self.renewed = parts, sizes, 0, 0
                self.program = SimpleNamespace(words=p.words(), custom_program_hash=None)
                lib.kepts.append(self)
                self.alone = sys.getrefcount(self.program)

            def renew(self, parts, sizes):
                (p,) = parts
                assert p.cores is None and sizes == self.sizes
                if sys.getrefcount(self.program) != self.alone:
                    self.copies += 1
                    self.program = SimpleNamespace(**vars(self.program))
                self.program.words, self.renewed = p.words(), self.renewed + 1
                return self.program

        self.kept = Kept

    def kernel(self, source, **constants):
        found = re.search(r"\n    shared \{([^}]*)\}", open(source).read())
        shared = re.findall(r"(\w+):", found[1]) if found else []
        return SimpleNamespace(KERNEL=dict(args=["core"], shared=shared), constants=constants, Args=lambda core: core, Shared=dict,
                               part=lambda tensors, cores, compute=None, shared=None: Part(tensors=tensors, cores=cores, shared=shared))


@pytest.fixture
def launched(monkeypatch):
    """(the made-up library, [(id of the program, its words at the time of the launch)])"""
    lib, out, at = Library(), [], iter(range(1000, 100000, 8))
    for m in (rust, small_rust):
        monkeypatch.setattr(m, "helper", lambda: lib)
        monkeypatch.setattr(m, "PLANS", m.fp.MeshCache())
    monkeypatch.setattr(rust.fp, "plans_mode", lambda: "on")
    launch = lambda io, d, meta=None: out.append((id(d), list(d.words))) or io[-1]  # noqa: E731
    monkeypatch.setattr(F, "run", launch)
    monkeypatch.setattr(small_rust.fp, "run_program", launch)
    monkeypatch.setattr(F, "allocate", lambda shape, dtype, layout, mesh, *a: tensor(shape, next(at)))
    monkeypatch.setattr(ttnn, "deallocate", lambda t: None)
    return lib, out


def tensor(shape, address):
    t = Tensor(tuple(shape), address)
    t.dtype, t.layout, t.padded_shape = ttnn.uint32, ttnn.TILE_LAYOUT, t.shape
    t.tensor_topology, t.update_tensor_topology = lambda: None, lambda topology: None
    return t


def in_place(lib, out, programs):
    """each program was built once and then changed where it is, and no two launches had the same words"""
    assert len(lib.kepts) == programs and all(k.renewed for k in lib.kepts)
    assert [k.copies for k in lib.kepts] == [0] * programs, "somebody still has the program of an earlier launch"
    assert len({i for i, _ in out}) == programs and len({str(w) for _, w in out}) == len(out)


def test_moe_grouped_drops_its_programs(launched):
    from models.demos.blackhole.nc95.tt.fused import moe_grouped as MG

    lib, out = launched
    owner = tensor((1, 512), 8)
    for i, tokens in enumerate((1024, 64, 8192, 64)):
        geo = MG.geometry(tokens, local_experts=256, columns=110)
        row_map, tokens_, jobs, rounds = rust.dispatch(tensor((1, 1, geo.rows, 32), 16 + 8 * i), owner, geo, 0)
        d = SimpleNamespace(geo=geo, schedule=jobs, sorted_tokens=tokens_)
        w = SimpleNamespace(t=tensor((1,), 72))
        for round_ in range(2):
            sorted_ = F.allocate((1, 1, geo.cap_tiles * 32, 768), None, None, None)
            rust.gemm(tensor((1, 1, geo.rows, 768), 80), d, tensor((1, 1, geo.rows, 32), 88), w, w, sorted_, round_)
            rust.combine(sorted_, row_map, rounds, F.allocate((1, 1, geo.rows, 768), None, None, None), round_)
    in_place(lib, out, 5)
    assert len(out) == 4 * (3 + 2 * 2)


def test_the_small_kernels_drop_their_programs(launched, monkeypatch):
    lib, out = launched
    monkeypatch.setenv(small_rust.SWITCH, "1")
    pv = SimpleNamespace(table=tensor((1, 1, 32, 128), 9), lane=3, lbs=11, rows=262144, width=128)
    k, v, x, pool, kvp = (tensor((1, 1, r, w), 100 + i) for i, (r, w) in enumerate([(8192, 256), (8192, 256), (8192, 128), (1 << 19, 128), (1 << 19, 512)]))
    monkeypatch.setattr(kv_rows, "check_jobs", lambda jobs: 1024)
    pairs = [kv_rows.Pair(tensor((1, 1, 8192, 512), 200 + i), tensor((1, 1, 8192, 128), 300 + i)) for i in range(4)]
    for i in range(3):
        kv.chunk_rows(k, v, kvp, 4096 * i, 700, 17, pv, 64)
        kv.tile_rows(x, pool, 4096 * i, 8192, pv, 16)
        kv.keep_front(x, pool, 4096 * i, 17, pv)
    kv_rows.run([kv_rows.Job(pairs[i % 4], 64 * i, pairs[(i + 1) % 4], 32 * i, 32) for i in range(3 * kv_rows.MAX_JOBS)])  # several launches in one call
    in_place(lib, out, 4)


def test_the_library_is_asked_once_for_a_kernel(launched, monkeypatch):
    """its own `kernel` looks on the disk each time, so the launches after the first take the object that rust_toolchain keeps"""
    lib, _ = launched
    asked, real = [], lib.kernel
    monkeypatch.setattr(lib, "kernel", lambda source, **constants: asked.append((os.path.basename(source), constants)) or real(source, **constants))
    x, pool = tensor((1, 1, 8192, 128), 100), tensor((1, 1, 1 << 19, 128), 200)
    pv = SimpleNamespace(table=tensor((1, 1, 32, 128), 9), lane=3, lbs=11, rows=262144, width=128)
    for i in range(3):
        kv.tile_rows(x, pool, 4096 * i, 8192, pv, 16)
    assert [a[0] for a in asked] == ["tile_rows.rs"]
    a, b = (rust_toolchain.kernel_of(lib, kv.TILE_ROWS, TABLE=n) for n in (1, 2))
    assert a.constants != b.constants and rust_toolchain.kernel_of(lib, kv.TILE_ROWS, TABLE=1) is a and len(asked) == 3
    assert rust_toolchain.kernel_of(type(lib)(), kv.TILE_ROWS, TABLE=1) is not a, "another library"


def test_a_holder_is_noticed(launched):
    """the check of the two tests above, on a caller that keeps what it got"""
    lib, _ = launched
    t = lambda a: tensor((1, 1, 32, 32), a)  # noqa: E731
    held = [rust.program("expert", dict(hist=t(8 * i), runs=t(8 * i + 4)), dict(LOCAL=256), dict(cores=2, chunks=i), [(0, 0), (0, 1)], t(0).device()) for i in range(3)]
    assert lib.kepts[0].copies == 2 and [d.words[0] for d in held] == [0, 8, 16]


def test_ttnn_copies_a_descriptor():
    """our own plans hand out copies, and the programs with a transfer put theirs into a MeshProgramDescriptor before the next is built"""
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    kernel = ttnn.KernelDescriptor(kernel_source="x.cpp", core_ranges=core, compile_time_args=[], common_runtime_args=[1, 2], runtime_args=[(ttnn.CoreCoord(0, 0), [3])], config=ttnn.ReaderConfigDescriptor())
    d = ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[])
    mesh, at = ttnn.MeshProgramDescriptor(), ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(0, 0))
    mesh[at] = d
    copy = ttnn.ProgramDescriptor(kernels=d.kernels, semaphores=d.semaphores, cbs=d.cbs)
    for k in d.kernels:
        k.common_runtime_args = [7, 8]
    assert list(d.kernels[0].common_runtime_args) == [7, 8], "a program can be changed in place"
    assert [list(x.kernels[0].common_runtime_args) for x in (copy, mesh[at])] == [[1, 2]] * 2


# ---------------------------------------------------------------- tt/fused/rust_kept.py


@pytest.fixture
def programs(monkeypatch):
    """(a call, the made-up library, the programs)"""
    lib, kept = rust_library.Library(), rust_kept.Programs(limit=3)
    monkeypatch.setattr(rust_kept.fp, "plans_mode", lambda: lib.mode)
    monkeypatch.setattr(rust_kept.fp, "describe", lib.describe)
    k, lib.mode = lib.kernel("a.rs", N=1), "on"

    def call(address, key=("a",), other=None, layout=None, own=0, mesh=MESH, semaphores=None):
        x = Tensor((1,), address)
        x.format = layout
        parts = lambda a=None, b=None: [k.part(dict(x=x, y=[other, None]), a, shared=dict(n=address + 1)), k.part(dict(x=x), b)]  # noqa: E731
        d = kept.program(lib, mesh, key, parts, lambda: ([((0, i), dict(core=i, own=own)) for i in range(2)], [((1, 0), dict(core=2))]), semaphores)
        assert lib.words(d, 0) == [address, 0 if other is None else other.address, 0, address + 1] and lib.words(d, 1) == [address]
        return d

    return call, lib, kept


def test_programs_are_built_once_for_each_key(programs):
    call, lib, kept = programs
    y = Tensor((1,), 99)
    for i, (more, built) in enumerate([({}, 1), ({}, 1), (dict(other=y), 2), (dict(layout="sharded"), 3), ({}, 3), (dict(layout="sharded"), 3), (dict(other=y), 3),
                                       (dict(key=("b",)), 4), (dict(key=("b",)), 4)]):
        call(8 * i, **more)
        assert len(lib.built) == built, more
    assert kept.stats == dict(built=4, used_again=5, checked=0) and len(kept) == 3  # another layout is under the same key
    call(0, key=("c",))  # one key too many: all are dropped
    call(0)
    assert len(lib.built) == 6 and len(kept) == 2
    call(0, mesh=SimpleNamespace(id=lambda: 0))
    call(0, semaphores={1: [(0, 0)]})  # not in the key: refused by the library, so no wrong program
    assert len(lib.built) == 8


def test_programs_with_check_and_off(programs):
    call, lib, kept = programs
    lib.mode = "check"
    call(0), call(8)
    assert kept.stats == dict(built=1, used_again=1, checked=2)
    with pytest.raises(RuntimeError, match="not the one that a new build gives"):
        call(8, own=1)  # an argument that the key forgot
    lib.mode = "off"
    n = len(lib.built)
    call(8, own=1), call(8)
    assert len(lib.built) == n + 2 and kept.stats["built"] == 1


def test_check_notices_a_renewal_that_does_nothing(programs):
    call, lib, _ = programs
    call(0)
    lib.mode, lib.forgets = "check", True
    with pytest.raises(RuntimeError, match="not the one that a new build gives"):
        call(8)


def test_programs_keeps_no_reference(programs):
    call, lib, _ = programs
    for i in range(4):
        call(8 * i)
    assert lib.kepts[0].copies == 0
    held = [call(8 * i) for i in range(3)]
    assert lib.kepts[0].copies == 2 and [lib.words(d)[0] for d in held] == [0, 8, 16]
