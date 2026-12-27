# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of head_sample in Rust (tt/fused/head_sample/rust.py): which forms the kernels take, what each call gives them, when a
program is used again, and that the kernels have no second copy of the law. The kernels themselves: tools/i3_check.py --arms rust and
tools/n23_sample_check.py with NC95_SAMPLER_RUST=sample, on the simulator or a card."""

import re
from types import SimpleNamespace

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt.fused import head_sample, resid, sampler_rust  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.head_sample import rust  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.moe_route import rust as route  # noqa: E402

MESH = SimpleNamespace(id=lambda: 0, compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10),
                       worker_core_from_logical_core=lambda c: SimpleNamespace(x=c.x + 1, y=c.y + 2))


class Tensor:
    def __init__(self, shape, address):
        self.shape, self.address, self.topology = shape, address, f"of {address}"

    def buffer_address(self):
        return self.address

    def device(self):
        return MESH

    def tensor_topology(self):
        return self.topology

    def update_tensor_topology(self, x):
        self.topology = x


class Library:
    """ttnn_rust: a program with its words, the tensors' addresses and then the shared numbers"""

    def __init__(self):
        flat = lambda t: [x for v in t.values() for x in (v if isinstance(v, list) else [v]) if x is not None]  # noqa: E731
        self.built = []
        self.safe_program = SimpleNamespace(tensor_args=lambda _, t, shared=None: ([2] * len(flat(t)), [*(x.address for x in flat(t)), *flat(shared or {})]))

    def kernel(self, source, **constants):
        part = lambda tensors, cores, shared=None: (source, constants, tensors, cores, shared)  # noqa: E731
        return SimpleNamespace(KERNEL={}, constants=constants, Args=lambda **kw: kw, part=part, program=lambda *a, **kw: self.fused([part(*a, **kw)]))

    def fused(self, parts):
        ((source, constants, tensors, cores, shared),) = parts
        self.built.append((source, constants, tensors, cores, shared))
        common = self.safe_program.tensor_args(None, tensors, shared)[1]
        return SimpleNamespace(kernels=[SimpleNamespace(common_runtime_args=list(common)) for _ in range(3)], cbs=[], semaphores=[], custom_program_hash=5)


@pytest.fixture
def library(monkeypatch):
    lib, lib.ran, address = Library(), [], iter(range(5000, 9000, 8))
    monkeypatch.setattr(sampler_rust, "RAN", {n: {"rust": 0, "cpp": 0, "cpp_because": {}} for n in sampler_rust.PARTS})
    monkeypatch.setenv(sampler_rust.SWITCH, "sample")
    monkeypatch.setattr(sampler_rust, "helper", lambda: lib)
    monkeypatch.setattr(route, "PLANS", route.fp.MeshCache())
    monkeypatch.setattr(route.fp, "plans_mode", lambda: "on")
    monkeypatch.setattr(route.fp, "allocate", lambda shape, *a: Tensor(tuple(shape), next(address)))
    monkeypatch.setattr(route.fp, "run_program", lambda io, d: lib.ran.append((io, [list(k.common_runtime_args) for k in d.kernels])))
    monkeypatch.setattr(ttnn, "ProgramDescriptor", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(resid, "cores_for", lambda mesh, n: [ttnn.CoreCoord(i % 11, i // 11) for i in range(n)])
    return lib


def given(B, R, at=0, columns=131072):
    """logits, pairs, params, drafts, tokens, positions"""
    shapes = [(1, 1, B * R, columns), (2, 1, B * R, 2), (1, 1, 1, 64), (1, 1, 1, 32), (1, 1, 1, columns)]
    return *(Tensor(s, at + 8 * i) for i, s in enumerate(shapes)), [Tensor((1,), at + 100 + 8 * l) for l in range(B)]


def test_rows(library):
    x = given(4, 3)
    out = head_sample.rows(*x, B=4, R=3, K=2, probe=True, qbase=0)
    ((source, constants, tensors, cores, shared),) = library.built
    assert source == rust.ROWS and shared == dict(first_law=0) and constants == dict(LANES=4, ROWS=3, DRAFTS=2, CARDS=2, COLUMNS=131072, CORES=64, PROBES=1, CHAINS=0, KEEPS=0)
    assert list(tensors) == ["logits", "pairs", "params", "drafts", "tokens", "position", "out", "laws"] and [*tensors.values()] == [*x, out, [None]]
    assert [a["core"] for _, a in cores] == list(range(64)) and [a["merges"] for _, a in cores] == [True] + [False] * 63
    assert all(a["to"] == [(0, 1, i, [(1, 2)])] for i, (_, a) in enumerate(cores))
    ((io, words),) = library.ran
    assert io == [*x[:5], *x[5], out] and words[0] == [*(t.address for t in io), 0] and out.shape == (1, 1, 12, 16) and out.topology == x[0].topology
    # Other tensors: the kept program with their addresses. Another form: another program
    y = given(4, 3, 1000)
    head_sample.rows(*y, B=4, R=3, K=2, probe=True)
    assert len(library.built) == 1 and library.ran[-1][1][0][:5] == [1000, 1008, 1016, 1024, 1032]
    head_sample.rows(*y, B=4, R=3, K=2)
    head_sample.rows(*given(4, 3, columns=160), B=4, R=3, K=2)  # never a core without a tile
    assert [(b[1]["PROBES"], b[1]["CORES"]) for b in library.built[1:]] == [(0, 64), (0, 5)] and sampler_rust.RAN["sample"] == {"rust": 4, "cpp": 0, "cpp_because": {}}


def test_residual(library):
    x, (qc, abuf, qbuf, stats) = given(2, 3), (Tensor((1, 1, 1, 64), 200 + 8 * i) for i in range(4))
    more = dict(B=2, R=3, K=2, qc=qc, abuf=abuf, qbuf=qbuf, stats=stats)
    out = head_sample.residual(*x, **more, qbase=4)
    ((source, constants, tensors, _, shared),) = library.built
    assert source == rust.RESIDUAL and shared == dict(first_law=4) and constants == dict(LANES=2, ROWS=3, CARDS=2, COLUMNS=131072, CORES=64)
    assert [tensors[n] for n in ("laws", "accepted", "slots", "stats", "out")] == [qc, abuf, qbuf, stats, out] and out.shape == (1, 1, 2, 16)
    # Another lane's place among the laws is only another number
    head_sample.residual(*x, **more, qbase=2)
    assert len(library.built) == 1 and [w[0][-1] for _, w in library.ran] == [4, 2]
    with pytest.raises(AssertionError):
        head_sample.residual(*x, **more, qbase=5)  # behind the last of the 8 laws


def test_drafts_are_kept(library):
    """the second form of rows, each row a draft: its row goes to the qcache, which is written and so among the tensors"""
    x, law = given(4, 1), Tensor((1, 1, 32, 131072), 300)
    more = dict(B=4, R=1, K=2, draft=True, qc=law)
    out = head_sample.rows(*x, **more)
    ((_, constants, tensors, _, shared),) = library.built
    assert (constants["CHAINS"], constants["KEEPS"], constants["PROBES"], constants["DRAFTS"]) == (1, 1, 0, 2)
    assert tensors["laws"] == [law] and shared == dict(first_law=0) and library.ran[0][0] == [*x[:5], *x[5], out, law]
    # A lane alone, whose laws lie elsewhere; drafts that aren't kept (greedy lanes only) are another program
    one = given(1, 1)
    for qbase in (2, 6):
        head_sample.rows(*one, B=1, R=1, K=2, draft=True, qc=law, qbase=qbase)
    assert len(library.built) == 2 and [w[0][-1] for _, w in library.ran] == [0, 2, 6]
    head_sample.rows(*x, B=4, R=1, K=2, draft=True)
    assert library.built[-1][1]["KEEPS"] == 0 and library.built[-1][2]["laws"] == [None]
    assert sampler_rust.RAN["sample"] == {"rust": 4, "cpp": 0, "cpp_because": {}}


def test_what_stays_with_cpp(library, monkeypatch):
    class Cpp(Exception):
        pass

    def cpp(*a, **kw):
        raise Cpp

    monkeypatch.setattr(resid, "noc_coords", lambda mesh: {(0, 0): (1, 2)})
    monkeypatch.setattr(head_sample.fp, "accessor_args", lambda t: [])
    monkeypatch.setattr(ttnn, "CoreRange", lambda *a: a)
    monkeypatch.setattr(ttnn, "CoreRangeSet", list)
    monkeypatch.setattr(head_sample.fp, "reader_kernel", cpp)
    x, one = given(4, 1), Tensor((1, 1, 32, 64), 300)
    with pytest.raises(Cpp):  # the program has a draft for each row but a lane's last one
        head_sample.residual(*given(2, 3), B=2, R=3, K=1, qc=one, abuf=one, qbuf=one, stats=one)
    monkeypatch.setenv(sampler_rust.SWITCH, "argmax,ctl")
    with pytest.raises(Cpp):
        head_sample.rows(*x, B=4, R=1, K=2)
    assert not library.built and sampler_rust.RAN["sample"] == {"rust": 0, "cpp": 2, "cpp_because": {"not one draft for each row but the last": 1}}


def test_the_law_is_that_of_samp_rs():
    """no second copy of the law's numbers, no unsafe code, and the places in the tensors that samp_ctl's kernel has"""
    text = {n: open(p).read() for n, p in (("rows", rust.ROWS), ("residual", rust.RESIDUAL), ("draw", rust.ROWS.replace("rows.rs", "draw.rs")))}
    for n, t in text.items():
        assert "unsafe" not in t.replace("#![forbid(unsafe_code)]", "") and not re.search(r"0x[0-9a-f]{3}|1 << 31|>> 31|1 << 2\d", t, re.I)
        assert n == "draw" or ("#![forbid(unsafe_code)]" in t and '#[path = "../../kernels/samp.rs"]' in t)
    of = lambda t: {k: int(v) for k, v in re.findall(r"^const (\w+): u32 = (\d+);", t, re.M)}  # noqa: E731
    ctl = of(open(rust.ROWS.replace("head_sample", "samp_ctl").replace("rows.rs", "ctl.rs")).read())
    rows, residual = of(text["rows"]), of(text["residual"])
    assert rows["LANE"] == residual["LANE"] == ctl["LANE"] and rows["PICKED"] == ctl["PICKED"] and residual["SLOT"] == ctl["LAW"] and residual["SUM"] == ctl["SUM"]


def test_a_law_is_looked_for_before_its_row_is_read():
    reader = open(rust.RESIDUAL).read().split("k.reader(")[1].split("k.compute(")[0]
    assert reader.index("rejected(") < reader.index("t.laws") and "law.map(|law| r.tiles(b.laws" in reader
