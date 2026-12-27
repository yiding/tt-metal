# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of spec_ctl and samp_ctl in Rust (tt/fused/{spec_ctl,samp_ctl}/rust.py): which tensors and numbers each call gives to
the kernel, when a program is used again, that the places in the shared tensors are those of the C++ kernels, and that the check's inputs
have the cases it is there for. The kernels themselves: tools/ctl_rust_check.py, on the simulator or a card."""

import re
from types import SimpleNamespace

import numpy as np
import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tools import ctl_rust_check as check  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import samp_ctl, sampler_rust, spec_ctl  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.moe_route import rust as route  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.samp_ctl import rust as samp  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.spec_ctl import rust as spec  # noqa: E402

MESH, CORE = SimpleNamespace(id=lambda: 0), ttnn.CoreCoord(3, 4)


class Library:
    """ttnn_rust: a program with its words, those of the tensors and then the shared ones"""

    def __init__(self):
        flat = lambda t: [x for v in t.values() for x in (v if isinstance(v, list) else [v])]  # noqa: E731
        self.built, self.given = [], []
        self.words = lambda _, t, shared: (self.given.append((t, shared)), ([2] * len(flat(t)), [*(0 if x is None else x.address for x in flat(t)), *map(int, shared.values())]))[1]
        self.safe_program = SimpleNamespace(tensor_args=self.words)

    def kernel(self, source, **constants):
        def program(tensors, cores, shared):
            self.built.append((source, constants, cores))
            common = self.words(None, tensors, shared)[1]
            return SimpleNamespace(kernels=[SimpleNamespace(common_runtime_args=list(common)) for _ in range(3)], cbs=[], semaphores=[], custom_program_hash=len(self.built))

        return SimpleNamespace(KERNEL={}, constants=constants, program=program)


class Tensor:
    def __init__(self, address, rows=12):
        self.address, self.shape = address, (2, 1, rows, 2)

    def buffer_address(self):
        return self.address


@pytest.fixture
def library(monkeypatch):
    lib, lib.ran = Library(), []
    monkeypatch.setattr(sampler_rust, "RAN", {n: {"rust": 0, "cpp": 0, "cpp_because": {}} for n in sampler_rust.PARTS})
    monkeypatch.setenv(sampler_rust.SWITCH, "ctl")
    monkeypatch.setattr(sampler_rust, "helper", lambda: lib)
    monkeypatch.setattr(route, "PLANS", route.fp.MeshCache())
    monkeypatch.setattr(route.fp, "plans_mode", lambda: "on")
    monkeypatch.setattr(route.fp, "run_program", lambda io, d: lib.ran.append((io, [list(k.common_runtime_args) for k in d.kernels])))
    monkeypatch.setattr(ttnn, "ProgramDescriptor", lambda **kw: SimpleNamespace(**kw))
    return lib


@pytest.fixture
def address():
    return iter(range(1000, 9000, 8))


def decoder(address, B=4, R=3, emb=True):
    """a Ctl and its SampCtl without a device"""
    new, c, s = (lambda: Tensor(next(address))), object.__new__(spec_ctl.Ctl), object.__new__(samp_ctl.SampCtl)
    vars(c).update(mesh=MESH, B=B, R=R, k=R - 1, core=CORE, emb=emb, drafts=new(), abuf=new(), rec=new(),
                   **{n: [new() for _ in range(B)] for n in ("p_i", "onehot", "cpos_f", "cpos_i")})
    if emb:
        vars(c).update(idx_d=new(), idx_c=new(), idx_v=new(), vpos_f=[new() for _ in range(B)], vpos_i=[[new() for _ in range(R)] for _ in range(B)])
    vars(s).update(ctl=c, mesh=MESH, B=B, R=R, k=R - 1, tp=2, core=CORE, sp=new(), qbuf=new(), qbase=6)
    return c, s


def test_spec_ctl(library, address):
    c, _ = decoder(address)
    pair = Tensor(8)
    c.accept(pair)
    ((source, constants, cores),) = library.built
    assert source == spec.KERNEL and constants == dict(LANES=4, ROWS=3, CARDS=2, EMBEDS=1) and cores == [((3, 4), {})]
    tensors, shared = library.given[-1]
    assert shared == dict(step=0, moves=False)
    assert tensors["pairs"] is pair and tensors["position"] == c.p_i and tensors["chosen"] == c.onehot and tensors["chain"] == c.cpos_i and tensors["chain_tile"] == c.cpos_f
    assert (tensors["drafts"], tensors["accepted"], tensors["record"]) == (c.drafts, c.abuf, c.rec)
    assert (tensors["draft_ids"], tensors["chain_ids"], tensors["verify_ids"]) == ([c.idx_d], [c.idx_c], [c.idx_v])
    assert tensors["next"] == [t for v in c.vpos_i for t in v] and tensors["next_tile"] == c.vpos_f  # lane after lane, as the kernel counts
    # All calls: one program, with other numbers at the end
    pair.shape = (2, 1, 4, 2)
    c.pick(pair, bump=False)
    c.pick(pair, bump=True)
    c.advance(pair)
    assert len(library.built) == 1 and [words[0][-2:] for _, words in library.ran] == [[0, 0], [1, 0], [1, 1], [2, 0]]
    io, words = library.ran[0]
    assert {t.address for t in io} == set(words[0][:-2]) and words[0] == words[1] == words[2] and sampler_rust.RAN["ctl"] == {"rust": 4, "cpp": 0, "cpp_because": {}}


def test_samp_ctl(library, address):
    c, s = decoder(address)
    drawn, more = Tensor(8), Tensor(16)
    s.accept(drawn)
    s.pick(drawn, more)
    s.final(drawn, more)
    ((source, constants, cores),) = library.built
    assert source == samp.KERNEL and constants == dict(LANES=4, ROWS=3, CARDS=2, EMBEDS=1) and cores == [((3, 4), {})]
    assert [words[0][-2:] for _, words in library.ran] == [[0, 6], [1, 6], [2, 6]] and [words[0][:2] for _, words in library.ran] == [[8, 0], [8, 16], [8, 16]]
    assert more not in library.ran[0][0] and more in library.ran[1][0]
    tensors, _ = library.given[-1]
    assert (tensors["params"], tensors["laws"], tensors["drafts"], tensors["accepted"], tensors["record"]) == (s.sp, s.qbuf, c.drafts, c.abuf, c.rec)
    assert (tensors["position"], tensors["chosen"], tensors["chain"], tensors["chain_tile"]) == (c.p_i, c.onehot, c.cpos_i, c.cpos_f)


def test_without_embeddings_and_other_decoders(library, address):
    c, s = decoder(address, 1, 4, emb=False)
    c.accept(Tensor(8, 4))
    s.accept(Tensor(8, 4))
    tensors, _ = library.given[0]
    assert tensors["next"] == [None] * 4 and tensors["next_tile"] == tensors["draft_ids"] == tensors["chain_ids"] == tensors["verify_ids"] == [None]
    assert None not in library.ran[0][0] and [b[1] for b in library.built] == [dict(LANES=1, ROWS=4, CARDS=2, EMBEDS=0)] * 2
    other, _ = decoder(address, 1, 4, emb=False)
    other.accept(Tensor(24, 4))
    assert len(library.built) == 2  # the same form: the kept program with this decoder's tensors
    decoder(address, 1, 3, emb=False)[0].accept(Tensor(8, 3))
    assert len(library.built) == 3


def test_the_places_are_those_of_the_cpp_kernels():
    text = {n: open(m.KERNEL).read() for n, m in (("spec", spec), ("samp", samp))}
    cpp = {n: open(m.KERNEL.replace(".rs", ".cpp")).read() for n, m in (("spec", spec), ("samp", samp))}
    for n, t in text.items():
        of = {k: int(v) for k, v in re.findall(r"^const (\w+): u32 = (\d+);", t, re.M)}
        assert [of[k] for k in ("PICKED", "ACCEPTED", "PICKS")] == [31, 32, 48]
        assert "dr[31]" in cpp[n] and "rc[32 + l]" in cpp[n] and "rc[48 + l * K + n]" in cpp[n]
        assert "#![forbid(unsafe_code)]" in t and '#[path = "../../kernels/samp.rs"]' in t
        assert not re.search(r"0x7f|1 << 31|>> 31", t, re.I)  # no second copy of the numbers' order
    of = {k: int(v) for k, v in re.findall(r"^const (\w+): u32 = (\d+);", text["samp"], re.M)}
    assert (of["ACCEPT"], of["PICK"], of["FINAL"], of["LANE"], of["LAW"], of["TOKEN"], of["SUM"], of["WEIGHT"], of["OF_DRAFT"]) == (0, 1, 2, 16, 8, 1, 2, 4, 6)
    assert not re.search(r"0x[0-9a-f]{5}", text["samp"], re.I)


# ---------------------------------------------------------------- the check's inputs and its judge


def test_forms():
    f = list(check.forms([1, 2, 3, 4], [2, 3]))
    assert (4, 2, True, 2, None) in f and (2, 3, True, 2, None) in f and (1, 2, True, 2, 3) in f and not any(B * k > 8 or B * (k + 1) > 16 for B, k, *_ in f)
    assert {x[0] for x in f} == {1, 2, 3, 4} and {x[3] for x in f} == {1, 2}


def test_inputs():
    g = np.random.default_rng(0)
    pairs = [check.made_pairs(g, 2, 12) for _ in range(20)]
    bits = np.concatenate([p.view(np.uint32)[..., 0].reshape(2, -1) for p in pairs], 1)
    assert (bits[0] == bits[1]).sum() > 10 and set(check.LOGITS.tolist()) == set(np.unique(bits).tolist())
    whole = lambda x: x[..., 0].astype(np.uint64) + (x[..., 1].astype(np.uint64) << np.uint64(24))  # noqa: E731
    rows = np.concatenate([check.made_rows(g, 2, 12) for _ in range(20)], 2)[:, 0]
    s, w, d = whole(rows[..., 2:4]), whole(rows[..., 4:6]), whole(rows[..., 6:8])
    assert (w <= s).all() and (d.sum(0) <= s.max(0)).all() and w.max() <= 1 << 29 and s.max() > 1 << 40
    assert ((s == 0).all(0)).any() and ((s == 0).any(0) & (s > 0).any(0)).any() and (rows[..., 1] == np.round(rows[..., 1])).all()
    laws = np.array([check.made_laws(g) for _ in range(20)], np.uint64).reshape(-1, 8)
    assert 0 < laws[:, 0].sum() < len(laws) and (laws < 1 << 32).all()
    drafts = [d for _ in range(50) for d in check.made_drafts(g, [[5, 6, 7]] * 4, 2)]
    assert [5, 6] in drafts and any(d[0] == 5 and d[1] != 6 for d in drafts) and any(d[0] != 5 for d in drafts) and any(check.NO_TOKEN in d for d in drafts)


def test_judge():
    a = {"x": np.zeros(4, np.int64), "y": np.arange(3)}
    assert check.differ(a, {k: v.copy() for k, v in a.items()}) == []
    assert check.differ(a, {**a, "y": np.array([0, 1, 3])}) == ["y"]
    assert check.differ({"x": a["x"]}, a) == ["y"]
