# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Rubbish in rows that nobody reads (tools/unused_rows.py), without a card: what is planted and looked at when, what the checks notice, and that nothing of it
is in the served code."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tools import unused_rows as U  # noqa: E402
from models.demos.blackhole.nc95.tools import unused_rows_check as C  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import experts_idx as XI, l1_fill, line_gather as LG, moe_grouped as MG  # noqa: E402


@pytest.fixture
def log(monkeypatch):
    log = []
    monkeypatch.setattr(MG, "gemm", lambda *a, clamp, **kw: log.append("gemm"))
    monkeypatch.setattr(MG, "combine", lambda *a, **kw: log.append("combine"))
    monkeypatch.setattr(XI, "run", lambda lat: log.append("experts") or "out")
    monkeypatch.setattr(XI.rust, "program", lambda tensors, cs: SimpleNamespace(cbs=[SimpleNamespace(total_size=cs)]))
    monkeypatch.setattr(MG.rust, "program", lambda name, tensors: log.append(("program", name)) or "program")
    monkeypatch.setattr(l1_fill, "fill", lambda mesh, n, pattern: log.append(("l1", n, pattern)))
    monkeypatch.setattr(U.UnusedRows, "cbs_of", staticmethod(lambda cbs, cores=None: ([(i, c.total_size, cores or "all") for i, c in enumerate(cbs)], {"out": 0})))
    monkeypatch.setattr(U.UnusedRows, "launch", lambda self, name, tensors, constants, shared, cores: log.append((name, shared, constants["TOKENS"])))
    monkeypatch.setattr(U.UnusedRows, "fill", lambda self, x, what, first=0: log.append((what, x, first)) or self.stats.update({what: self.stats[what] + 1}))
    monkeypatch.setattr(U.UnusedRows, "count_rows", lambda self, place, x, d: log.append(("count", place, x)))
    monkeypatch.setattr(U.UnusedRows, "count_buffers", lambda self, mesh, rows: log.append(("count", "buffers", rows)))
    return log


def call():
    d = SimpleNamespace(geo=SimpleNamespace(cap_rows=8512, cap_tiles=266, tokens=40), sorted_tokens="tokens")
    for name in ("count", "expert", "map"):
        MG.rust.program(name, dict(sorted="tokens"))
    MG.gemm("lat", d, "rl", "w1", "w2", "sorted", clamp=16.0)
    MG.combine("sorted", d, "out")
    return XI.run(SimpleNamespace(device=lambda: "mesh", shape=[1, 1, 3, 768]))


def test_what_is_planted_when(log):
    module = lambda: (MG.gemm, MG.combine, MG.rust.program, XI.run, XI.rust.program, XI.rust.gather, LG.launch, LG.fp.run_program, XI.rust.SOURCE)  # noqa: E731
    before = module()
    plant = U.UnusedRows(float("nan")).install()
    assert call() == "out"
    counts = [("count", "sorted", "sorted"), ("count", "tokens", "tokens")]
    first = [("program", "count"), ("program", "expert"), ("token fills", "tokens", 0), ("program", "map"), ("sorted fills", "sorted", 0), "gemm"]
    last = [("l1", U.L1_BYTES, 0x7FC00000), "experts", ("count", "buffers", 3)]
    assert log == [*first, "combine", *counts, *last]
    assert plant.stats["sorted fills"] == plant.stats["token fills"] == plant.stats["buffer fills"] == 1 and plant.stats["leaks"] == 0
    XI.rust.program(dict(latent=SimpleNamespace(shape=[1, 1, 3, 768])), 1000)
    assert plant.stats["largest buffers"] == 1000 and plant.buffers == {3: (1000, {"out": (0, 0)})}
    with pytest.raises(RuntimeError):  # then the fill wouldn't reach all of the buffers
        XI.rust.program(dict(latent=SimpleNamespace(shape=[1, 1, 3, 768])), U.L1_BYTES + 1)
    plant.remove()
    assert module() == before

    leaks = [("rows_leak", {"page": 8511, "tokens": 265, "row": 39}, i) for i in (0, 1)]
    for read, leak, more, found in ((("sorted", "tokens"), None, [], leaks), ((), "sorted", [("sorted fills", "sorted", 8511)], leaks[:1]), ((), "tokens", [("token fills", "tokens", 265)], leaks[1:])):
        del log[:]
        plant = U.UnusedRows(float("nan"), read, leak).install()
        call()
        plant.remove()
        assert log == [*first, *more, "combine", *found, *counts, *last]
    del log[:]
    plant = U.UnusedRows(None).install()  # only looks
    call()
    plant.remove()
    assert not {x[0] for x in log} & {"token fills", "sorted fills", "l1", "rows_leak"} and [x for x in log if x[0] == "count"] == [*counts, ("count", "buffers", 3)]
    with pytest.raises(AssertionError):
        U.UnusedRows(None, (), "elsewhere")


def test_the_buffers_of_the_form_with_the_gather(log, monkeypatch):
    """line_gather puts that program together, for both cards and with the senders: the tool looks at the programs that are launched"""
    cs, latent = [(0, 0), (1, 0)], dict(latent=SimpleNamespace(shape=[1, 1, 3, 768]))
    part = lambda size, *on: SimpleNamespace(total_size=size, core_ranges=SimpleNamespace(contains=lambda c: c in on, num_cores=lambda: len(on)))  # noqa: E731
    program = lambda size: [(card, SimpleNamespace(cbs=[part(8192, *cs, (9, 9)), part(size, *cs), part(70, (9, 9))])) for card in (0, 1)]  # noqa: E731
    monkeypatch.setattr(XI.rust, "gather", lambda tensors, cs, clamp, links: "producer")
    monkeypatch.setattr(LG.fp, "run_program", lambda io, d: log.append("started") or "out")
    monkeypatch.setattr(LG, "launch", lambda io, producer: LG.fp.run_program(io, producer))
    start = LG.fp.run_program
    plant = U.UnusedRows(float("nan")).install()
    try:
        assert LG.launch([], program(10**9)) == "out" and plant.buffers == {}  # unshard's: not looked at
        assert XI.rust.gather(latent, cs, 16.0, []) == "producer"
        assert LG.launch([], program(1000)) == "out" and plant.buffers == {3: (cs, {"out": (0, 2)})} and plant.stats["largest buffers"] == 9192
        assert LG.launch([], program(10**9)) == "out" and LG.fp.run_program is start  # and the next one is unshard's again
        started = log.count("started")
        XI.rust.gather(latent, cs, 16.0, [])
        with pytest.raises(RuntimeError):  # before it runs
            LG.launch([], program(U.L1_BYTES + 1))
        assert log.count("started") == started and LG.fp.run_program is start
        for wrong in ([part(8, *cs), part(8, *cs, (9, 9))], [part(8, cs[0])]):  # another order in L1, or a buffer on some of the cores
            with pytest.raises(RuntimeError, match="cores of its parts"):
                plant.on(wrong, cs)
    finally:
        plant.remove()


def test_the_planted_read_of_the_buffers_is_a_copy_of_the_served_kernel(tmp_path):
    served = XI.rust.SOURCE
    text = open(served).read()
    paths = {}
    for leak in (None, "buffers"):
        plant = U.UnusedRows(None, ("buffers",), leak).install()
        paths[leak] = XI.rust.SOURCE
        plant.remove()
        assert XI.rust.SOURCE == served and "models/" not in paths[leak]
    read, unfilled = (open(paths[x]).read() for x in (None, "buffers"))
    assert read.count("let of = if found") == 2 and "const FILLED: u32 = 32;" in read and "const FILLED: u32 = LIVE;" in unfilled
    assert read.replace("FILLED: u32 = 32;", "FILLED: u32 = LIVE;") == unfilled and open(served).read() == text
    other = tmp_path / "experts_idx.rs"
    other.write_text(text.replace("const FILLED", "const FULL"))
    with pytest.raises(RuntimeError, match="FILLED"):  # a kernel that has changed: no copy that plants nothing
        U.experts_source(str(other), True)


@pytest.mark.parametrize("rows", [1, 3, 12])
def test_the_copy_is_a_kernel_with_the_same_buffers(rows):
    ttnn_rust = pytest.importorskip("ttnn_rust")
    kernels = [ttnn_rust.kernel(s, ROWS=rows, FORM=XI.rust.GATHER, CLAMP=0x41800000, WEIGHT_BITS=4) for s in (XI.rust.SOURCE, *(U.experts_source(XI.rust.SOURCE, x) for x in (False, True)))]
    assert kernels[0].KERNEL["buffers"] == kernels[1].KERNEL["buffers"] == kernels[2].KERNEL["buffers"]


def test_served_code_has_nothing_of_it():
    import pathlib

    root = pathlib.Path(MG.__file__).resolve().parents[2]
    for f in [*root.rglob("*.py"), *root.rglob("*.rs"), *root.rglob("*.cpp")]:
        text = f.read_text()
        assert not any(x in text for x in ("unused_rows", "rows_leak", "rows_count", "buffers_count")), f


def test_where_the_buffers_are():
    cbs = [(5, 100, "a"), (2, 8192, "a"), (7, 4096, "a")]
    assert U.places_of(cbs, {"x": 2, "y": 7}) == {"x": (128, 2), "y": (8320, 1)}
    for other, wanted in ((cbs, {"x": 3}), ([*cbs, (9, 64, "b")], {"x": 2})):
        with pytest.raises(RuntimeError):
            U.places_of(other, wanted)


def right():
    return {"sorted": {"launches": 9, "numbers": {"all": [768, 0, 0]}}, "tokens": {"launches": 9, "numbers": {"all": [32, 0, 0]}}, "buffers": {"launches": 9, "numbers": {b: [90, 0, 7] for b in U.BUFFERS}},
            "host": {"launches": 9, "numbers": {"all": [60, 0, 5]}}}


def test_what_the_count_says():
    assert U.wrong(right()) == [] and len(U.wrong({})) == 4
    for place, name in (("sorted", "all"), ("tokens", "all"), ("host", "all"), ("buffers", "out")):
        for at, value in ((0, 0), (1, 5)):  # nothing seen, or rubbish
            x = right()
            x[place]["numbers"][name][at] = value
            assert U.wrong(x)
        assert U.wrong(x, place) == [] and U.wrong(right(), place) and U.wrong(x, "sorted" if place != "sorted" else "tokens")
    x = right()
    x["buffers"]["numbers"]["ranked"][2] = 0  # no numbers in the rows before: not the buffer
    assert U.wrong(x)


def test_what_the_check_notices():
    base, tail, none = np.zeros((4, 768), np.int32), np.zeros((2, 768), np.int32), np.full((3, 32), C.NONE)
    one, rubbish, token = base.copy(), tail.copy(), none.copy()
    one[3], rubbish[1], token[2] = 5, 5, 5
    seen = lambda a, b: {"sorted": {"launches": 1, "numbers": {"all": [1536, a, 0]}}, "tokens": {"launches": 1, "numbers": {"all": [96, b, 0]}}}  # noqa: E731
    for name in ("nan", "inf", "3e38"):
        assert C.judge(name, base, base, tail, none, seen(0, 0)) is None
        for bad in ((one, tail, none, seen(0, 0)), (base, rubbish, none, seen(768, 0)), (base, tail, token, seen(0, 32)), (base, tail, none, seen(1, 0)), (base, tail[:1], none, seen(0, 0)), (base, tail[:0], none, seen(0, 0))):
            assert C.judge(name, base, *bad)
    assert C.judge("sorted", base, one, rubbish, none, seen(768, 0)) is None and C.judge("tokens", base, one, tail, token, seen(0, 32)) is None
    for bad in ((base, rubbish, none, seen(768, 0)), (one, tail, none, seen(0, 0)), (one, rubbish, none, seen(0, 0)), (one, rubbish, token, seen(768, 32))):
        assert C.judge("sorted", base, *bad)


def test_the_hosts_rows_of_a_short_pass():
    import torch

    cards = [torch.zeros(6, 4), torch.zeros(6, 4)]
    cards[0][2:5] = 7.0
    assert U.outside(cards, 2, 5) == (3 * 4 + 6 * 4, 0) and U.outside(cards, 2, 6) == (2 * 4 + 6 * 4, 0)
    for card, row in ((0, 1), (0, 5), (1, 3)):
        x = [c.clone() for c in cards]
        x[card][row, 3] = float("nan")
        assert U.outside(x, 2, 5)[1] == 1
    assert U.outside(cards, 3, 5)[1] == 4 and U.outside(cards, 2, 4)[1] == 4


def test_a_short_pass_is_looked_at_and_left_as_it_was(log, monkeypatch):
    """Rubbish in the host's buffers before the read and on the cards before the write; then the rows on the cards are looked at"""
    import torch

    from models.demos.blackhole.nc95.tt import short_pass as SP

    class Rows:
        def __init__(self, x):
            self.x, self.shape = x, x.shape

        def device(self):
            return "mesh"

    out = Rows(torch.zeros(2, 1, 4, 3))
    form = SimpleNamespace(F=4, latent=3, ids=np.zeros(4, np.int32), weights=np.zeros(8, np.float32), lat=torch.zeros(4, 3), rows=torch.zeros(4, 3), out=out)
    layer = SimpleNamespace(form=form, front=1, real=3)

    def finish(layer):
        assert out.x.isnan().all()  # what the write has to replace
        form.rows[1:3] = 2.0
        out.x = torch.stack([form.rows.clone(), torch.zeros(4, 3)])[:, None]

    monkeypatch.setattr(SP.Layer, "start", lambda layer, *a: log.append(("start", bool(np.isnan(form.weights).all() and form.lat.isnan().all() and (form.ids == -1).all()))))
    monkeypatch.setattr(SP.Layer, "finish", finish)
    t = pytest.importorskip("ttnn")
    monkeypatch.setattr(t, "from_torch", lambda x, **kw: x)
    monkeypatch.setattr(t, "copy_host_to_device_tensor", lambda x, to: setattr(to, "x", x.clone()))
    monkeypatch.setattr(t, "ReplicateTensorToMesh", lambda mesh: None)
    monkeypatch.setattr(t, "ShardTensorToMesh", lambda mesh, dim: None)
    monkeypatch.setattr(t, "get_device_tensors", lambda t: list(t.x))
    monkeypatch.setattr(t, "to_torch", lambda x: x)
    before = SP.Layer.start, SP.Layer.finish
    for leak, bad in ((None, 0), ("host", 3)):
        plant = U.UnusedRows(float("nan"), (), leak).install()
        SP.Layer.start(layer, "idx", "routing", "latent")
        SP.Layer.finish(layer)
        plant.remove()
        assert log.pop() == ("start", True) and plant.counts() == {"host": {"launches": 1, "numbers": {"all": [6 + 12, bad, 6]}}} and plant.stats["host fills"] == 1
    assert (SP.Layer.start, SP.Layer.finish) == before
