# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of moe_route's Rust kernels (tt/fused/moe_route/rust.py): the forms that they have, who sends which row to which
core, the program plan, the host record, and that tools/route_rust_check.py's comparisons see small errors. The kernels themselves: that tool, on the simulator."""

from types import SimpleNamespace

import pytest
import torch

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tools import route_rust_check as check  # noqa: E402
from models.demos.blackhole.nc95.tt import expert_cache as EC  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import moe_route  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.moe_route import rust  # noqa: E402

def test_forms(monkeypatch):
    form = dict(k=10, experts=512, rows=3)
    assert all(rust.unsupported(**dict(form, rows=n)) is None for n in range(1, 17))
    assert all(rust.unsupported(**dict(form, **x)) for x in (dict(k=8), dict(experts=256), dict(rows=0), dict(rows=17)))
    monkeypatch.setattr(rust, "run", lambda *a, **k: "ran")
    call = lambda rows: moe_route.run(SimpleNamespace(shape=[1, 1, rows, 512]), None, k=10, scale=3.16)  # noqa: E731
    assert call(3) == "ran"
    with pytest.raises(ValueError, match="moe_route: there is no kernel for this form: 17 rows"):
        call(17)


def _kernel():
    """stands for ttnn_rust's kernel: its classes for arguments"""
    return SimpleNamespace(Args=lambda **k: SimpleNamespace(**k), From=SimpleNamespace(Readers=lambda: "readers", Writers=lambda: "writers"))


@pytest.mark.parametrize("rows", range(1, 17))
def test_who_sends_what(rows):
    """each row's core gets the list of each tile once, all from readers or all from writers as its argument says, and
    no processor sends more lines than its buffer has"""
    kernel = _kernel()
    noc = [(100 + r, 7) for r in range(rows)]
    tiles, to_rows = rust.tile_args(kernel, noc, rows=rows), rust.row_args(kernel, rows=rows, entry=2)
    lines, got, cores = -(-rows // 4), {}, 1 if rows <= 2 else 2
    assert [a.tile for a in tiles] == [t for t in range(16) for _ in range(cores)] and all(a.by_reader for a in tiles)
    for a in tiles:
        for who, mine, places in (("readers", a.by_reader, a.to), ("writers", a.by_writer, a.to2)):
            of = [r for r in range(rows) if mine >> r & 1]
            assert mine < 1 << rows and len(of) == len(places) <= lines
            for i, (r, (first, n, place, cores)) in enumerate(zip(of, places)):
                assert (first, n, place, cores) == (i, 1, a.tile, [noc[r]])
                got.setdefault((r, who), []).append(place)
    assert [a.row for a in to_rows] == list(range(rows)) and all(a.entry == 2 for a in to_rows)
    assert got == {(a.row, a.from_): list(range(16)) for a in to_rows}


def test_a_kept_program_for_each_form(monkeypatch):
    """later calls write their tensors into the program of the first; the remap's entry is in the cores' arguments, so another one is another program"""
    from models.demos.blackhole.nc95.tests.rust_library import Library
    from models.demos.blackhole.nc95.tests.test_sample_rust_no_device import MESH, Tensor
    from models.demos.blackhole.nc95.tt.fused import resid, rust_kept

    place = lambda row: (0x613, 3, 4096 + 1728 * row)  # noqa: E731
    lib = Library()
    lib.classes = vars(_kernel())
    monkeypatch.setattr(rust, "helper", lambda: lib)
    monkeypatch.setattr(rust, "PROGRAMS", rust_kept.Programs())
    monkeypatch.setattr(rust.fp, "plans_mode", lambda: "on")
    monkeypatch.setattr(resid, "cores_for", lambda mesh, n: [ttnn.CoreCoord(i % 11, i // 11) for i in range(n)])

    def call(at, entry=0, remap=True, rows=3, sends=None):
        # sends: None for a record in DRAM, or whether the card has places in the host's memory
        t = [Tensor((1, 1, rows, 512), at + 8 * i) for i in range(7)]
        r = SimpleNamespace(table=t[4], lat=t[5], record=t[6] if sends is None else None, row=entry, host=None if sends is None else place) if remap else None
        d = rust.program(*t[:4], scale=1.0, remap=r, mesh=MESH, host=place if sends else None)
        a = [x.address for x in t]
        table, lat, record = a[4:] if remap else (0, 0, 0)
        record = record if sends is None else 0
        assert [x.host for x in lib.own(d, 1).values()] == [place(r) if sends else None for r in range(rows)]
        assert lib.words(d, 0) == a[:2] and lib.words(d, 1) == [table, lat, a[2], a[3], record]
        assert len(lib.own(d, 0)) == 16 * len(rust.shares(rows)) and [x.entry for x in lib.own(d, 1).values()] == [entry] * rows
        return len(lib.built)

    assert [call(0), call(100), call(200, entry=1), call(300), call(400, entry=1)] == [1, 1, 2, 2, 2]
    assert [call(0, remap=False), call(0, rows=1), call(8, remap=False)] == [3, 4, 4]
    # a record for the host: each card has a program of its own
    assert [call(0, sends=True), call(0, sends=False), call(8, sends=True), call(8, sends=False), call(8)] == [5, 6, 6, 6, 6]


def test_the_checks_expected_outputs():
    """`whole` against moe_route's own unpacking and the host's remap"""
    T, g = 3, torch.Generator().manual_seed(1)
    experts = torch.stack([torch.randperm(512, generator=g)[:10] for _ in range(T)])
    w, lat = torch.rand(T, 10, generator=g), torch.randn(T, 768, generator=g).bfloat16()
    table = check.tables()[1]
    out = check.whole(experts, w.view(torch.int32), table[experts].long(), lat)
    ids, ws, lt = moe_route.unpack_record(check.signed(out["record"]), T, 10, 768)
    assert len(out["record"]) == moe_route.record_words(T, 10, 768)
    assert torch.equal(ids, experts) and torch.equal(ws, w) and torch.equal(lt, lat)
    ref_ids, ref_ws = EC.remap_reference(table.reshape(1, 512).numpy(), 0, experts.reshape(-1).numpy(), w.reshape(-1).numpy())
    assert torch.equal(out["ids"], torch.as_tensor(ref_ids).long().flatten())
    assert torch.equal(out["ws"][:30, 0].view(torch.float32), torch.as_tensor(ref_ws).float().flatten())
    assert out["ws"].shape == (32, 32) and not out["ws"][30:].any() and not out["ws"][:, 1:].any()


def test_the_checks_limit_for_weights():
    case = lambda e: {"rust": dict(sum=100 * e**2, n=100, max=e, tied=None)}  # noqa: E731
    assert check.weights([case(6.5e-8)])["ok"] and not check.weights([case(1.2e-7)])["ok"] and not check.weights([case(6.5e-8)], extra=1e-7)["ok"]
