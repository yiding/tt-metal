# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of N49 / B1 (tt/fused/line_gather: the TP2 all-gather inside ar_rows.unshard): the admitted row
window, the link split, the transport-core choice, dsmm.linear asking for the gather exactly when admitted, and
Ops.all_reduce passing the already-gathered rows through (fake mesh / registry; imports ttnn, opens no device)."""

import types

import pytest
import torch

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tests.rust_library import Library  # noqa: E402
from models.demos.blackhole.nc95.tt import dsmm  # noqa: E402
from models.demos.blackhole.nc95.tt import ops as O  # noqa: E402
from models.demos.blackhole.nc95.tt import runtime as R  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import ar_rows, experts_idx, resid, xlayout  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import line_gather as LG  # noqa: E402



def test_admit_window(monkeypatch):
    monkeypatch.setattr(LG, "ENABLED", True)
    assert all(LG.admit(T, 2) for T in range(1, 17))  # decode 1, verify 3, lanes 2 / 6, up to the staging's 16 rows
    assert not LG.admit(17, 2) and not LG.admit(32, 2) and not LG.admit(64, 2)  # 32-row / 64+ forms: ttnn.all_gather
    assert not LG.admit(1, 1) and not LG.admit(1, 4)  # TP2 line only
    assert LG.MAX_ROWS == ar_rows.MAX_ROWS  # every rows-form AR is a candidate; nothing past the rows form


def test_off_switch(monkeypatch):
    monkeypatch.setattr(LG, "ENABLED", False)
    assert not LG.admit(1, 2)


@pytest.mark.parametrize("N,H", [(3072, 6144), (768, 1536), (1024, 2048)])
def test_link_bytes(N, H):
    assert LG.link_bytes(N) == H and H % 64 == 0


def test_link_bytes_rejects_unaligned():
    with pytest.raises(AssertionError):
        LG.link_bytes(3072 + 8)


def _mesh(gx=11, gy=10):
    return types.SimpleNamespace(compute_with_storage_grid_size=lambda: types.SimpleNamespace(x=gx, y=gy))


def test_transport_cores_avoid_producers():
    got = LG.transport_cores(_mesh())
    assert [(c.x, c.y) for c in got] == [(10, 9), (9, 9)]  # bottom row, from the right
    ex = [ttnn.CoreCoord(10, 9), ttnn.CoreCoord(8, 9)]
    got = LG.transport_cores(_mesh(), exclude=ex)
    assert [(c.x, c.y) for c in got] == [(9, 9), (7, 9)]
    assert len({(c.x, c.y) for c in got}) == LG.LINKS


class _Plan:
    n = 3072

    def program_config(self):
        return None


class _Y:
    def __init__(self, T, N=3072):
        self.shape = (1, 1, T, N)


@pytest.mark.parametrize("T,tp,enabled,want", [
    (1, 2, True, True), (3, 2, True, True), (16, 2, True, True),
    (1, 2, False, False),  # NC95_AR_FUSED=0: the N39 unshard, ttnn.all_gather after it
])
def test_dsmm_rows_asks_gather_when_admitted(monkeypatch, T, tp, enabled, want):
    monkeypatch.setattr(LG, "ENABLED", enabled)
    monkeypatch.setattr(R, "tp", lambda: tp)
    monkeypatch.setattr(ttnn, "matmul", lambda *a, **k: _Y(T))
    monkeypatch.setattr(ttnn, "deallocate", lambda *a, **k: None)
    calls = []
    monkeypatch.setattr(ar_rows, "unshard", lambda y, T=None, gather=False: calls.append(gather) or "out")
    assert dsmm.linear(object(), object(), _Plan(), dtype=ttnn.float32, ck=None, xs=object(), rows=True) == "out"
    assert calls == [want]


def _ops(tp=2):
    o = O.Ops.__new__(O.Ops)
    o.tp = tp
    got = []
    o.cc = types.SimpleNamespace(all_gather=lambda x, dim, memory_config: got.append((x, dim)) or "g")
    return o, got


def test_all_reduce_passes_gathered_rows():
    o, got = _ops()
    x = types.SimpleNamespace(layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.float32, shape=(2, 1, 3, 3072))
    assert o.all_reduce(x, parts=True) is x and got == []
    with pytest.raises(AssertionError):
        o.all_reduce(x, parts=False)  # rows parts are summed only by resid.run, gathered or not


def test_all_reduce_still_gathers_local_rows():
    o, got = _ops()
    x = types.SimpleNamespace(layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.float32, shape=(1, 1, 3, 3072))
    assert o.all_reduce(x, parts=True) == "g" and got == [(x, 0)]


def test_page_layout_matches_all_gather():
    """rank r's row t lands on page r*T + t of [2, 1, T, N] row-major: ttnn.all_gather(dim 0)'s layout; link l carries
    bytes [l*H, (l+1)*H) of every row, and producer i's segment (NT tiles = NT*128 bytes of a row) never straddles"""
    T, N, cores = 3, 3072, 8
    seg = (N // cores // 32) * 128
    H = LG.link_bytes(N)
    assert H % seg == 0
    parts = [torch.arange(T * N, dtype=torch.float32).reshape(T, N) + 1e5 * r for r in range(2)]
    out = torch.zeros(2 * T, N)
    for r in range(2):
        for t in range(T):
            for lnk in range(LG.LINKS):
                out[r * T + t, lnk * H // 4:(lnk + 1) * H // 4] = parts[r][t, lnk * H // 4:(lnk + 1) * H // 4]
    assert torch.equal(out.reshape(2, 1, T, N), torch.stack(parts).reshape(2, 1, T, N))
    per_link = [sum(1 for i in range(cores) if (i * seg) // H == lnk) for lnk in range(LG.LINKS)]
    assert per_link == [cores // 2, cores // 2]


class _Tensor:
    """a tensor of the calls below, by name"""

    def __init__(self, name, *shape, **more):
        self.name, self.shape = name, shape
        vars(self).update(more)

    device = staticmethod(lambda: MESH)
    tensor_topology = staticmethod(lambda: None)
    update_tensor_topology = staticmethod(lambda x: None)


MESH = types.SimpleNamespace(compute_with_storage_grid_size=lambda: types.SimpleNamespace(x=11, y=10))
NOC = {(x, y): (x + 1, y + 2) for x in range(11) for y in range(10)}


@pytest.fixture
def exchanges(monkeypatch):
    """the programs that a call makes, without a device: [(the parts of card 0 and 1, semaphores, same)]"""
    lib, record = Library(), lambda **kw: types.SimpleNamespace(**kw)
    lib.classes = dict(Gather=record, HiddenColumn=record, Args=record, Role=types.SimpleNamespace(Owner=lambda **kw: record(owner=True, **kw), Helper=lambda to: record(owner=False)))
    for m in (LG, ar_rows, experts_idx.rust):
        monkeypatch.setattr(m, "helper", lambda: lib)
    monkeypatch.setattr(LG, "_KEPT", type(LG._KEPT)())
    monkeypatch.setattr(LG.fp, "plans_mode", lambda: "on")
    monkeypatch.setattr(LG, "_CARDS", types.SimpleNamespace(get=lambda mesh: lib.cards(mesh)))
    monkeypatch.setattr(resid, "noc_coords", lambda mesh: NOC)
    monkeypatch.setattr(resid, "cores_for", lambda mesh, n: [ttnn.CoreCoord(i % 11, i // 11) for i in range(n)])
    monkeypatch.setattr(ttnn, "allocate_tensor_on_device", lambda shape, *a: _Tensor("staging", *shape))
    monkeypatch.setattr(ttnn, "deallocate", lambda t: lib.ran.append("free " + t.name))
    allocate = lambda shape, *a: _Tensor("out", *shape)  # noqa: E731
    monkeypatch.setattr(ar_rows.F, "allocate", allocate)
    monkeypatch.setattr(LG.fp, "allocate", allocate)
    lib.ran = []
    monkeypatch.setattr(LG.fp, "run_program", lambda io, program: lib.ran.append([t.name for t in io]))
    return lib


def _unshard(monkeypatch, T, N):
    monkeypatch.setattr(ar_rows, "shard_cores", lambda y: ([ttnn.CoreCoord(x, 0) for x in range(8)], (32, N // 8)))
    ar_rows.unshard(_Tensor("y", 1, 1, 32, N, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT), T, gather=True)


def _experts(monkeypatch, T, N=768):
    layout = types.SimpleNamespace(BW=1, KS=1, order=0)
    banked = lambda name, *shape: xlayout.Banked.__new__(xlayout.Banked)  # noqa: E731
    w1, w2 = banked("w1"), banked("w2")
    monkeypatch.setattr(xlayout.Banked, "shape", property(lambda s: s.__dict__["_shape"]), raising=False)
    for w, shape, KS in ((w1, (1, 512, 768, 2048), 1), (w2, (1, 512, 2048, 768), 2)):
        w.__dict__.update(_shape=shape, t=_Tensor("w"), layout=types.SimpleNamespace(**{**vars(layout), "KS": KS}))
    experts_idx.run(_Tensor("latent", 1, 1, T, N), _Tensor("ids"), _Tensor("weights"), w1, w2, 10, 16.0, rows_out=True, gather=True)


@pytest.mark.parametrize("T", [1, 3, 12])
@pytest.mark.parametrize("call,N", [(_unshard, 3072), (_unshard, 768), (_experts, 768)])
def test_both_cards_programs(monkeypatch, exchanges, call, N, T):
    """What the library doesn't check, as it sees only one program at a time: the producers write only their card's half of the pages, each part of
    a row goes to the core that sends it, and as many producers raise a sender's semaphore as it waits for"""
    call(monkeypatch, T, N)
    (((one, two), semaphores, same),) = exchanges.exchanges
    assert same == {"rows": T}
    ends, H = [(10, 9), (9, 9)], LG.link_bytes(N)
    for card, (producer, sender) in enumerate((one, two)):
        assert producer["constants"]["ROWS"] == T and producer["tensors"]["out"] is sender["tensors"]["gathered"]
        assert producer["tensors"]["staging"] is sender["tensors"]["staging"] and tuple(sender["tensors"]["staging"].shape) == (2 * T, H // 4)
        assert (sender["source"], sender["constants"], sender["shared"].rows if hasattr(sender["shared"], "rows") else sender["shared"]["rows"]) == (LG.SEND, {}, T)
        assert semaphores == {LG.READY_SEM: [*[c for c, _ in producer["args"]], *ends]} and not {c for c, _ in producer["args"]} & {*ends}
        got, first_pages = {e: [] for e in ends}, set()
        if call is _unshard:  # out: shared first_page; core i has tiles 0..tiles-1 of its shard
            first_pages.add(producer["shared"]["first_page"])
            wide = producer["shared"]["tiles"] * 128
            writes = [(a.shard * wide, wide, a.gather) for _, a in producer["args"]]
        else:
            owners = [a for _, a in producer["args"] if a.role.owner]
            first_pages |= {a.role.first_page for a in owners}
            writes = [(a.column * 128, 128, a.role.gather) for a in owners]
        assert first_pages == {card * T}  # rows 0..ROWS-1 from there: this card's half
        for at, wide, to in writes:
            link = at // H
            assert (to.first_page, to.ready) == (link * T, NOC[ends[link]]) and at + wide <= (link + 1) * H
            got[ends[link]].append((at, wide))
        assert [x for e in ends for x in sorted(got[e])] == sorted((at, wide) for at, wide, _ in writes) and sum(w for _, w, _ in writes) == N * 4
        args = {c: (a.other, a.ready) for c, a in sender["args"]}
        assert args == {e: (exchanges.Link(i), len(got[e])) for i, e in enumerate(ends)}
    assert exchanges.ran[-1] == "free staging" and exchanges.ran[0][-2:] == ["staging", "out"]


def test_a_program_is_kept_for_each_form(monkeypatch, exchanges):
    """a recording calls it for every layer: the second call renews the program of the first, with its own tensors"""
    for T, N, kept in ((3, 3072, 1), (3, 3072, 1), (1, 3072, 2), (3, 768, 3), (3, 3072, 3)):
        _unshard(monkeypatch, T, N)
        assert exchanges.kept_exchanges == kept
    first, again = (exchanges.exchanges[i][0][0][0]["tensors"] for i in (0, 1))
    assert first["y"] is not again["y"] and first["out"] is not again["out"]
    _experts(monkeypatch, 3)
    _experts(monkeypatch, 3)
    assert exchanges.kept_exchanges == 4
    monkeypatch.setattr(LG.fp, "plans_mode", lambda: "off")
    _experts(monkeypatch, 3)
    assert exchanges.kept_exchanges == 4 and len(exchanges.exchanges) == 8


# ---- stage 2: the experts_idx (MoE latent) gather


def test_xidx_link_split():
    """L = 768: 24 owner column tiles of 128 bytes per row, 12 per link; none straddles"""
    H = LG.link_bytes(768)
    assert H == 1536 and H % 128 == 0
    per_link = [sum(1 for m in range(768 // 32) if (m * 128) // H == lnk) for lnk in range(LG.LINKS)]
    assert per_link == [12, 12]


def test_xidx_transport_cores_outside_experts_cores():
    """experts_idx runs on resid.cores_for(mesh, 96) (row-major from (0, 0)); the transport pair is outside them"""
    cs = [ttnn.CoreCoord(i % 11, i // 11) for i in range(96)]
    got = LG.transport_cores(_mesh(), exclude=cs)
    assert not {(c.x, c.y) for c in got} & {(c.x, c.y) for c in cs}
    assert [(c.x, c.y) for c in got] == [(10, 9), (9, 9)]  # the unshard's pair too (no shared producers there)


@pytest.mark.parametrize("xidx,rows,T,want", [(True, True, 1, True), (True, True, 8, True), (False, True, 1, False),
                                               (True, False, 1, False),
                                               (True, True, 9, True), (True, True, 12, True)])  # N54 S3b: <= 12 rows
def test_moe_asks_xidx_gather(monkeypatch, xidx, rows, T, want):
    from models.demos.blackhole.nc95.tt import moe as M
    from models.demos.blackhole.nc95.tt.fused import experts_idx

    monkeypatch.setattr(LG, "ENABLED", True)
    monkeypatch.setattr(LG, "XIDX", xidx)
    calls = []
    monkeypatch.setattr(experts_idx, "run", lambda *a, rows_out=False, gather=False, **k: calls.append((rows_out, gather)) or "o")
    m = M.MoELayer.__new__(M.MoELayer)
    m.ops = types.SimpleNamespace(tp=2)
    m.k, m.w1, m.w2 = 10, object(), object()
    m.d = types.SimpleNamespace(expert_hidden=4096, latent=768, relu2_clamp=16.0)
    lat = types.SimpleNamespace(shape=(1, 1, T, 768))
    assert m.experts_slots(lat, object(), object(), rows=rows) == "o"
    assert calls == [(rows, want)]


@pytest.mark.parametrize("T", [13, 16])
def test_moe_banked_rows_stay_ungathered(monkeypatch, T):
    """13..16 rows (N54 S3b: 9..12 rows are one experts_idx program, test_moe_asks_xidx_gather): the banked 8-row pieces (experts_idx per piece, TILE, concatenated): never the gather, the rows
    form is not taken either (TILE [1, 1, T, L]), so Ops.all_reduce gathers it (the CCL path)"""
    from models.demos.blackhole.nc95.tt import moe as M
    from models.demos.blackhole.nc95.tt.fused import experts_idx

    monkeypatch.setattr(LG, "ENABLED", True)
    monkeypatch.setattr(LG, "XIDX", True)
    calls = []
    monkeypatch.setattr(experts_idx, "run", lambda *a, rows_out=False, gather=False, **k: calls.append((rows_out, gather)) or "piece")
    monkeypatch.setattr(ttnn, "slice", lambda t, *a, **k: "s")
    monkeypatch.setattr(ttnn, "deallocate", lambda *a, **k: None)
    tile = types.SimpleNamespace(layout=ttnn.TILE_LAYOUT, dtype=ttnn.float32, shape=(1, 1, T, 768))
    monkeypatch.setattr(ttnn, "concat", lambda ts, dim: tile)
    m = M.MoELayer.__new__(M.MoELayer)
    m.ops = types.SimpleNamespace(tp=2)
    m.k, m.w1, m.w2 = 10, object(), object()
    m.d = types.SimpleNamespace(expert_hidden=4096, latent=768, relu2_clamp=16.0)
    out = m.experts_slots(types.SimpleNamespace(shape=(1, 1, T, 768)), object(), object(), rows=True)
    assert out is tile and calls == [(False, False)] * ((T + 7) // 8)
    o = O.Ops.__new__(O.Ops)
    o.tp = 2
    o.f32 = lambda x: x
    got = []
    g = types.SimpleNamespace(shape=(2, 1, O.ccl_rows(T), 768))
    o.cc = types.SimpleNamespace(all_gather=lambda x, dim, memory_config: got.append(dim) or g)
    monkeypatch.setattr(O, "pad_rows", lambda x, Tp: x)
    o.all_reduce(out, parts=True)
    assert got == [0]  # the CCL gather of the TILE parts, not the rows pass-through
