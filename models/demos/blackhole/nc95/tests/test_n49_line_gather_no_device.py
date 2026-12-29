# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of N49 / B1 (tt/fused/line_gather: the TP2 all-gather inside ar_rows.unshard): the admitted row
window, the link split, the transport-core choice, dsmm.linear asking for the gather exactly when admitted, and
Ops.all_reduce passing the already-gathered rows through (fake mesh / registry; imports ttnn, opens no device)."""

import importlib.util
import types

import pytest
import torch

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tests.rust_library import Library  # noqa: E402
from models.demos.blackhole.nc95.tools import ar_pages  # noqa: E402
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
    n, spread = 3072, False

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
    x = types.SimpleNamespace(layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.float32, shape=ar_rows.pages(2, 3, 3072))
    assert o.all_reduce(x, parts=True) is x and got == []
    with pytest.raises(AssertionError):
        o.all_reduce(x, parts=False)  # rows parts are summed only by resid.run, gathered or not


def test_all_reduce_still_gathers_local_rows():
    o, got = _ops()
    x = types.SimpleNamespace(layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.float32, shape=ar_rows.pages(1, 3, 3072))
    assert o.all_reduce(x, parts=True) == "g" and got == [(x, 0)]


def test_page_layout_matches_all_gather():
    """experts_idx's rows (for unshard's pages: test_both_cards_programs_of_unshard): rank r's row t lands on page r*T + t of [2, 1, T, N] row-major: ttnn.all_gather(dim 0)'s layout; link l carries
    bytes [l*H, (l+1)*H) of every row, and producer i's segment (NT tiles = NT*128 bytes of a row) never straddles"""
    T, N, cores = 3, 768, 24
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
    monkeypatch.setattr(experts_idx.rust, "_GATHER_ARGS", type(LG._KEPT)())
    monkeypatch.setattr(R, "_PRE_CLOSE", {})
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


def _unshard(monkeypatch, T, N, cores=8):
    monkeypatch.setattr(ar_rows, "shard_cores", lambda y: ([ttnn.CoreCoord(x % 8, x // 8) for x in range(cores)], (32, N // cores)))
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
def test_both_cards_programs(monkeypatch, exchanges, T):
    """What the library doesn't check, as it sees only one program at a time: the producers write only their card's half of the pages, each part of
    a row goes to the core that sends it, and as many producers raise a sender's semaphore as it waits for"""
    N = 768
    _experts(monkeypatch, T, N)
    (((one, two), semaphores, same),) = exchanges.exchanges
    assert same == {"rows": T}
    ends, H = [(10, 9), (9, 9)], LG.link_bytes(N)
    for card, (producer, sender) in enumerate((one, two)):
        assert producer["constants"]["ROWS"] == T and producer["tensors"]["out"] is sender["tensors"]["gathered"]
        assert producer["tensors"]["staging"] is sender["tensors"]["staging"] and tuple(sender["tensors"]["staging"].shape) == (2 * T, H // 4)
        assert (sender["source"], sender["constants"], sender["shared"].rows if hasattr(sender["shared"], "rows") else sender["shared"]["rows"]) == (LG.SEND, {}, T)
        assert semaphores == {LG.READY_SEM: [*[c for c, _ in producer["args"]], *ends]} and not {c for c, _ in producer["args"]} & {*ends}
        got, first_pages = {e: [] for e in ends}, set()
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


@pytest.mark.parametrize("T", [1, 3, 12, 16])
@pytest.mark.parametrize("cores", [8, 16])  # shards of 12 and 6 tiles, as the model's products have
def test_both_cards_programs_of_unshard(monkeypatch, exchanges, cores, T):
    """The same for unshard, whose rows for the senders are pieces of 6 tiles: 8 for each link, whatever T is. Every number's way: from its shard to the page of its own card, to the staging, and
    from there to the other card's page as send_rows.rs sends it (page card * 8 + row, byte link * a piece). Both cards then have both parts in the order of tools/ar_pages.py"""
    N, tiles, h, piece = 3072, 96 // cores, 8, 6 * 32 * T
    _unshard(monkeypatch, T, N, cores)
    ((parts_, semaphores, same),) = exchanges.exchanges
    ends = [(10, 9), (9, 9)]
    assert same == {"rows": h}
    x = torch.arange(2 * T * N).reshape(2, 1, T, N)
    out, staged = torch.full((2, 2 * h, 2 * piece), -1), torch.full((2, 2 * h, piece), -1)  # by card
    for card, (producer, sender) in enumerate(parts_):
        assert producer["constants"] == {} and producer["shared"] == dict(live=T, tiles=tiles, part=card, parts=2, rows=h) and producer["compute"] is None
        assert (sender["source"], sender["constants"], sender["shared"]) == (LG.SEND, {}, {"rows": h})
        assert producer["tensors"]["out"] is sender["tensors"]["gathered"] and tuple(producer["tensors"]["out"].shape) == ar_rows.pages(2, T, N) == (2, 1, h, 2 * piece)
        assert producer["tensors"]["staging"] is sender["tensors"]["staging"] and tuple(sender["tensors"]["staging"].shape) == (2 * h, piece)
        assert semaphores == {LG.READY_SEM: [*[c for c, _ in producer["args"]], *ends]} and not {c for c, _ in producer["args"]} & {*ends}
        raised = {e: 0 for e in ends}
        for _, a in producer["args"]:
            raised[next(e for e in ends if NOC[e] == a.ready)] += 1
            for first in range(a.shard * tiles, (a.shard + 1) * tiles, 6):  # unshard.rs, with `place` of the library
                block = torch.cat([x[card, 0, :, 32 * t + 16 * side:32 * t + 16 * side + 16].reshape(-1) for t in range(first, first + 6) for side in (0, 1)])
                page, at = card * h + first // 6 % h, first // (6 * h) * piece
                assert (out[card, page, at:at + piece] == -1).all() and (staged[card, first // 6] == -1).all()
                out[card, page, at:at + piece] = block
                staged[card, first // 6] = block
                assert NOC[ends[first // 6 // h]] == a.ready  # the core that has this page of the staging: shards of h pages
        args = {c: (a.other, a.ready) for c, a in sender["args"]}
        assert args == {e: (exchanges.Link(i), raised[e]) for i, e in enumerate(ends)}
    for card in range(2):
        for link in range(2):
            for row in range(h):
                to = out[1 - card, card * h + row, link * piece:(link + 1) * piece]
                assert (to == -1).all()
                to[:] = staged[card, link * h + row]
    assert all(torch.equal(out[card].reshape(ar_rows.pages(2, T, N)), ar_pages.to_pages(x)) for card in range(2))
    assert exchanges.ran[-1] == "free staging" and exchanges.ran[0] == ["y", "staging", "out"]


def test_unshard_refuses_other_shards(monkeypatch, exchanges):
    """a core writes whole pieces of 6 tiles, for one link"""
    for cores in (32, 2 * 96, 1):  # 3 tiles; half a tile; all 96, for both links
        with pytest.raises(AssertionError):
            _unshard(monkeypatch, 3, 3072, cores)
    assert not exchanges.exchanges


def test_a_program_is_kept_for_each_form(monkeypatch, exchanges):
    """a recording calls it for every layer: the second call renews the program of the first, with its own tensors. unshard has one for all rows"""
    for T, cores, kept in ((3, 8, 1), (3, 8, 1), (1, 8, 1), (16, 8, 1), (3, 16, 2), (3, 8, 2)):
        _unshard(monkeypatch, T, 3072, cores)
        assert exchanges.kept_exchanges == kept
    first, again = (exchanges.exchanges[i][0][0][0]["tensors"] for i in (0, 1))
    assert first["y"] is not again["y"] and first["out"] is not again["out"]
    _experts(monkeypatch, 3)
    _experts(monkeypatch, 3)
    assert exchanges.kept_exchanges == 3
    monkeypatch.setattr(LG.fp, "plans_mode", lambda: "off")
    _experts(monkeypatch, 3)
    assert exchanges.kept_exchanges == 3 and len(exchanges.exchanges) == 9


# ---- the cores' arguments of experts_idx's form with the gather are made once for each form

XR = experts_idx.rust
CORES, ENDS = [ttnn.CoreCoord(i % 11, i // 11) for i in range(96)], [ttnn.CoreCoord(10, 9), ttnn.CoreCoord(9, 9)]
SWAPPED = [CORES[1], CORES[0], *CORES[2:]]


def _gather(rows=3, cores=CORES, links=ENDS, clamp=16.0, mesh=MESH):
    """the producers' arguments of card 0 and 1"""
    latent = _Tensor("latent", 1, 1, rows, 768)
    latent.device = lambda: mesh
    part, at, ends = XR.gather(dict(latent=latent), cores, clamp, links)
    assert (at, ends) == tuple(tuple((c.x, c.y) for c in x) for x in (cores, links))
    return [part(card)["args"] for card in range(2)]


@pytest.fixture
def made(monkeypatch, exchanges):
    """how often the arguments of 96 cores were made"""
    made, real = [], XR.core_args
    monkeypatch.setattr(XR, "core_args", lambda *a, **kw: made.append(kw["rank"]) or real(*a, **kw))
    return made


CHANGES = dict(rows=dict(rows=4), cores=dict(cores=SWAPPED), links=dict(links=ENDS[::-1]), clamp=dict(clamp=8.0))


@pytest.mark.parametrize("what", CHANGES)
def test_kept_arguments_follow_each_part_of_the_key(monkeypatch, made, what):
    first = _gather()
    assert _gather() == first and made == [0, 1]  # a call for each layer, made once
    assert first[0] != first[1]  # the cards write to their own pages
    other = _gather(**CHANGES[what])
    assert made == [0, 1, 0, 1] and (other == first) == (what == "clamp")  # a constant of the kernel, in no argument
    monkeypatch.setattr(LG.fp, "plans_mode", lambda: "off")
    assert _gather(**CHANGES[what]) == other and _gather() == first and made == [0, 1] * 4  # as made for this call alone


@pytest.mark.parametrize("what,left_out", [("rows", 1), ("cores", 2), ("links", 3)])
def test_a_part_missing_in_the_key_is_noticed_by_the_check_mode(monkeypatch, made, what, left_out):
    key = XR._key
    monkeypatch.setattr(XR, "_key", lambda *a: tuple(x for i, x in enumerate(key(*a)) if i != left_out))
    first = _gather()
    assert _gather(**CHANGES[what]) == first  # wrong: the other form's
    monkeypatch.setattr(LG.fp, "plans_mode", lambda: "check")
    assert _gather() == first
    with pytest.raises(RuntimeError, match="kept arguments are not those of this call"):
        _gather(**CHANGES[what])


@pytest.mark.skipif(importlib.util.find_spec("ttnn_rust") is None, reason="no Rust toolchain on PYTHONPATH")
def test_the_library_refuses_the_arguments_of_another_form(monkeypatch, exchanges):
    """What a key with a part missing would give a new program, checked by the library itself, with its kernels but without tensors: arguments
    made for another number of rows, other links or other cores"""
    import ttnn_rust

    lib = ttnn_rust.safe_program
    for m in (LG, XR):
        monkeypatch.setattr(m, "helper", lambda: ttnn_rust)
    monkeypatch.setattr(lib, "tensor_args", lambda *a: ([], []))
    monkeypatch.setattr(lib, "device_of", lambda parts: None)
    monkeypatch.setattr(lib.check_links, "noc_map", lambda device: NOC)
    send = LG.kernel_of(ttnn_rust, LG.SEND)
    at = lambda cores: [(c.x, c.y) for c in cores]  # noqa: E731

    def program(made_for, cores=CORES, links=ENDS):
        across = [lib.replace(send.Args(other=lib.Link(i), ready=12), (0,) * lib.check_links.SIZE["Across"]) for i in range(2)]
        sender = send.part({}, list(zip(at(links), across)), shared=send.Shared(rows=3))
        producer = XR._part(dict(latent=_Tensor("latent", 1, 1, 3, 768)), XR.GATHER, 16.0)[1](made_for)
        return lib.fused([producer, sender], {LG.READY_SEM: [*at(cores), *at(links)]})

    right = _gather()[0]
    program(right)
    with pytest.raises(ValueError, match="of this description"):  # the Args of another kernel object
        program(_gather(rows=4)[0])
    with pytest.raises(ValueError, match="semaphore 4"):
        program(right, links=[ttnn.CoreCoord(8, 9), ttnn.CoreCoord(7, 9)])
    with pytest.raises(ValueError, match="semaphore 4"):
        program(right, cores=[ttnn.CoreCoord(8, 9), *CORES[1:]])
    # Not these: the same cores and links in another order fit together too, only as another placement. The check mode sees them
    program(right, cores=SWAPPED)
    program(right, links=ENDS[::-1])


def test_kept_arguments_go_with_the_mesh(monkeypatch, made):
    monkeypatch.setattr(ttnn, "close_mesh_device", lambda mesh: None)
    monkeypatch.setattr(ttnn, "set_fabric_config", lambda *a, **kw: None)
    one, two = _mesh(), _mesh()
    monkeypatch.setattr(resid, "noc_coords", lambda mesh: NOC if mesh is one else {c: (x + 20, y) for c, (x, y) in NOC.items()})
    first, second = _gather(mesh=one), _gather(mesh=two)
    assert first != second and len(XR._GATHER_ARGS) == 2
    R.close_mesh(one)
    assert len(XR._GATHER_ARGS) == 0
    assert _gather(mesh=two) == second and made == [0, 1] * 3
    R.close_mesh(two)
    assert len(XR._GATHER_ARGS) == 0 and R._PRE_CLOSE == {}


def test_kept_arguments_have_a_limit_and_nobody_changes_them(monkeypatch, made):
    first = _gather()
    first[0].clear()  # a call has a list of its own
    assert len(_gather()[0]) == 96 and made == [0, 1]
    assert XR.GATHER_FORMS >= XR.MAX_ROWS  # all numbers of rows
    monkeypatch.setattr(XR, "GATHER_FORMS", 2)
    for rows in (1, 2, 3, 4, 5):
        _gather(rows)
        assert len(XR._GATHER_ARGS) <= 2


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
