# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of N49 / B1 (tt/fused/line_gather: the TP2 all-gather inside ar_rows.unshard): the admitted row
window, the link split, the transport-core choice, dsmm.linear asking for the gather exactly when admitted, and
Ops.all_reduce passing the already-gathered rows through (fake mesh / registry; imports ttnn, opens no device)."""

import os
import types

import pytest
import torch

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt import dsmm  # noqa: E402
from models.demos.blackhole.nc95.tt import ops as O  # noqa: E402
from models.demos.blackhole.nc95.tt import runtime as R  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import ar_rows  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import line_gather as LG  # noqa: E402

KERNELS = os.path.join(os.path.dirname(LG.__file__), "kernels")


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


def test_sender_kernel_protocol_order():
    """the data semaphore rides behind the writes with the flush flag, and each side resets its own semaphores"""
    src = open(os.path.join(KERNELS, "rows_dram_send.cpp")).read()
    i_barrier = src.index("// 1. barrier")
    i_ready = src.index("ready.wait_min(producers)")
    i_write = src.index("fabric_unicast_noc_unicast_write(")
    i_data = src.index("// 4. the data inc")
    i_wait = src.index("noc_semaphore_wait_min(data, 1)")
    assert i_barrier < i_ready < i_write < i_data < i_wait
    data_inc = src[i_data:src.index("connection.close()")]
    assert "data_addr, 0), 1, true}" in data_inc  # flush flag on the inc
    assert "noc_semaphore_set(barrier, 0)" in src and "noc_semaphore_set(data, 0)" in src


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


def test_xidx_writer_gather_order():
    src = open(os.path.join(os.path.dirname(LG.__file__), "..", "experts_idx", "kernels", "writer.cpp")).read()
    blk = src[src.index("#ifdef XIDX_GATHER"):src.index("#else", src.index("#ifdef XIDX_GATHER"))]
    assert blk.index("noc_async_write_barrier()") < blk.index("noc_semaphore_inc(") < blk.index("noc_async_atomic_barrier()")
    assert "rank * T + t" in blk


@pytest.mark.parametrize("xidx,rows,T,want", [(True, True, 1, True), (True, True, 8, True), (False, True, 1, False),
                                               (True, False, 1, False),
                                               (True, True, 9, True), (True, True, 12, True)])  # N54 S3b: <= 12 rows
def test_moe_asks_xidx_gather(monkeypatch, xidx, rows, T, want):
    from models.demos.blackhole.nc95.tt import moe as M
    from models.demos.blackhole.nc95.tt.fused import experts_idx

    monkeypatch.setattr(LG, "ENABLED", True)
    monkeypatch.setattr(LG, "XIDX", xidx)
    monkeypatch.setattr(M, "EXPERTS_FUSED", True)
    calls = []
    monkeypatch.setattr(experts_idx, "run", lambda *a, rows_out=False, gather=False, **k: calls.append((rows_out, gather)) or "o")
    m = M.MoELayer.__new__(M.MoELayer)
    m.ops = types.SimpleNamespace(tp=2)
    m.k, m.w1, m.w2 = 10, object(), object()
    m.d = types.SimpleNamespace(expert_hidden=4096, latent=768, relu2_clamp=16.0)
    m.cfg = {("idx", T, M.IDX_BW): (None, None)}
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
    monkeypatch.setattr(M, "EXPERTS_FUSED", True)
    calls = []
    monkeypatch.setattr(experts_idx, "run", lambda *a, rows_out=False, gather=False, **k: calls.append((rows_out, gather)) or "piece")
    monkeypatch.setattr(ttnn, "slice", lambda t, *a, **k: "s")
    monkeypatch.setattr(ttnn, "deallocate", lambda *a, **k: None)
    tile = types.SimpleNamespace(layout=ttnn.TILE_LAYOUT, dtype=ttnn.float32, shape=(1, 1, T, 768))
    monkeypatch.setattr(ttnn, "concat", lambda ts, dim: tile)
    m = M.MoELayer.__new__(M.MoELayer)
    m.ops = types.SimpleNamespace(tp=2)
    m.k, m.w1, m.w2, m.banked = 10, object(), object(), True
    m.d = types.SimpleNamespace(expert_hidden=4096, latent=768, relu2_clamp=16.0)
    m.cfg = {("idx", T, M.IDX_BW): (None, None)}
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
