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
