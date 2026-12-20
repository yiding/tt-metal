# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of N39's AR rows routing (tt/fused/ar_rows): which all-reduces take the row-major live-rows form,
and that Ops.linear_ar / Ops.all_reduce route by it (fake registry / collectives; imports ttnn, opens no device)."""

import types

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt import dsmm  # noqa: E402
from models.demos.blackhole.nc95.tt import ops as O  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import ar_rows  # noqa: E402


def test_admit_rows_window():
    if not ar_rows.ENABLED:
        pytest.skip("NC95_AR_ROWS=0")
    assert all(ar_rows.admit(T, 2) for T in range(1, 17))  # decode 1, verify 3, lanes 2 / 6, up to 16 rows
    assert not ar_rows.admit(17, 2) and not ar_rows.admit(32, 2)  # prefill / longer: tiles (CCL row buckets)
    assert not ar_rows.admit(1, 1)  # TP1: no all-reduce
    assert ar_rows.MAX_ROWS <= O.CCL_ROW_FREE  # rows never meet the CCL row buckets' padding


def test_disabled(monkeypatch):
    monkeypatch.setattr(ar_rows, "ENABLED", False)
    assert not ar_rows.admit(1, 2)


class _Plan:
    n = 3072


class _X:
    def __init__(self, T):
        self.shape = (1, 1, T, 2048)


@pytest.mark.parametrize("parts,T,tp,plan,want", [
    (True, 1, 2, _Plan(), True),
    (True, 6, 2, _Plan(), True),
    (True, 16, 2, _Plan(), True),
    (False, 1, 2, _Plan(), False),  # summed all-reduce (non-fused consumers): tiles
    (True, 1, 2, None, False),  # interleaved weight: no DS unshard to replace
    (True, 32, 2, _Plan(), False),
    (True, 1, 1, _Plan(), False),
])
def test_linear_ar_routing(parts, T, tp, plan, want):
    """linear_ar = linear(fp32) with rows= set only when admitted (so N29's producer shards are taken as before)"""
    if not ar_rows.ENABLED:
        pytest.skip("NC95_AR_ROWS=0")
    o = O.Ops.__new__(O.Ops)
    o.tp = tp
    o.ds = types.SimpleNamespace(plan=lambda w: plan)
    calls = []
    o.linear = lambda x, w, dtype=None, rows=False, **kw: calls.append((dtype, rows)) or "y"
    assert o.linear_ar(_X(T), object(), parts=parts) == "y"
    assert calls == [(ttnn.float32, want)]


def test_all_reduce_rows_gathers_unpadded():
    got = []
    o = O.Ops.__new__(O.Ops)
    o.tp = 2
    o.cc = types.SimpleNamespace(all_gather=lambda x, dim, memory_config: got.append((x, dim)) or "g")
    x = types.SimpleNamespace(layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.float32, shape=(1, 1, 3, 3072))
    assert o.all_reduce(x, parts=True) == "g" and got == [(x, 0)]
    with pytest.raises(AssertionError):
        o.all_reduce(x, parts=False)  # rows parts are summed only by resid.run
