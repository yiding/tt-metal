# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of N39's AR rows routing (tt/fused/ar_rows): which all-reduces take the row-major live-rows form,
and that Ops.linear_ar / Ops.all_reduce route by it (fake registry / collectives; imports ttnn, opens no device)."""

import os
import types

import pytest
import torch

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tools import ar_pages  # noqa: E402
from models.demos.blackhole.nc95.tt import dsmm  # noqa: E402
from models.demos.blackhole.nc95.tt import ops as O  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import ar_rows, resid  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.resid import rust  # noqa: E402,F401  (resid.run's kernel, replaced below)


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
    x = types.SimpleNamespace(layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.float32, shape=ar_rows.pages(1, 3, 3072))
    assert o.all_reduce(x, parts=True) == "g" and got == [(x, 0)]
    with pytest.raises(AssertionError):
        o.all_reduce(x, parts=False)  # rows parts are summed only by resid.run


def test_pages_shape_and_the_kernels_numbers():
    assert [ar_rows.pages(p, T, 3072) for p, T in ((1, 1), (2, 3), (2, 16))] == [(1, 1, 8, 384), (2, 1, 8, 1152), (2, 1, 8, 6144)]
    for T, N in ((0, 3072), (17, 3072), (3, 3072 + 32)):
        with pytest.raises(AssertionError):
            ar_rows.pages(2, T, N)
    fused = os.path.dirname(os.path.dirname(os.path.abspath(ar_rows.__file__)))
    text = open(os.path.join(fused, "kernels", "ar_pages.rs")).read()
    assert f"pub const PIECE: u32 = {ar_rows.PIECE};" in text and f"pub type Parts = InHalves<Fp32, {ar_rows.PAGE}, PIECE>;" in text
    for k in ("ar_rows/kernels/unshard.rs", "resid/kernels/step.rs"):  # one file for both, and no numbers of their own
        text = open(os.path.join(fused, k)).read()
        assert '#[path = "../../kernels/ar_pages.rs"]' in text and "InHalves<" not in text


@pytest.mark.parametrize("T", range(1, 17))
def test_the_order_in_the_pages(T):
    """tools/ar_pages.py, by which the checks judge, against the library's `place` with the numbers of ar_pages.rs, and there and back"""
    at = ar_pages.order(T, 3072)
    pages, page_tiles, piece, h = 16, ar_rows.PAGE, ar_rows.PIECE, 8
    for part in range(2):
        for t in range(96):
            page, tile = part * h + t // piece % h, t // (piece * h) * piece + t % piece  # rust/safe/halves.rs, `place`
            assert page < pages and tile < page_tiles
            got = at[page - part * h, tile * 32 * T:(tile + 1) * 32 * T].reshape(2, T, 16)
            want = torch.stack([torch.arange(T).view(-1, 1) * 3072 + 32 * t + 16 * side + torch.arange(16) for side in (0, 1)])
            assert torch.equal(got, want)
    x = torch.arange(2 * T * 3072, dtype=torch.float32).reshape(2, 1, T, 3072)
    assert tuple(ar_pages.to_pages(x).shape) == ar_rows.pages(2, T, 3072) and torch.equal(ar_pages.from_pages(ar_pages.to_pages(x), T), x)


def test_resid_takes_the_rows_from_the_hidden(monkeypatch):
    """[2, 1, 8, 768] is 8 rows of latents, and 2 rows of 3072 numbers in `pages`: only the call says which"""
    steps = []
    make = lambda shape, layout: types.SimpleNamespace(shape=shape, padded_shape=(*shape[:2], 32, shape[3]) if layout == ttnn.TILE_LAYOUT else shape, layout=layout,  # noqa: E731
                                                       dtype=ttnn.float32, device=lambda: "mesh", tensor_topology=lambda: None, update_tensor_topology=lambda t: None)
    monkeypatch.setattr(resid.fp, "allocate", lambda shape, dtype, layout, mesh, *a: make(tuple(shape), layout))
    monkeypatch.setattr(resid.rust, "step", lambda S, y, a, z, new, reads, outs, shards, **kw: steps.append((kw["rows"], kw["D"], tuple(outs[0].shape))))
    lines, tiles = (lambda *shape: make(shape, ttnn.ROW_MAJOR_LAYOUT)), (lambda *shape: make(shape, ttnn.TILE_LAYOUT))
    read = [((1.0,), "w")]
    resid.run(lines(2, 1, 8, 768), reads=read)
    resid.run(lines(2, 1, 8, 768), add=tiles(1, 1, 2, 3072), keep=True, reads=read)
    resid.run(tiles(1, 3, 2, 3072), y=lines(2, 1, 8, 768), ret=(1.0,) * 3, wr=(1.0,) * 3, reads=read)
    assert steps == [(8, 768, (1, 1, 8, 768)), (2, 3072, (1, 1, 2, 3072)), (2, 3072, (1, 1, 2, 3072))]
    for S, kw in ((lines(2, 1, 8, 768), dict(add=tiles(1, 1, 3, 3072))),  # another number of rows
                  (lines(2, 1, 2, 3072), dict(add=tiles(1, 1, 2, 3072))),  # a page for each row
                  (tiles(2, 1, 3, 3072), dict(add=tiles(1, 1, 2, 3072))),
                  (tiles(1, 3, 3, 3072), dict(y=lines(2, 1, 8, 768), ret=(1.0,) * 3, wr=(1.0,) * 3)),
                  (tiles(1, 3, 2, 3072), dict(y=lines(2, 1, 2, 3072), ret=(1.0,) * 3, wr=(1.0,) * 3))):
        with pytest.raises(AssertionError):
            resid.run(S, reads=read, **kw)
    assert len(steps) == 3
