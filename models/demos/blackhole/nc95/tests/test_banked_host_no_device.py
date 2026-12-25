# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of the N38 banked host images (``tt/banked_host.py``): the layout math equals ``xlayout``'s, every
tile of a banked image sits where ``Layout.tile`` puts it, images round-trip, one expert is one run per bank, and a
slot tensor filled from per-expert runs (the slot copy / warm fill) equals the banked image of those experts. A real
weight-cache layer (when present) round-trips."""

import os
from pathlib import Path

import numpy as np
import pytest

from models.demos.blackhole.nc95.tt import banked_host as bh

LAYOUTS = [bh.matrix_layout("w1", 3), bh.matrix_layout("w2", 3), bh.Layout(3, 8, 6, 2, 2, 0), bh.Layout(3, 8, 6, 2, 2, 1),
           bh.Layout(5, 4, 4, 1, 1, 0)]


def _tagged(lay):
    """Interleaved tiles whose first 4 bytes are the tile's (e, kt, n) index (the rest pseudo-random)."""

    rng = np.random.default_rng(lay.E * 1000 + lay.KT)
    t = rng.integers(0, 256, size=(lay.E, lay.KT, lay.NT, bh.TB), dtype=np.uint8)
    idx = np.arange(lay.E * lay.KT * lay.NT, dtype=np.uint32).reshape(lay.E, lay.KT, lay.NT)
    t[..., :4] = idx[..., None].view(np.uint8).reshape(lay.E, lay.KT, lay.NT, 4)
    return t.reshape(-1)


def test_layout_math_equals_xlayout():
    from models.demos.blackhole.nc95.tt.fused import xlayout as XL

    for lay in LAYOUTS:
        ref = XL.Layout(lay.E, lay.KT, lay.NT, lay.BW, lay.KS, lay.order)
        assert (lay.U, lay.unit_tiles, lay.bank_units) == (ref.U, ref.unit_tiles, ref.bank_units)
        for e in range(lay.E):
            for kt in range(lay.KT):
                for n in range(0, lay.NT, max(1, lay.NT // 7)):
                    assert lay.tile(e, kt, n) == ref.tile(e, kt, n)
    assert bh.W2_Q == __import__("models.demos.blackhole.nc95.tt.fused.experts_idx", fromlist=["Q"]).Q


@pytest.mark.parametrize("lay", LAYOUTS, ids=str)
def test_every_tile_sits_where_layout_tile_puts_it(lay):
    src = _tagged(lay)
    img = bh.banked_image(src, lay)
    assert img.shape == (bh.BANKS, lay.bank_bytes)
    tiles = src.reshape(lay.E, lay.KT, lay.NT, bh.TB)
    for e in range(lay.E):
        for kt in range(lay.KT):
            for n in range(lay.NT):
                b, off = lay.tile(e, kt, n)
                assert np.array_equal(img[b, off : off + bh.TB], tiles[e, kt, n]), (e, kt, n)
    # padding past E * U is zero
    used = lay.E * lay.U
    for g in range(used, lay.bank_units * bh.BANKS):
        b, off = g % bh.BANKS, (g // bh.BANKS) * lay.unit_bytes
        assert not img[b, off : off + lay.unit_bytes].any()
    assert np.array_equal(bh.interleaved_from_image(img, lay), src)


@pytest.mark.parametrize("kind", ["w1", "w2"])
def test_one_expert_is_one_run_per_bank_and_slots_equal_the_relayout(kind):
    """expert_runs covers exactly the expert's tiles; a K-slot tensor filled run by run (the slot copy, the warm fill)
    equals the banked image of the chosen experts' interleaved tiles (the device relayout of a K-expert tensor)."""

    full = bh.matrix_layout(kind, 6)
    src = _tagged(full)
    img = bh.banked_image(src, full)
    tiles = src.reshape(full.E, full.KT, full.NT, bh.TB)
    for e in range(full.E):
        runs = bh.expert_runs(full, e)
        assert [r[0] for r in runs] == list(range(bh.BANKS)) and len({r[1] for r in runs}) == 1
        assert sum(r[2] for r in runs) == full.U * full.unit_bytes
        got = bh.expert_bytes(img, full, e)
        want = {tiles[e, kt, n].tobytes() for kt in range(full.KT) for n in range(full.NT)}
        have = {got[b, i : i + bh.TB].tobytes() for b in range(bh.BANKS) for i in range(0, got.shape[1], bh.TB)}
        assert have == want
    chosen = [4, 0, 5]
    slots = bh.slot_image(img, full, chosen, 3)
    assert np.array_equal(slots, bh.banked_image(tiles[chosen].reshape(-1), full.with_experts(3)))
    # overwrite slot 1 with expert 2 (an admission): equals the relayout of [4, 2, 5]
    bh.put_expert(slots, full.with_experts(3), 1, bh.expert_bytes(img, full, 2))
    assert np.array_equal(slots, bh.banked_image(tiles[[4, 2, 5]].reshape(-1), full.with_experts(3)))
    with pytest.raises(ValueError):
        bh.expert_runs(bh.Layout(3, 8, 6, 2, 2, 0), 0)  # U = 6: not one run per bank


def test_sizes():
    for kind in ("w1", "w2"):
        lay = bh.matrix_layout(kind)
        assert lay.U % bh.BANKS == 0
        assert lay.image_bytes == 256 * 768 * 4096 // 1024 * bh.TB  # no padding at 256 experts
        assert bh.expert_runs(lay, 0)[0][2] == 221184
        k85 = lay.with_experts(85)
        assert k85.bank_units == 85 * lay.U // 8
    full_layer = sum(bh.matrix_layout(k).image_bytes for k in ("w1", "w2"))
    assert abs(full_layer / 1e9 - 0.906) < 1e-3


def _cache_layer():
    from models.demos.blackhole.nc95 import config as C

    path = Path(C.cache_dir(2)) / "L18.moe.w1.tensorbin"
    return path if path.exists() else None


def test_real_cache_layer_round_trips():
    """A real cache shard (L18 w1, both cards, first 16 experts): the banked image's runs hold the expert's bytes and
    the image round-trips to the cache bytes."""

    path = _cache_layer()
    if path is None:
        pytest.skip("no nc95 TP2 weight cache on this machine")
    shards = bh.card_shards(path, "w1")
    assert len(shards) == 2
    mm = np.memmap(path, np.uint8, mode="r")
    lay = bh.matrix_layout("w1", 16)
    for offset, _ in shards:
        src = np.asarray(mm[offset : offset + 16 * lay.KT * lay.NT * bh.TB])
        img = bh.banked_image(src, lay)
        assert np.array_equal(bh.interleaved_from_image(img, lay), src)
        e = 11
        tiles = src.reshape(16, lay.KT, lay.NT, bh.TB)
        b, off = lay.tile(e, 7, 77)
        assert np.array_equal(img[b, off : off + bh.TB], tiles[e, 7, 77])
    with pytest.raises(ValueError):
        bh.card_shards(path, "w2")
