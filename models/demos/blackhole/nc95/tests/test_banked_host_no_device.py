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
           bh.Layout(5, 4, 4, 1, 1, 0), bh.matrix_layout("w1", 3, 8), bh.matrix_layout("w2", 3, 8), bh.Layout(3, 8, 6, 2, 2, 1, 8)]
BOTH = pytest.mark.parametrize("bits", [4, 8], ids=["bf4", "bf8"])


def _tagged(lay):
    """Interleaved tiles whose first 4 bytes are the tile's (e, kt, n) index (the rest pseudo-random)."""

    rng = np.random.default_rng(lay.E * 1000 + lay.KT)
    t = rng.integers(0, 256, size=(lay.E, lay.KT, lay.NT, lay.tile_bytes), dtype=np.uint8)
    idx = np.arange(lay.E * lay.KT * lay.NT, dtype=np.uint32).reshape(lay.E, lay.KT, lay.NT)
    t[..., :4] = idx[..., None].view(np.uint8).reshape(lay.E, lay.KT, lay.NT, 4)
    return t.reshape(-1)


def test_layout_math_equals_xlayout():
    from models.demos.blackhole.nc95.tt.fused import xlayout as XL

    for lay in LAYOUTS:
        ref = XL.Layout(lay.E, lay.KT, lay.NT, lay.BW, lay.KS, lay.order, lay.bits)
        assert (lay.U, lay.unit_tiles, lay.bank_units, lay.tile_bytes) == (ref.U, ref.unit_tiles, ref.bank_units, {4: 576, 8: 1088}[lay.bits])
        for e in range(lay.E):
            for kt in range(lay.KT):
                for n in range(0, lay.NT, max(1, lay.NT // 7)):
                    assert lay.tile(e, kt, n) == ref.tile(e, kt, n)
    assert bh.half_layout("w2").KS == bh.W2_Q // bh.CARDS == 2


@pytest.mark.parametrize("lay", LAYOUTS, ids=str)
def test_every_tile_sits_where_layout_tile_puts_it(lay):
    src = _tagged(lay)
    img = bh.banked_image(src, lay)
    assert img.shape == (bh.BANKS, lay.bank_bytes)
    tiles, size = src.reshape(lay.E, lay.KT, lay.NT, lay.tile_bytes), lay.tile_bytes
    for e in range(lay.E):
        for kt in range(lay.KT):
            for n in range(lay.NT):
                b, off = lay.tile(e, kt, n)
                assert np.array_equal(img[b, off : off + size], tiles[e, kt, n]), (e, kt, n)
    # padding past E * U is zero
    used = lay.E * lay.U
    for g in range(used, lay.bank_units * bh.BANKS):
        b, off = g % bh.BANKS, (g // bh.BANKS) * lay.unit_bytes
        assert not img[b, off : off + lay.unit_bytes].any()
    assert np.array_equal(bh.interleaved_from_image(img, lay), src)


@pytest.mark.parametrize("kind", ["w1", "w2"])
@BOTH
def test_one_expert_is_one_run_per_bank_and_slots_equal_the_relayout(bits, kind):
    """expert_runs covers exactly the expert's tiles; a K-slot tensor filled run by run (the slot copy, the warm fill)
    equals the banked image of the chosen experts' interleaved tiles (the device relayout of a K-expert tensor)."""

    full = bh.matrix_layout(kind, 6, bits)
    size = full.tile_bytes
    src = _tagged(full)
    img = bh.banked_image(src, full)
    tiles = src.reshape(full.E, full.KT, full.NT, size)
    for e in range(full.E):
        runs = bh.expert_runs(full, e)
        assert [r[0] for r in runs] == list(range(bh.BANKS)) and len({r[1] for r in runs}) == 1
        assert sum(r[2] for r in runs) == full.U * full.unit_bytes
        got = bh.expert_bytes(img, full, e)
        want = {tiles[e, kt, n].tobytes() for kt in range(full.KT) for n in range(full.NT)}
        have = {got[b, i : i + size].tobytes() for b in range(bh.BANKS) for i in range(0, got.shape[1], size)}
        assert have == want
    chosen = [4, 0, 5]
    slots = bh.slot_image(img, full, chosen, 3)
    assert np.array_equal(slots, bh.banked_image(tiles[chosen].reshape(-1), full.with_experts(3)))
    # overwrite slot 1 with expert 2 (an admission): equals the relayout of [4, 2, 5]
    bh.put_expert(slots, full.with_experts(3), 1, bh.expert_bytes(img, full, 2))
    assert np.array_equal(slots, bh.banked_image(tiles[[4, 2, 5]].reshape(-1), full.with_experts(3)))
    with pytest.raises(ValueError):
        bh.expert_runs(bh.Layout(3, 8, 6, 2, 2, 0), 0)  # U = 6: not one run per bank


@pytest.mark.parametrize("bits,tile,run,layer", [(4, 576, 221184, 0.906), (8, 1088, 417792, 1.711)])
def test_sizes(bits, tile, run, layer):
    for kind in ("w1", "w2"):
        lay = bh.matrix_layout(kind, bits=bits)
        assert lay.U % bh.BANKS == 0
        assert lay.image_bytes == 256 * 768 * 4096 // 1024 * tile  # no padding at 256 experts
        assert bh.expert_runs(lay, 0)[0][2] == run
        k85 = lay.with_experts(85)
        assert k85.bank_units == 85 * lay.U // 8 and k85.bits == bits
    full_layer = sum(bh.matrix_layout(k, bits=bits).image_bytes for k in ("w1", "w2"))
    assert abs(full_layer / 1e9 - layer) < 1e-3


def _cache_layer(bits=4):
    from models.demos.blackhole.nc95 import config as C

    path = Path(C.expert_cache_dir(2, f"bf{bits}")) / "L18.moe.w1.tensorbin"
    return path if path.exists() else None


@BOTH
def test_real_cache_layer_round_trips(bits):
    """A real cache shard (L18 w1, both cards, first 16 experts): the banked image's runs hold the expert's bytes and
    the image round-trips to the cache bytes."""

    path = _cache_layer(bits)
    if path is None:
        pytest.skip("no nc95 TP2 weight cache on this machine")
    shards = bh.card_shards(path, "w1", bits)
    assert len(shards) == 2
    mm = np.memmap(path, np.uint8, mode="r")
    lay = bh.matrix_layout("w1", 16, bits)
    for offset, _ in shards:
        src = np.asarray(mm[offset : offset + 16 * lay.KT * lay.NT * lay.tile_bytes])
        img = bh.banked_image(src, lay)
        assert np.array_equal(bh.interleaved_from_image(img, lay), src)
        e = 11
        tiles = src.reshape(16, lay.KT, lay.NT, lay.tile_bytes)
        b, off = lay.tile(e, 7, 77)
        assert np.array_equal(img[b, off : off + lay.tile_bytes], tiles[e, 7, 77])
    for kind, wrong in (("w2", bits), ("w1", 12 - bits)):  # the other matrix, the other format
        with pytest.raises(ValueError):
            bh.card_shards(path, kind, wrong)


# ---------------------------------------------------------------- half experts


def _half_reference(kind, files, bits=4):
    """Both cards' images of all experts of ``files`` (interleaved tiles of whole experts, a file after the other), by cutting the
    matrices in two and laying out each half: independent of half_pieces."""

    whole = bh.matrix_layout(kind, 1, bits)
    t = np.concatenate([f.reshape(-1, whole.KT, whole.NT, whole.tile_bytes) for f in files])
    halves = np.split(t, 2, axis=2 if kind == "w1" else 1)
    return [bh.banked_image(h.reshape(-1), bh.half_layout(kind, len(t), bits)).reshape(-1) for h in halves]


@pytest.fixture
def small_files(tmp_path, monkeypatch, bits):
    """Files of 5 experts instead of 256, two for each matrix, and their tiles"""

    monkeypatch.setattr(bh, "matrix_layout", lambda kind, E=5, bits=4, real=bh.matrix_layout: real(kind, E, bits))
    out = {}
    for n, kind in enumerate(("w1", "w2")):
        rng = np.random.default_rng(n)
        lay = bh.matrix_layout(kind, bits=bits)
        tiles = [rng.integers(0, 256, size=lay.E * lay.KT * lay.NT * lay.tile_bytes, dtype=np.uint8) for _ in range(2)]
        paths = [bh.image_path(tmp_path, f"L18.moe.{kind}", c) for c in range(2)]
        for t, p in zip(tiles, paths):
            bh.banked_image(t, lay).tofile(p)
        out[kind] = tiles, paths
    return out


@pytest.mark.parametrize("iov", [1024, 7])
@pytest.mark.parametrize("kind", ["w1", "w2"])
@BOTH
def test_a_read_puts_both_halves_of_every_expert_in_place(small_files, monkeypatch, bits, kind, iov):
    """All experts of both files (the stream's form), then single experts into slots (the cache's), against the matrices cut in two"""

    monkeypatch.setattr(bh, "IOV_MAX", iov)
    tiles, paths = small_files[kind]
    want = _half_reference(kind, tiles, bits)
    lay = bh.half_layout(kind, 10, bits)
    fds = [os.open(p, os.O_RDONLY) for p in paths]
    got = [np.zeros(lay.image_bytes, np.uint8) for _ in range(2)]
    for f, fd in enumerate(fds):
        bh.read_halves(fd, kind, 0, 5, [memoryview(g) for g in got], 5 * f, 10, bits)
    assert all(np.array_equal(g, w) for g, w in zip(got, want))
    slots = [np.zeros(bh.half_layout(kind, 3, bits).image_bytes, np.uint8) for _ in range(2)]
    for slot, e in ((2, 7), (0, 4)):
        bh.read_halves(fds[e // 5], kind, e % 5, 1, [memoryview(s) for s in slots], slot, 3, bits)
    for card in range(2):
        ref = np.zeros((8, bh.half_layout(kind, 3, bits).bank_bytes), np.uint8)
        for slot, e in ((2, 7), (0, 4)):
            bh.put_expert(ref, bh.half_layout(kind, 3, bits), slot, bh.expert_bytes(want[card], lay, e))
        assert np.array_equal(slots[card], ref.reshape(-1))
    with pytest.raises(ValueError):
        bh.read_halves(fds[0], kind, 5, 1, [memoryview(s) for s in slots], 0, 3, bits)
    with pytest.raises(ValueError):
        bh.read_halves(fds[0], kind, 0, 1, [memoryview(s) for s in slots], 3, 3, bits)
    os.truncate(paths[0], bh.matrix_layout(kind, bits=bits).image_bytes - 1)
    with pytest.raises(OSError, match="short"):
        bh.read_halves(fds[0], kind, 4, 1, [memoryview(s) for s in slots], 0, 3, bits)
    for fd in fds:
        os.close(fd)


@pytest.mark.parametrize("bits,run", [(4, 110592), (8, 208896)])
def test_sizes_of_halves(bits, run):
    """Both matrices have one run of the same size per bank, and a card's 512 halves are as many bytes as its 256 whole experts were"""

    for kind, joined in (("w1", 2), ("w2", 12)):
        half = bh.half_layout(kind, bits=bits)
        assert bh.expert_runs(half, 0)[0][2] == run and half.image_bytes == bh.matrix_layout(kind, bits=bits).image_bytes
        pieces = bh.half_pieces(kind, bits)
        assert [len(p) for p in pieces] == [joined] * 8 and all(sum(x[3] for x in p) == 2 * run for p in pieces)


def test_half_layouts_are_what_the_expert_kernels_take():
    from models.demos.blackhole.nc95.tt.fused.experts_idx import rust

    w1, w2 = bh.half_layout("w1"), bh.half_layout("w2")
    assert (w1.NT, w2.KT, w2.KT // w2.KS) == (rust.HIDDEN * rust.QUARTERS, rust.HIDDEN * rust.QUARTERS, rust.PIECE) and (w1.BW, w1.KS, w1.order, w2.BW, w2.order) == (1, 1, 0, 1, 0)


@pytest.mark.parametrize("kind", ["w1", "w2"])
@BOTH
def test_real_files_give_the_halves_of_the_weight_cache(bits, kind):
    """Three experts of each card's file against the weight cache's tiles, cut in two"""

    from models.demos.blackhole.nc95 import config as C

    src, cache = _cache_layer(bits), Path(C.expert_cache_dir(2, f"bf{bits}"))
    paths = [bh.image_path(bh.default_dir(cache), f"L18.moe.{kind}", c) for c in range(2)]
    if src is None or not all(p.exists() for p in paths):
        pytest.skip("no nc95 weight cache or banked files on this machine")
    src = cache / f"L18.moe.{kind}.tensorbin"
    mm, lay, chosen = np.memmap(src, np.uint8, mode="r"), bh.matrix_layout(kind, 1, bits), (0, 131, 255)
    size = lay.image_bytes
    tiles = [np.concatenate([mm[off + e * size :][:size] for e in chosen]) for off, _ in bh.card_shards(src, kind, bits)]
    want = _half_reference(kind, tiles, bits)
    got = [np.zeros(bh.half_layout(kind, 6, bits).image_bytes, np.uint8) for _ in range(2)]
    for f, p in enumerate(paths):
        fd = os.open(p, os.O_RDONLY)
        for i, e in enumerate(chosen):
            bh.read_halves(fd, kind, e, 1, [memoryview(g) for g in got], 3 * f + i, 6, bits)
        os.close(fd)
    assert all(np.array_equal(g, w) for g, w in zip(got, want))
