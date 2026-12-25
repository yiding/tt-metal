# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of the N54 host block pool (tt/paged.py): permuted, interleaved lane blocks, row mapping, runs
split at block ends (and merged across consecutive blocks), table rows, refusals. Imports no ttnn."""

import pytest

from models.demos.blackhole.nc95.tt import paged as P


def test_switch_defaults_off():
    import os

    assert P.PAGED == (os.environ.get("NC95_KV_PAGED") == "1")


def test_block_rows_power_of_two_multiple_of_32():
    for bs in (16, 96, 100):
        with pytest.raises(ValueError):
            P.BlockPool(5, bs)
    assert P.lbs_of(2048) == 11


def test_reversed_default_is_never_identity():
    pool = P.BlockPool(9, 64)
    ids = pool.assign(0, 256)
    assert ids == [8, 7, 6, 5]
    assert [pool.row(0, g) for g in (0, 63, 64, 255)] == [8 * 64, 8 * 64 + 63, 7 * 64, 5 * 64 + 63]


def test_seeded_lanes_interleave_and_never_hold_null():
    pool = P.BlockPool(17, 64, order=54)
    a, b = pool.assign(0, 512), pool.assign(1, 512)
    assert P.NULL not in a + b and len(set(a + b)) == 16
    assert a != sorted(a) and b != sorted(b)
    lo, hi = min(a + b), max(a + b)
    assert any(lo < x < hi for x in a) and any(lo < x < hi for x in b)


def test_rows_are_a_bijection_onto_the_lane_blocks():
    pool = P.BlockPool(17, 32, order=3)
    pool.assign(0, 256)
    pool.assign(1, 256)
    rows = [pool.row(l, g) for l in (0, 1) for g in range(256)]
    assert len(set(rows)) == 512
    assert all(r >= 32 for r in rows)  # never the null block


def test_runs_split_at_block_ends_and_merge_consecutive():
    pool = P.BlockPool(9, 64, order="ascending")
    pool.assign(0, 256)  # blocks 1, 2, 3, 4: consecutive -> one run
    assert pool.runs(0, 10, 200) == [(10, 64 + 10, 200)]
    pool = P.BlockPool(9, 64)  # reversed: 8, 7, 6, 5 -> a run per block
    pool.assign(0, 256)
    r = pool.runs(0, 60, 70)
    assert r == [(60, 8 * 64 + 60, 4), (64, 7 * 64, 64), (128, 6 * 64, 2)]
    assert sum(n for _, _, n in r) == 70


def test_runs_cover_every_row_once():
    pool = P.BlockPool(33, 32, order=7)
    pool.assign(0, 512)
    for g0, n in ((0, 512), (31, 2), (33, 400), (511, 1)):
        rows = [p + i for _, p, k in pool.runs(0, g0, n) for i in range(k)]
        assert rows == [pool.row(0, g) for g in range(g0, g0 + n)]


def test_table_rows_null_padded():
    pool = P.BlockPool(9, 64)
    pool.assign(1, 100)
    t = pool.table_rows(16)
    assert len(t) == P.TABLE_ROWS and all(len(r) == 16 for r in t)
    assert t[0] == [0] * 16 and t[1][:2] == [8, 7] and t[1][2:] == [0] * 14
    with pytest.raises(ValueError):
        pool.table_rows(1)


def test_assign_refusals():
    pool = P.BlockPool(5, 64)
    pool.assign(0, 128)
    with pytest.raises(ValueError):
        pool.assign(0, 64)
    with pytest.raises(ValueError):
        pool.assign(1, 3 * 64)


def test_table_width_rounds_to_16():
    assert P.table_width(1) == 16 and P.table_width(16) == 16 and P.table_width(17) == 32
    assert P.table_width(524288 // 2048) == 256
