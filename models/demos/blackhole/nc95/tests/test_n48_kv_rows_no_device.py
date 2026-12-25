# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N48 step 1 (host only): the chunk arithmetic of row-range KV images and kv_rows' job checks."""

import pytest
import ttnn

from models.demos.blackhole.nc95.tt import prefix_store as PS
from models.demos.blackhole.nc95.tt.fused import kv_rows as K


@pytest.mark.parametrize(
    "rows, chunk, want",
    [
        (1, 1024, [(0, 32)]),  # one row: its whole tile
        (32, 1024, [(0, 32)]),
        (33, 1024, [(0, 64)]),  # ends mid-tile: the tile it ends in
        (1024, 1024, [(0, 1024)]),
        (1025, 1024, [(0, 1024), (1024, 32)]),  # one row past the chunk
        (8192 + 77, 1024, [(i * 1024, 1024) for i in range(8)] + [(8192, 96)]),  # off-grid
        (262144, 1024, [(i * 1024, 1024) for i in range(256)]),  # max_ctx
    ],
)
def test_chunk_spans(rows, chunk, want):
    got = PS.chunk_spans(rows, chunk)
    assert got == want
    assert sum(n for _, n in got) == -(-rows // 32) * 32  # rows [0, ceil32(rows)), each once
    assert all(lo % 32 == 0 and n % 32 == 0 and 0 < n <= chunk for lo, n in got)


def test_chunk_must_be_tiles():
    with pytest.raises(AssertionError):
        PS.chunk_spans(100, 1000)


class _T:
    """the parts of a ttnn tensor kv_rows checks"""

    _next = [0x1000]

    def __init__(self, shape, layout, width=None):
        self.shape, self.layout, self.dtype = tuple(shape), layout, ttnn.bfloat16
        _T._next[0] += 0x100000
        self.addr = _T._next[0]

    def memory_config(self):
        return ttnn.DRAM_MEMORY_CONFIG

    def buffer_address(self):
        return self.addr


def pair(rows, w=512):
    return K.Pair(_T((1, 1, rows, w), ttnn.ROW_MAJOR_LAYOUT), _T((1, 1, rows, 128), ttnn.TILE_LAYOUT))


def test_jobs_ok_and_row_bytes():
    src, st = pair(4096), pair(2 * 1024)
    assert K.check_jobs([K.Job(src, 1024, st, 0, 1024), K.Job(pair(4096), 96, st, 1024, 64)]) == 1024


@pytest.mark.parametrize("src_row, dst_row, rows", [(16, 0, 32), (0, 0, 40), (0, 0, 0), (4096 - 32, 0, 64), (0, 2048 - 32, 64)])
def test_jobs_reject_bad_rows(src_row, dst_row, rows):
    with pytest.raises(ValueError):
        K.check_jobs([K.Job(pair(4096), src_row, pair(2048), dst_row, rows)])


def test_jobs_reject_overlaps_and_mixed_widths():
    a, b = pair(4096), pair(2048)
    with pytest.raises(ValueError):  # two jobs write the same rows
        K.check_jobs([K.Job(a, 0, b, 0, 64), K.Job(pair(4096), 0, b, 32, 64)])
    with pytest.raises(ValueError):  # writes rows another job reads
        K.check_jobs([K.Job(a, 0, b, 0, 64), K.Job(b, 32, pair(2048), 0, 32)])
    with pytest.raises(ValueError):
        K.check_jobs([K.Job(a, 0, b, 0, 64), K.Job(pair(4096, 256), 0, pair(2048, 256), 0, 32)])


def test_pair_form_checked():
    bad = K.Pair(_T((1, 1, 4096, 512), ttnn.TILE_LAYOUT), _T((1, 1, 4096, 128), ttnn.TILE_LAYOUT))
    with pytest.raises(ValueError):
        K.pair_rows(bad)
    bad = K.Pair(_T((1, 1, 4096, 512), ttnn.ROW_MAJOR_LAYOUT), _T((1, 1, 2048, 128), ttnn.TILE_LAYOUT))
    with pytest.raises(ValueError):
        K.pair_rows(bad)


def test_rows_ok_needs_staging_and_packed_states(monkeypatch):
    class Sg:
        n, width = 2, 512

    packed = [{"kvp": _T((1, 1, 64, 512), ttnn.ROW_MAJOR_LAYOUT)} for _ in range(2)]
    assert PS.rows_ok(packed, Sg())
    assert not PS.rows_ok(packed, None)
    assert not PS.rows_ok(packed[:1], Sg())  # another lane layout
    assert not PS.rows_ok([{"k": 1}, {"k": 2}], Sg())  # unpacked caches: whole tensors
    monkeypatch.setattr(PS, "KV_ROWS", False)  # NC95_PREFIX_KV_ROWS=0: the whole-tensor path (A/B)
    assert not PS.rows_ok(packed, Sg())
