# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The prefill sparse_sdpa's L1 KV staging window (W40, qsa.sdpa_l1_stage_window): which calls stage, how many rows,
and where the window ends (flat caches by the logical end, paged pools by the request's pool rows)."""

from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module
from models.demos.blackhole.qwen38_flash_next.ttnn.qsa import sdpa_l1_stage_window

ROW = 1024  # the TP2 cache row: 512 bf16
CORES = 110


def _window(rows, cache_rows, **kw):
    kw.setdefault("stage_kb", 512)
    kw.setdefault("min_rows", 128)
    return sdpa_l1_stage_window(rows, cache_rows, ROW, CORES, **kw)


def test_l1_stage_flat_no_device():
    cap = 512 * CORES
    # a prefill slab with a known end: the window ends there (clamped to the cache)
    assert _window(2048, 262144, valid_end=32768) == (cap, 32768)
    assert _window(2048, 30000, valid_end=32768) == (cap, 30000)
    # the 128-row chunk stages; a 32-row tile (verify / decode / chunk-32) does not
    assert _window(128, 262144, valid_end=4096) == (cap, 4096)
    assert _window(32, 262144, valid_end=4096) == (None, None)
    # unknown end: staged only when the whole cache fits (the op's window is then the cache)
    assert _window(2048, cap, valid_end=None) == (cap, None)
    assert _window(2048, cap + 1, valid_end=None) == (None, None)
    # the budget is per core in KB of cache rows; 0 is off; 2 KB rows (TP1) halve the rows
    assert _window(2048, 262144, valid_end=8192, stage_kb=0) == (None, None)
    assert sdpa_l1_stage_window(2048, 262144, 2048, CORES, valid_end=8192, stage_kb=512, min_rows=128) == (
        256 * CORES,
        8192,
    )


def test_l1_stage_paged_no_device():
    cap = 512 * CORES  # 55 pages of 1024 rows
    page = 1024
    # one contiguous allocation: the latest 55 pages of the request
    row = list(range(100, 300))
    assert _window(2048, 1 << 20, valid_end=200 * page, page_row=row, page_size=page) == (cap, 300 * page)
    # scattered pages: the span holding the most of them (5..8 here, not the 900s)
    row = [5, 900, 6, 7, 901, 8] + [0] * 10
    assert _window(2048, 1 << 20, valid_end=6 * page, page_row=row, page_size=page) == (cap, 9 * page)
    # only the pages below the end count (the table's null tail does not)
    row = [40, 41, 0, 0]
    assert _window(2048, 1 << 20, valid_end=2 * page - 7, page_row=row, page_size=page) == (cap, 42 * page)
    # a paged pool without an end is not staged (its tail is not the request's)
    assert _window(2048, 4096, valid_end=None, page_row=row, page_size=page) == (None, None)


def test_l1_stage_off_switch_no_device(monkeypatch):
    monkeypatch.setattr(qsa_module, "SDPA_L1_STAGE", False)
    assert _window(2048, 262144, valid_end=32768) == (None, None)
