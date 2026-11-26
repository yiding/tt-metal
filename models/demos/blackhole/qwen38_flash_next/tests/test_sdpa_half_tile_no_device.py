# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The prefill sparse_sdpa's query head count (T6, qsa.sparse_query_heads): 16 heads (16x32 tiles) for a one-core-per-row
call when the local heads fit, else the 32-head query; the off switch; its staging window."""

from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module
from models.demos.blackhole.qwen38_flash_next.ttnn.qsa import (
    QUERY_HEADS_PER_DEVICE,
    SPARSE_HALF_TILE_HEADS,
    SPARSE_QUERY_HEADS,
    sparse_query_heads,
)


def test_sparse_query_heads_no_device():
    fits = QUERY_HEADS_PER_DEVICE <= SPARSE_HALF_TILE_HEADS  # TP2 / TP4 (12 / 6 heads); TP1 has 24
    assert sparse_query_heads(True) == (SPARSE_HALF_TILE_HEADS if fits else SPARSE_QUERY_HEADS)
    # a key-split call keeps the 32-head query
    assert sparse_query_heads(False) == SPARSE_QUERY_HEADS
    assert QUERY_HEADS_PER_DEVICE <= sparse_query_heads(True)


def test_sparse_query_heads_off_switch_no_device(monkeypatch):
    monkeypatch.setattr(qsa_module, "SDPA_HALF_TILE", False)
    assert sparse_query_heads(True) == SPARSE_QUERY_HEADS


def test_half_tile_stage_window_no_device():
    """The 16-head program's staging window: QWEN38_SDPA_L1_STAGE_KB_H16 (default 1152 KB) per core, 1 KB rows."""
    stage_rows, valid = qsa_module.sdpa_l1_stage_window(
        2048, 262144, 1024, 110, valid_end=250000, stage_kb=qsa_module.SDPA_L1_STAGE_KB_H16
    )
    assert (stage_rows, valid) == (qsa_module.SDPA_L1_STAGE_KB_H16 * 110, 250000)
    assert qsa_module.SDPA_L1_STAGE_KB_H16 * 110 > qsa_module.SDPA_L1_STAGE_KB * 110
