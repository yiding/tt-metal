# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""M4 W7: the model's sparse_sdpa key-split policy (``qsa.sdpa_key_splits``, ``QWEN38_SDPA_SPLIT``).

Decode rows (1: 16 splits), the MTP verify's live rows (R > 1: 8) and the lanes are split; prefill tiles (>= 32 rows)
are not; ``QWEN38_SDPA_SPLIT=0`` turns every call back into the one-core-per-row program and an integer >= 2 sets
one count for every split call. The op's own key-split tests: tests/ttnn/unit_tests/operations/sdpa/
test_sparse_sdpa_key_split.py.
"""

from __future__ import annotations

import pytest

from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module
from models.demos.blackhole.qwen38_flash_next.ttnn.qsa import CHUNK_ROWS, sdpa_key_splits


@pytest.mark.parametrize("rows, expected", [(1, 16), (2, 8), (5, 8), (CHUNK_ROWS - 1, 8)])
def test_no_device_decode_and_verify_rows_are_split(monkeypatch, rows: int, expected: int) -> None:
    monkeypatch.setattr(qsa_module, "SDPA_SPLIT", True)
    monkeypatch.setattr(qsa_module, "SDPA_SPLIT_OVERRIDE", None)
    assert sdpa_key_splits(rows) == expected


@pytest.mark.parametrize("override", [None, 4])
@pytest.mark.parametrize("rows", [CHUNK_ROWS, 128])
def test_no_device_prefill_tiles_are_not_split(monkeypatch, rows: int, override) -> None:
    monkeypatch.setattr(qsa_module, "SDPA_SPLIT", True)
    monkeypatch.setattr(qsa_module, "SDPA_SPLIT_OVERRIDE", override)
    assert sdpa_key_splits(rows) is None


@pytest.mark.parametrize("rows", [1, 5, CHUNK_ROWS])
def test_no_device_off_switch_and_override(monkeypatch, rows: int) -> None:
    monkeypatch.setattr(qsa_module, "SDPA_SPLIT", False)
    assert sdpa_key_splits(rows) is None
    monkeypatch.setattr(qsa_module, "SDPA_SPLIT", True)
    monkeypatch.setattr(qsa_module, "SDPA_SPLIT_OVERRIDE", 4)
    assert sdpa_key_splits(rows) == (None if rows >= CHUNK_ROWS else 4)
