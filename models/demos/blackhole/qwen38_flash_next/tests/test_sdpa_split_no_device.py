# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""M4 W7: the model's sparse_sdpa key-split policy (``qsa.sdpa_key_splits``, ``QWEN38_SDPA_SPLIT``).

Decode rows (1: 16 splits), the MTP verify's live rows (R > 1: 8) and the lanes are split; prefill tiles (>= 32 rows)
are not; ``QWEN38_SDPA_SPLIT=0`` turns every call back into the one-core-per-row program and an integer >= 2 sets
one count for every split call. The op's own key-split tests: tests/ttnn/unit_tests/operations/sdpa/
test_sparse_sdpa_key_split.py.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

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


# M4 W9: the per-role switches (QWEN38_SDPA_SPLIT_DECODE / _VERIFY / _DRAFT) under the master switch.
@pytest.mark.parametrize("role", ["decode", "verify", "draft"])
@pytest.mark.parametrize("rows", [1, 5])
def test_no_device_role_switch_keeps_only_that_role_unsplit(monkeypatch, role: str, rows: int) -> None:
    monkeypatch.setattr(qsa_module, "SDPA_SPLIT", True)
    monkeypatch.setattr(qsa_module, "SDPA_SPLIT_OVERRIDE", None)
    monkeypatch.setattr(qsa_module, "SDPA_SPLIT_ROLES", {"decode": True, "verify": True, "draft": True} | {role: False})
    expected = 16 if rows == 1 else 8
    for other in ("decode", "verify", "draft"):
        assert sdpa_key_splits(rows, other) == (None if other == role else expected)
    assert sdpa_key_splits(rows) == expected  # no role: the master switch alone
    assert sdpa_key_splits(CHUNK_ROWS, "decode") is None


def test_no_device_master_switch_overrides_roles(monkeypatch) -> None:
    monkeypatch.setattr(qsa_module, "SDPA_SPLIT", False)
    monkeypatch.setattr(qsa_module, "SDPA_SPLIT_ROLES", {"decode": True, "verify": True, "draft": True})
    assert all(sdpa_key_splits(1, role) is None for role in ("decode", "verify", "draft"))


def test_no_device_unknown_role_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown sparse_sdpa split role"):
        sdpa_key_splits(1, "prefill")


@pytest.mark.parametrize(
    "source, rows, lanes, expected",
    [
        ("backbone", 1, False, "decode"),
        ("backbone", 5, False, "verify"),
        ("backbone", 4, True, "decode"),
        ("mtp", 1, False, "draft"),
        ("mtp", 5, False, "draft"),
        ("mtp", 4, True, "draft"),
    ],
)
def test_no_device_call_site_roles(source: str, rows: int, lanes: bool, expected: str) -> None:
    layer = SimpleNamespace(weights=SimpleNamespace(source_kind=source))
    assert qsa_module.Qwen38TTNNQSA._sdpa_role(layer, rows, lanes=lanes) == expected


@pytest.mark.parametrize("role", ["DECODE", "VERIFY", "DRAFT"])
def test_no_device_role_env_is_read_at_import(role: str) -> None:
    # the module reads QWEN38_SDPA_SPLIT_<ROLE> once at import; check it in a fresh interpreter
    import subprocess
    import sys

    code = (
        "from models.demos.blackhole.qwen38_flash_next.ttnn import qsa;"
        "print(sorted(r for r, on in qsa.SDPA_SPLIT_ROLES.items() if not on))"
    )
    env = {**os.environ, f"QWEN38_SDPA_SPLIT_{role}": "0"}
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert result.stdout.strip().splitlines()[-1] == str([role.lower()])
