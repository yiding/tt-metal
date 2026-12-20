# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of the N43 fused sparse attention shape rules (tt/fused/sparse_attend, dsa.fused_attn_applies):
one key-split count for every row count the decoders run (N24 rule), within the grid, and the opt-in default."""

import os

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt import dsa as D  # noqa: E402
from models.demos.blackhole.nc95.tt.decode import SPEC_DEPTH  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import sparse_attend as SA  # noqa: E402

GRID = 110  # p150 compute grid used by nc95 (dsa_select deals over it)


def test_default_off():
    if "NC95_DSA_FUSED_ATTN" not in os.environ:
        assert D.FUSED_ATTN is False


def test_one_split_count_for_all_rows():
    counts = {SA.splits_for(r, GRID) for r in range(1, SA.ROWS_MAX + 1)}
    assert counts == {SA.SPLITS} and SA.ROWS_MAX * SA.SPLITS <= GRID


def test_rows_over_max_refused():
    with pytest.raises(AssertionError):
        SA.splits_for(SA.ROWS_MAX + 1, GRID)


def test_decoder_rows_covered():
    # plain 1, chain 1, verify / draft depth + 1, lanes per lane depth + 1 (lanes call attend_selected per lane)
    for depth in range(0, max(SPEC_DEPTH, 3) + 1):
        assert depth + 1 <= SA.ROWS_MAX


def test_applies_rules(monkeypatch):
    monkeypatch.setattr(D, "FUSED_ATTN", True)
    assert D.fused_attn_applies({"kvp": 0}, 1) and D.fused_attn_applies({"kvp": 0}, SA.ROWS_MAX)
    assert not D.fused_attn_applies({"kvp": 0}, SA.ROWS_MAX + 1)
    assert not D.fused_attn_applies({"k": 0}, 1)  # the old tile layout keeps the chain
    monkeypatch.setattr(D, "FUSED_ATTN", False)
    assert not D.fused_attn_applies({"kvp": 0}, 1)
