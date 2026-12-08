# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""dg10: gr_read's ``_core_set`` (also gr_recip_last's) as an exact rectangle cover, and its off switch. No device."""

from __future__ import annotations

import inspect

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_read as module
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_recip_last


def _cells(core_set) -> list[tuple[int, int]]:
    out = []
    for r in core_set.ranges():
        out += [(x, y) for x in range(r.start.x, r.end.x + 1) for y in range(r.start.y, r.end.y + 1)]
    return out


def _coords(cells):
    return [ttnn.CoreCoord(x, y) for x, y in cells]


def test_core_merge_switch(monkeypatch):
    assert module.CORE_MERGE_ENV == "QWEN38_GR_CORE_MERGE"
    monkeypatch.delenv(module.CORE_MERGE_ENV, raising=False)
    assert module.core_merge_from_env() is True
    for value in ("1", "on"):
        monkeypatch.setenv(module.CORE_MERGE_ENV, value)
        assert module.core_merge_from_env() is True
    for value in ("0", "off"):
        monkeypatch.setenv(module.CORE_MERGE_ENV, value)
        assert module.core_merge_from_env() is False
    monkeypatch.setenv(module.CORE_MERGE_ENV, "maybe")
    with pytest.raises(ValueError):
        module.core_merge_from_env()


def test_gr_recip_last_builds_its_sets_through_gr_read_core_set():
    source = inspect.getsource(gr_recip_last)
    assert "gr_read._core_set(" in source
    assert "ttnn.CoreRange(c, c)" not in source


# shapes the decode run builds (scope hook): a worker grid, a producer row, workers + producers, a split column pair
_SHAPES = [
    [(x, y) for x in range(6) for y in range(8)],
    [(x, 8) for x in range(4)],
    [(x, y) for x in range(6) for y in range(8)] + [(x, 8) for x in range(4)],
    [(6, 0), (7, 0)],
    [(x, y) for x in range(11) for y in range(10)],
    [(0, 0), (3, 5), (3, 6), (9, 9)],
]


@pytest.mark.parametrize("cells", _SHAPES)
def test_core_set_merged_is_the_same_cores_without_overlap(monkeypatch, cells):
    monkeypatch.delenv(module.CORE_MERGE_ENV, raising=False)
    merged = module._core_set(_coords(cells))
    covered = _cells(merged)
    assert len(covered) == len(set(covered)), "rectangles overlap"
    assert set(covered) == set(cells)
    assert merged.num_cores() == len(set(cells))
    assert len(merged.ranges()) < len(cells) or len(cells) <= 1


def test_core_set_random_exact_cover(monkeypatch):
    monkeypatch.delenv(module.CORE_MERGE_ENV, raising=False)
    generator = torch.Generator().manual_seed(10)
    for _ in range(200):
        mask = torch.rand(11, 10, generator=generator) < 0.5
        cells = [(x, y) for x in range(11) for y in range(10) if mask[x, y]]
        covered = _cells(module._core_set(_coords(cells)))
        assert len(covered) == len(set(covered)) and set(covered) == set(cells)


def test_core_set_off_switch_keeps_one_range_per_core(monkeypatch):
    cells = [(x, y) for x in range(3) for y in range(4)]
    monkeypatch.setenv(module.CORE_MERGE_ENV, "0")
    single = module._core_set(_coords(cells))
    assert len(single.ranges()) == len(cells)
    assert all(r.start == r.end for r in single.ranges())
    assert set(_cells(single)) == set(cells)
    monkeypatch.setenv(module.CORE_MERGE_ENV, "1")
    assert len(module._core_set(_coords(cells)).ranges()) == 1
