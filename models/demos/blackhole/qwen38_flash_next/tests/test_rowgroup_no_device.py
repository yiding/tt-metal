# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The streamed prefill's row-group schedule without a device: the ``QWEN38_ROW_GROUPS`` parsing, the greedy split of
the plan's slab runs into row groups, the row-group matmul config (every K/N field the slab's, only M grows in whole
output blocks), and the routed-rows seam registry."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from models.demos.blackhole.qwen38_flash_next.ttnn import moe as moe_module
from models.demos.blackhole.qwen38_flash_next.ttnn import streamed_prefill as streamed_module
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MAX_SLAB_ROWS
from models.demos.blackhole.qwen38_flash_next.ttnn.prefill_dense import (
    MAX_ROW_GROUP_ROWS,
    is_row_group_rows,
    row_group_program_config,
    wide_prefill_matmul_program_config,
)

parse = streamed_module.parse_row_group_sizes
units_of = streamed_module.row_group_units


def _passes(*rows: int):
    return [SimpleNamespace(kind="slab" if count >= 512 else "chunk", rows=count) for count in rows]


@pytest.mark.parametrize(
    "value,tp,expected",
    (
        (None, 2, (16384, 8192, 4096)),
        ("", 2, (16384, 8192, 4096)),
        (None, 1, ()),
        ("0", 2, ()),
        ("off", 2, ()),
        ("none", 1, ()),
        ("4096", 2, (4096,)),
        ("4096, 16384,8192", 1, (16384, 8192, 4096)),
    ),
)
def test_parse_row_group_sizes(value, tp, expected) -> None:
    assert parse(value, tp=tp) == expected


@pytest.mark.parametrize("value", ("2048", "3000", "32768", "abc", "8192,x"))
def test_parse_row_group_sizes_refuses(value) -> None:
    with pytest.raises(ValueError):
        parse(value, tp=2)


def test_row_group_sizes_from_env(monkeypatch) -> None:
    monkeypatch.setenv(streamed_module.ROW_GROUP_ENV, "off")
    assert streamed_module.row_group_sizes_from_env(tp=2) == ()
    monkeypatch.delenv(streamed_module.ROW_GROUP_ENV)
    assert streamed_module.row_group_sizes_from_env(tp=2) == (16384, 8192, 4096)


def test_units_split_slab_runs_greedily() -> None:
    slab = MAX_SLAB_ROWS
    # the 30000-token plan: 13 slabs, three 512 slabs, a padded slab, the tail
    plan = _passes(*([slab] * 13), 512, 512, 512, slab, 32)
    units = units_of(plan, (8192, 4096))
    assert units == [(0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11), (12,), (13,), (14,), (15,), (16,), (17,)]
    # 7 slabs: 4 + 2 + 1
    assert units_of(_passes(*([slab] * 7), 512, 128, 32), (4096, 8192)) == [
        (0, 1, 2, 3),
        (4, 5),
        (6,),
        (7,),
        (8,),
        (9,),
    ]
    # no sizes: every pass alone; a run broken by a smaller pass restarts
    assert units_of(_passes(slab, slab, 32), ()) == [(0,), (1,), (2,)]
    assert units_of(_passes(slab, 32, 32, slab, slab), (4096,)) == [(0,), (1,), (2,), (3, 4)]
    # every pass appears exactly once, in order
    plan = _passes(*([slab] * 37), 32)
    flat = [index for unit in units_of(plan, (16384, 8192, 4096)) for index in unit]
    assert flat == list(range(len(plan)))


def test_is_row_group_rows() -> None:
    assert not is_row_group_rows(MAX_SLAB_ROWS)
    assert is_row_group_rows(MAX_SLAB_ROWS + 128)
    assert is_row_group_rows(MAX_ROW_GROUP_ROWS)
    assert not is_row_group_rows(MAX_ROW_GROUP_ROWS + 128)
    assert not is_row_group_rows(4096 + 32)


class _Mesh:
    def __init__(self, x: int = 13, y: int = 10) -> None:
        self.grid = SimpleNamespace(x=x, y=y)

    def compute_with_storage_grid_size(self):
        return self.grid


@pytest.mark.parametrize("k,n", ((2560, 1280), (1280, 2560), (2560, 4096), (4096, 2560), (2560, 512)))
@pytest.mark.parametrize("rows", (4096, 8192, 12288, 16384))
def test_row_group_config_keeps_the_slab_blocking(rows: int, k: int, n: int) -> None:
    mesh = _Mesh()
    slab = wide_prefill_matmul_program_config(mesh, MAX_SLAB_ROWS, k, n)
    if getattr(slab, "per_core_M", None) is None:
        pytest.skip(f"[{k}, {n}] has no 2D-multicast slab config")
    config = row_group_program_config(wide_prefill_matmul_program_config, mesh, rows, k, n)
    for field in ("in0_block_w", "out_subblock_h", "out_subblock_w", "per_core_N"):
        assert getattr(config, field) == getattr(slab, field), field
    assert config.out_block_h == slab.per_core_M
    assert config.out_block_w == slab.per_core_N
    assert config.per_core_M % slab.per_core_M == 0
    assert config.compute_with_storage_grid_size.x == slab.compute_with_storage_grid_size.x
    m_tiles = rows // 32
    assert config.per_core_M * config.compute_with_storage_grid_size.y >= m_tiles
    assert config.compute_with_storage_grid_size.y <= mesh.grid.y
    # a slab's rows keep the slab's config
    assert repr(row_group_program_config(wide_prefill_matmul_program_config, mesh, MAX_SLAB_ROWS, k, n)) == repr(slab)


def test_routed_rows_registry(monkeypatch) -> None:
    assert moe_module.routed_rows_impl({}, tp=1) is moe_module.routed_rows_moe_compute
    assert moe_module.routed_rows_impl({}, tp=4) is moe_module.routed_rows_moe_compute
    assert moe_module.routed_rows_impl({moe_module.ROUTED_ROWS_ENV: "moe_compute"}, tp=2) is moe_module.routed_rows_moe_compute
    with pytest.raises(ValueError):
        moe_module.routed_rows_impl({moe_module.ROUTED_ROWS_ENV: "missing"})

    def grouped(moe, full_hidden, routing, packed_w0_w1, packed_w2, slabs):
        return full_hidden

    monkeypatch.setattr(moe_module, "_ROUTED_ROWS", dict(moe_module._ROUTED_ROWS))
    moe_module.register_routed_rows("grouped", grouped)
    assert moe_module.routed_rows_impl({moe_module.ROUTED_ROWS_ENV: "grouped"}) is grouped
