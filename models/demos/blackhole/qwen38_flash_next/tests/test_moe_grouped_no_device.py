# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""moe_grouped host side (no device): the per-core weight plan, the dispatch's pass plan and capacity bound, the host
dispatch forms, and the routed seam registration. The device programs are checked bitwise against these host forms
and against moe_compute + moe_slab_reduce by the hardware / simulator checks (validation/moe-grouped/pipe_check.py)."""

from __future__ import annotations

import numpy as np
import pytest

from models.demos.blackhole.qwen38_flash_next.ttnn import moe as moe_module
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import moe_grouped as mg
from models.demos.blackhole.qwen38_flash_next.ttnn.fused.moe_grouped import layout

# the active model's routing (first model: top-10 of 512 experts, 256 per device at TP2)
TOP_K = mg.TOP_K
EXPERTS = mg.EXPERTS
LOCAL = EXPERTS // 2


def _owner(first: int, count: int) -> np.ndarray:
    owner = np.zeros(EXPERTS, dtype=np.int64)
    owner[first : first + count] = 1
    return owner


def _routing(rows: int, experts: int, seed: int, offset: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack([rng.choice(experts, TOP_K, replace=False) for _ in range(rows)]) + offset


def test_core_plan_covers_every_column_once_no_device() -> None:
    plans = layout.core_plan()
    assert len(plans) == layout.COLUMN_CORES
    gate_up = sorted(c for p in plans for g in p.gate_up for c in g.columns)
    assert gate_up == list(range(mg.INTER_TILES))
    down = sorted(t for p in plans for g in p.down for t in range(g.first_out_tile, g.first_out_tile + g.width))
    assert down == list(range(mg.HIDDEN_TILES))


@pytest.mark.parametrize("rows", [4096, 8192, 16384])
def test_geometry_bounds_the_passes_for_any_routing_no_device(rows: int) -> None:
    geo = mg.geometry(rows, local_experts=LOCAL, columns=11)
    assert geo.chunk % 32 == 0 and geo.cores <= mg.DISPATCH_CORES and geo.cores * geo.chunk >= rows
    # every slot local: TOP_K pairs per token, the worst case
    worst = mg.host_dispatch_passes(_routing(rows, LOCAL, 1), _owner(0, LOCAL), geo)
    assert 1 < len(worst.row_tiles) <= geo.max_passes
    assert all(t <= geo.cap_tiles for t in worst.row_tiles)
    # every token routed to this device's half: one pass
    half = mg.host_dispatch_passes(_routing(rows, EXPERTS, 2), _owner(0, LOCAL), geo)
    assert len(half.row_tiles) == 1


def test_single_pass_matches_host_dispatch_no_device() -> None:
    rows = 4096
    idx = _routing(rows, EXPERTS, 3)
    geo = mg.geometry(rows, local_experts=LOCAL, columns=11)
    passes = mg.host_dispatch_passes(idx, _owner(LOCAL, LOCAL), geo)  # device 1's experts
    local = np.where((idx >= LOCAL) & (idx < EXPERTS), idx - LOCAL, -1)
    one = mg.host_dispatch(local, first_expert=0, local_experts=LOCAL, columns=11)
    assert passes.row_tiles == [one.row_tiles]
    assert np.array_equal(passes.row_map[:, :TOP_K], np.where(one.row_map >= 0, one.row_map, mg.UNOWNED))
    assert np.array_equal(passes.schedule[:11], one.schedule)
    assert list(passes.passes[0, :2]) == [0, rows]
    # every owned pair has exactly one sorted row, and that row names its token
    tok, slot = np.nonzero(local >= 0)
    sorted_rows = passes.row_map[tok, slot].astype(np.int64)
    assert len(set(sorted_rows.tolist())) == len(tok)
    assert np.array_equal(passes.sorted_tokens.reshape(-1)[sorted_rows], tok)


def test_routed_seam_registers_moe_grouped_no_device() -> None:
    impl = moe_module.routed_rows_impl({moe_module.ROUTED_ROWS_ENV: "moe_grouped"})
    assert impl is moe_module._routed_rows_grouped
    # the TP2 default; TP1 / TP4 keep moe_compute (test_rowgroup_no_device)
    assert moe_module.routed_rows_impl({}, tp=2) is moe_module._routed_rows_grouped
    assert moe_module.routed_rows_impl({moe_module.ROUTED_ROWS_ENV: "moe_compute"}, tp=2) is moe_module.routed_rows_moe_compute
