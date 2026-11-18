# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""U4's fused kernels at the process's TP width (``QWEN38_TP``): the registry admissions and each kernel's TP geometry.

TP4's values are pinned literally (the validated release path must stay identical); TP2 / TP1 get the geometry the
device proofs ran with (lab note ``2026-11-18 - q38fn fused dense``)."""

from __future__ import annotations

import pytest

from models.demos.blackhole.qwen38_flash_next.ttnn import fused
from models.demos.blackhole.qwen38_flash_next.ttnn import moe as moe_module
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import registry

# The U4 block of registry.TP_ADMITTED: kernel -> widths (TP4 always).
U4_ADMITTED = {
    "router_tail": {1, 2, 4},
    "gr_read": {2, 4},
    "gr_write": {1, 2, 4},
}
U4_KERNELS = (
    "gr_read",
    "gr_write",
    "gr_recip_last",
    "ple",
    "greedy_tail",
    "candidate_row",
    "sampler_tail",
    "router_tail",
    "position_derive",
    "shared_expert",
    "moe_post",
    "moe_dense",
)


def test_u4_admissions_are_the_proven_widths() -> None:
    for name in U4_KERNELS:
        expected = U4_ADMITTED.get(name, {4})
        assert set(registry.tp_admitted(name)) == expected, name
        assert (name in fused.enabled_names({}, tp=TP_SIZE)) == (TP_SIZE in expected and name in fused.default_names())


def test_gr_read_geometry() -> None:
    g = fused.gr_read
    assert g.TP_SIZE == TP_SIZE
    assert g.AVG_SCALER_BITS == 0x39CCCCCD  # 1/2560: the RMS mean over the global hidden at every width
    assert (g.DOWN_SPILL, g.UP_SPILL, g.PARTIAL_TILES, g.LOW_RANK_CORES, g.GATE_COLUMNS) == (8, 6, 12, 4, 5)
    expected = {
        4: (640, 2560, 20, 80, 4, 4, {}),
        2: (1280, 5120, 40, 160, 2, 8, {"defines": [("GR_EXACT_FP32_SUM", "1")], "unpack_to_dest_fp32": (0,)}),
        1: (2560, 10240, 80, 320, 1, 16, {"defines": [("GR_EXACT_FP32_SUM", "1")], "unpack_to_dest_fp32": (0,)}),
    }[TP_SIZE]
    got = (
        g.LOCAL_HIDDEN,
        g.FLAT_WIDTH,
        g.HIDDEN_TILES,
        g.FLAT_TILES,
        g.STATS_TILES,
        g.GATE_ROWS,
        g.LOWRANK_SUM,
    )
    assert got == expected


class _Config:
    def __init__(self, in0_block_w: int) -> None:
        self.in0_block_w = in0_block_w


class _Module:
    def __init__(self, down: int, up: int) -> None:
        self.down_inject_program_config = _Config(down)
        self.up_program_config = _Config(up)


def test_gr_read_spills_follow_the_validated_tp4_values_and_none_elsewhere() -> None:
    g = fused.gr_read
    if TP_SIZE == 4:
        assert g.chain_spills(_Module(8, 6)) == (8, 6)
        with pytest.raises(RuntimeError, match="validated with spills"):
            g.chain_spills(_Module(8, 3))
    else:
        # the current chain reloads its fp32 partials exactly: the whole K is one block
        assert g.chain_spills(_Module(8, 3)) == (g.FLAT_TILES, g.PARTIAL_TILES)


def test_gr_write_geometry() -> None:
    w = fused.gr_write
    assert (w.LOCAL_HIDDEN, w.HIDDEN_TILES, w.UNITS) == {4: (640, 20, 80), 2: (1280, 40, 160), 1: (2560, 80, 320)}[
        TP_SIZE
    ]


def test_moe_fused_gates() -> None:
    assert moe_module.FUSED_MOE_TP_SIZES == {
        "router_tail": (1, 2, 4),
        "moe_post": (4,),
        "shared_expert": (4,),
        "moe_dense": (4,),
    }
    for name, widths in moe_module.FUSED_MOE_TP_SIZES.items():
        assert moe_module.moe_fused_admitted(name) == (TP_SIZE in widths)
