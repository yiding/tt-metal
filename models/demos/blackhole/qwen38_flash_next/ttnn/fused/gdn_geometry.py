# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The per-device GDN head geometry the fused ``gdn_*`` programs are compiled for, by tensor-parallel width.

The model has 16 key and 48 value heads of 128; a 1 x TP mesh gives each device ``16 / TP`` key and ``48 / TP`` value
heads (4 / 12 at TP4, 8 / 24 at TP2, 16 / 48 at TP1). The fused projection row is ``[q | k | v | z | a | b]`` with a and
b each on whole tiles (``ttnn/gdn.py``'s packing): one tile each at TP4 / TP2, two at TP1. The programs take the
geometry's tile offsets as named compile-time args (:meth:`GDNGeometry.named_args`); at TP4 they are the literals the
programs were written with (``k_tile0 = 16``, ``v_tile0 = 32``, ``z_tile0 = 80``, ``a_tile = 128``, ``b_tile = 129``).

torch-free and ttnn-free on purpose: the kernels' host modules, ``gdn_rows_reference`` and the no-device tests share it.
"""

from __future__ import annotations

from dataclasses import dataclass

from models.demos.blackhole.qwen38_flash_next.config import DIMS

TILE = 32
HEAD_DIM = DIMS.gdn_key_head_dim
HEAD_TILES = HEAD_DIM // TILE  # 4
# The active model's heads (first model 16 key / 48 value heads).
MODEL_QK_HEADS, MODEL_VALUE_HEADS = DIMS.gdn_qk_heads, DIMS.gdn_value_heads
QK_REPEAT = MODEL_VALUE_HEADS // MODEL_QK_HEADS  # 3 value heads per key head at every width
# The widths whose split is exact (16 and 48 heads divide).
SUPPORTED_TP = (1, 2, 4)


@dataclass(frozen=True)
class GDNGeometry:
    """One device's GDN head geometry and the column layout of its fused projection row."""

    tp: int
    qk_heads: int  # key heads per device
    value_heads: int  # value heads per device

    @property
    def qk_width(self) -> int:
        return self.qk_heads * HEAD_DIM

    @property
    def value_width(self) -> int:
        return self.value_heads * HEAD_DIM

    @property
    def qkv_width(self) -> int:
        return 2 * self.qk_width + self.value_width

    @property
    def gate_columns(self) -> int:
        """Columns of the a block (and of the b block): the value heads rounded up to whole tiles."""

        return -(-self.value_heads // TILE) * TILE

    @property
    def gate_tiles(self) -> int:
        return self.gate_columns // TILE

    @property
    def a_column(self) -> int:
        return self.qkv_width + self.value_width

    @property
    def b_column(self) -> int:
        return self.a_column + self.gate_columns

    @property
    def projection_width(self) -> int:
        return self.b_column + self.gate_columns

    # tile offsets of the projection row (and of a ring slot, whose q|k|v tiles are the projection's first ones)
    @property
    def k_tile0(self) -> int:
        return self.qk_width // TILE

    @property
    def v_tile0(self) -> int:
        return 2 * self.k_tile0

    @property
    def z_tile0(self) -> int:
        return self.qkv_width // TILE

    @property
    def a_tile(self) -> int:
        return self.a_column // TILE

    @property
    def b_tile(self) -> int:
        return self.b_column // TILE

    @property
    def qkv_tiles(self) -> int:
        return self.qkv_width // TILE

    @property
    def value_tiles(self) -> int:
        return self.value_width // TILE

    @property
    def projection_tiles(self) -> int:
        return self.projection_width // TILE

    def named_args(self) -> dict[str, int]:
        """The geometry as the programs' named compile-time args (``get_named_compile_time_arg_val``)."""

        return {
            "value_heads": self.value_heads,
            "qk_heads": self.qk_heads,
            "k_tile0": self.k_tile0,
            "v_tile0": self.v_tile0,
            "z_tile0": self.z_tile0,
            "a_tile": self.a_tile,
            "b_tile": self.b_tile,
            "projection_tiles": self.projection_tiles,
        }


def for_tp(tp: int) -> GDNGeometry:
    """The geometry of a 1 x ``tp`` mesh; raises unless the head split is exact (``SUPPORTED_TP``)."""

    tp = int(tp)
    if tp not in SUPPORTED_TP:
        raise ValueError(f"GDN head geometry is defined at TP {SUPPORTED_TP}, got TP{tp}")
    return GDNGeometry(tp=tp, qk_heads=MODEL_QK_HEADS // tp, value_heads=MODEL_VALUE_HEADS // tp)


def for_value_heads(value_heads: int) -> GDNGeometry:
    """The geometry whose devices hold ``value_heads`` value heads (12 / 24 / 48)."""

    value_heads = int(value_heads)
    if value_heads <= 0 or MODEL_VALUE_HEADS % value_heads:
        raise ValueError(f"no TP width gives {value_heads} value heads per device")
    return for_tp(MODEL_VALUE_HEADS // value_heads)
