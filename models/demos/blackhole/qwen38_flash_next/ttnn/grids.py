# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Core grids and storage-core counts derived from the model dims (``config.DIMS``) and the TP width.

Every grid here was a literal built for the first model's tile counts (80 hidden tiles, 20 shared-expert tiles, ...).
Each is now computed from the dims by a rule that reproduces the literal exactly at the first model's dims, at every
TP width (``tests/test_model_dims_static.py`` pins them), and gives a whole-tile split at other dims. A site whose
rule has no whole-tile answer for the active dims raises ``UnsupportedModelDims`` when it is built.
"""

from __future__ import annotations

from math import gcd

from models.demos.blackhole.qwen38_flash_next.config import DIMS, TILE, tp_size_from_env
from models.demos.blackhole.qwen38_flash_next.manifests import UnsupportedModelDims

TP = tp_size_from_env()


def largest_divisor(count: int, limit: int) -> int:
    """The largest ``d <= limit`` dividing ``count`` (1 always does)."""

    return max(d for d in range(1, limit + 1) if count % d == 0)


def storage_cores(*tile_counts: int, limit: int = 5) -> int:
    """The decode linears' activation storage cores for K's of ``tile_counts`` tiles: the largest count up to
    ``limit`` that splits every one into whole tiles per core (the first model: 5 for 80 / 20 / 10 / 5 tiles)."""

    return largest_divisor(gcd(*tile_counts), limit)


HIDDEN_TILES = DIMS.hidden_size // TILE  # 80 / 64
LOCAL_HIDDEN_TILES = HIDDEN_TILES // TP
SHARED_LOCAL_TILES = DIMS.shared_expert_intermediate_size // TP // TILE  # 20 / 10 / 5 at TP1 / 2 / 4
FLAT_LOCAL_TILES = DIMS.residual_branches * LOCAL_HIDDEN_TILES  # GR / final mixer flat row (160 at TP2)

# The MoE block's decode linears (router, shared gate / up / down / scalar / fused cat) and the hidden all-gather's
# width shard they read: K = hidden or the local shared intermediate. First model: 5 (x, 0) cores at every TP.
MOE_STORAGE_CORES = storage_cores(HIDDEN_TILES, SHARED_LOCAL_TILES)
# The GR down_inject and the final mixer's down linear: K = the flat local row. First model: 5.
FLAT_STORAGE_CORES = storage_cores(FLAT_LOCAL_TILES)
# The LM head's K-split activation grid: two hidden tiles per core (first model: 40 cores over 80 tiles; 8 x 5).
LM_HEAD_STORAGE_CORES = HIDDEN_TILES // 2


def require_whole_split(site: str, tiles: int, parts: int, *, what: str = "tiles") -> int:
    if parts < 1 or tiles % parts:
        raise UnsupportedModelDims(f"{site}: {tiles} {what} do not split over {parts} at {DIMS.manifest.display_name}")
    return tiles // parts
