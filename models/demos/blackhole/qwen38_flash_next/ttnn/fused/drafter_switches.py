# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D37: kill switches of the MTP drafter's bitwise op-sequence changes (lab note "2026-12-03 - q38fn d37 drafter bitwise
batch"). They change which ttnn ops run, not a kernel, but take their names in ``QWEN38_FUSED_OFF`` like the fused
kernels so one variable turns any of them off; each is default on (bitwise against the chain it replaces) and resolved
once where its module is built. The registry entries' callables are never dispatched through ``resolve``.
"""

from __future__ import annotations

import os
from typing import Mapping

from .registry import BITWISE, FusedKernel, enabled, register

MTP_MIXER_DS = "mtp_mixer_ds"  # item 1a: the MTP input mixer's fc linears on the DRAM-sharded program
MTP_TAIL_REUSE_INPUTS = "mtp_tail_reuse_inputs"  # item 7a: the split tail reads the head's position inputs
MTP_LM_HEAD_CHUNKS = "mtp_lm_head_chunks"  # item 3a: the drafter's scans read the LM head's chunks (no concat)
MTP_SAMPLER_MERGE = "mtp_sampler_merge"  # item 8: the draft draws' top_k by a merge of the sorted shard lists
MTP_TAIL_ROW_A = "mtp_tail_row_a"  # item 7b: the alignment's head (final mixer, LM head, greedy / candidates) on row a
MTP_FINAL_POST_2D = "mtp_final_post_2d"  # item 4 (post half): the MTP final mixer's RMS post on the 2D core grid


def _switch_only(*_args, **_kwargs):
    raise RuntimeError("a D37 drafter switch is read with switch_on(), never dispatched")


def switch_on(name: str, environ: Mapping[str, str] | None = None) -> bool:
    return enabled(name, os.environ if environ is None else environ)


for _name, _replaces in (
    (
        MTP_MIXER_DS,
        "the MTP input mixer's interleaved fc_embedding / fc_hidden linears (and the rows form's 4-batch fc_hidden and "
        "repeat): the TP2 DRAM-sharded program, two readers per bank, K block 10, one 32-row tile per call",
    ),
    (
        MTP_TAIL_REUSE_INPUTS,
        "the split verify tail's second derivation of the RoPE rows and QSA verify inputs at the same P: the head "
        "copies its own into buffers allocated before any capture and the tail reads them",
    ),
    (
        MTP_LM_HEAD_CHUNKS,
        "the drafter LM head's concat of its column chunks (16 at TP2) into the [1,1,rows,vocab/TP] logits: the greedy_tail "
        "scans (scan, rows_scan) read the chunks through (chunk, page) segments",
    ),
    (
        MTP_SAMPLER_MERGE,
        "sampler_tail's O(top_k x lanes) selection of the draft draws' top_k (and its per-lane top-p / inverse-CDF "
        "counts past top_k) on canonical candidate rows with no presence penalty: a merge of the sorted shard lists",
    ),
    (
        MTP_TAIL_ROW_A,
        "the alignment rows' head on all R (B*R) rows and the pick of row a after it (the final mixer rows, the LM head, "
        "the rows greedy chain or the candidate rows, then the gather by a): row a's residual first, then the 1-row "
        "(B-row) head",
    ),
    (
        MTP_FINAL_POST_2D,
        "the MTP final mixer's rms_norm_post_all_gather on its default (few-core) grid, 1-row and rows forms: the 2D "
        "core grid (each core its slice of the tiles, the same reciprocal and per-tile math)",
    ),
):
    register(FusedKernel(name=_name, replaces=_replaces, tolerance=BITWISE, fused=_switch_only, composed=_switch_only))

__all__ = [
    "MTP_FINAL_POST_2D",
    "MTP_LM_HEAD_CHUNKS",
    "MTP_MIXER_DS",
    "MTP_SAMPLER_MERGE",
    "MTP_TAIL_REUSE_INPUTS",
    "MTP_TAIL_ROW_A",
    "switch_on",
]
