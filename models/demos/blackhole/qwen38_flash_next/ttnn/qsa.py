# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Qwen Sparse Attention for Qwen3.8-Flash-Next at TP4 (the validated 1x4 mesh), TP2 (1x2) and TP1 (one device).

24 query heads are sharded ``24 / TP`` per device. Each device holds the K/V heads its query heads read
(:data:`LOCAL_KV_HEADS`): at TP4 the two heads are pair-grouped (``[kv0, kv0, kv1, kv1]``, then sharded), at TP2 each
device holds one head, at TP1 the one device holds both. The four 128-wide index queries are sharded ``4 / TP`` per
device, scored with :func:`ttnn.experimental.indexer_score_dsa` (which sums its local heads) and summed over TP.
Four-token compressed blocks expand back to token indices with the incomplete causal tail appended unscored, and
``sparse_sdpa`` reads one row-major cache per device whose rows are ``[V_0 .. V_{n-1} | K_0 .. K_{n-1}]`` for the
``n`` local KV heads (:data:`KV_ROW_WIDTH`); a query head of local group ``g`` reads ``q = [zeros | Q at K_g]`` and
takes its output from the ``V_g`` columns, so one call serves every local group (``n = 1``: ``[zeros(256) | Q(256)]``
against ``[V(256) | K(256)]``). ``sparse_sdpa`` needs a row-major cache, so tokens go through a 32-token staging tile
written with ``update_padded_kv_cache``. States are metadata views over shared append-only caches: bytes past
``next_position`` / ``compressed_blocks`` are ignored and overwritten on replay, so old views stay valid for rollback;
callers that retain an input state must pass ``retain_input_state``. At TP1 every collective is skipped; the MTP verify
and the lane bodies are TP4 only.
"""

from __future__ import annotations

import functools
import math
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen36.tt.attention.rope_tp import apply_partial_rope_prefill
from models.demos.blackhole.qwen38_flash_next.checkpoint import INDEX_SHA256, Qwen38Checkpoint
from models.demos.blackhole.qwen38_flash_next.config import DIMS, Qwen38Placement
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (
    CHUNK_ROW_COUNTS,
    CHUNK_ROWS,
    LONG_CHUNK_ROWS,
    MAX_LANES,
    MAX_SLAB_ROWS,
    MESH_SHAPE,
    POSITION_INDEX_ROW_SHAPE,
    TP_SIZE,
    Qwen38MeshContract,
    TensorPlacement,
    chunk_row_tiles,
    is_slab_rows,
    replicate_tensor_2d_mesh_mapper,
    require_lane_count,
    same_buffer,
    tensor_metadata,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import (
    TWO_WORKER_PROJECTIONS,
    dense_dtype_tag,
    dense_math_fidelity_name,
    dense_weight_name,
    dram_sharded_matmul_configs,
    dram_sharded_row_tiles,
    dram_sharded_weight_memory_config,
    is_dram_interleaved,
    prefill_linear,
    prefill_matmul_program_config,
    validate_decode_dram_workers,
    validate_dram_sharded_weight,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.prefill_dense import Qwen38TTNNPrefillDense, slab_working_set_bytes
from models.demos.blackhole.qwen38_flash_next.ttnn import prefill_dense as prefill_dense_module
from models.demos.blackhole.qwen38_flash_next.ttnn.qsa_paged import Qwen38QSAPagedBinding, Qwen38QSAPagedPools, Qwen38QSAPaging

# Every per-device width below follows contracts.TP_SIZE (QWEN38_TP: 4, 2 or 1).
# The slab scores and selects its blocks in row blocks of this many query rows: the score all-reduce's [4, rows,
# blocks] transient stays at 32 MB per block at 32k (256 MB at 256k) instead of four times that.
SLAB_SCORE_BLOCK_ROWS = 512
# A slab linear runs over row blocks whose per-core output block (per_core_M x per_core_N tiles of the 2D-multicast
# program) is at most this: the TP4 query-gate projection at 2048 rows (8 x 10 tiles), the largest served block. TP4's
# slab linears all fit it; TP2's query-gate projection splits 2048-row slabs, TP1's every slab past 512 rows.
SLAB_OUTPUT_TILES_PER_CORE = 80
# T13: the K-block caps of the row-group projections' tuned configs (prefill_dense.tuned_row_group_config), from the
# validation/dense-t13 sweep (TP2, 4096 / 16384 rows): the K = 2560 qg / index_q / index_k projections 20, the narrow
# [k | v] 40, the K = 3072 out-projection 32 (the GDN out-projection's shape).
ROW_GROUP_K_CAP = 20
ROW_GROUP_KV_K_CAP = 40
ROW_GROUP_OUT_K_CAP = 32
TP_AXIS = 1
STAGING_AXIS = 0  # the admitted mesh is 1 x TP_SIZE, so this axis has extent one
# One device has no peer: at TP1 the hidden gather, the block-score all-reduce and the output reduce-scatter are skipped
# (each is the identity on a single device).
TP_COLLECTIVES = TP_SIZE > 1
# The output reduce-scatter (TP2, TP4) allocates its internal global semaphores in L1_SMALL: in L1 they can land on a
# freed temporary an earlier op of the chain still uses, so the neighbour's start-barrier increment arrives early (T2
# found it on the GDN chain at TP2: PCC 0.53 -> 0.99996; it is the QSA chain's divergence on the 2-chip simulator,
# 0.78 -> 0.9999, and on the 4-chip one, 0.71 -> 0.9999).
REDUCE_SCATTER_KWARGS = {"use_l1_small_for_semaphores": True} if TP_COLLECTIVES else {}

HIDDEN_SIZE = DIMS.hidden_size
LOCAL_HIDDEN_SIZE = HIDDEN_SIZE // TP_SIZE
QUERY_HEADS = DIMS.qsa_query_heads
QUERY_HEADS_PER_DEVICE = QUERY_HEADS // TP_SIZE
KV_HEADS = DIMS.qsa_kv_heads
QUERY_HEADS_PER_KV_HEAD = QUERY_HEADS // KV_HEADS
# The K/V heads a device's query heads read: one at TP4 (devices 0/1 read head 0 and 2/3 head 1, each projecting and
# caching its own copy) and at TP2 (one head per device), both at TP1.
LOCAL_KV_HEADS = max(1, KV_HEADS // TP_SIZE)
LOCAL_GROUP_QUERY_HEADS = QUERY_HEADS_PER_DEVICE // LOCAL_KV_HEADS  # query heads per local K/V head: 6, 12, 12
EXPANDED_KV_HEADS = TP_SIZE * LOCAL_KV_HEADS
HEAD_DIM = DIMS.qsa_head_dim
ROPE_DIM = DIMS.qsa_rope_dim
QUERY_WIDTH = QUERY_HEADS * HEAD_DIM
LOCAL_QUERY_WIDTH = QUERY_WIDTH // TP_SIZE
# The local K (or V) projection width, and sparse_sdpa's v_dim: the V columns of every local head.
LOCAL_KV_WIDTH = LOCAL_KV_HEADS * HEAD_DIM
# One packed cache row, [V_0 .. V_{n-1} | K_0 .. K_{n-1}] over the n local K/V heads: 512 bf16 at TP4/TP2, 1024 at
# TP1 (2048 bytes per token per layer: the two heads' caches side by side).
KV_ROW_WIDTH = 2 * LOCAL_KV_WIDTH
SPARSE_QUERY_HEADS = 32  # sparse_sdpa's query heads: the local heads padded to one tile row of heads

INDEX_QUERY_HEADS = DIMS.index_query_heads
INDEX_QUERY_HEADS_PER_DEVICE = INDEX_QUERY_HEADS // TP_SIZE
if QUERY_HEADS % TP_SIZE or INDEX_QUERY_HEADS % TP_SIZE or QUERY_HEADS_PER_DEVICE > SPARSE_QUERY_HEADS:
    raise ValueError(f"QSA heads do not shard over TP={TP_SIZE}")
INDEX_KV_HEADS = DIMS.index_kv_heads
INDEX_HEAD_DIM = DIMS.index_head_dim
COMPRESS_RATIO = DIMS.index_compress_ratio
TOKEN_BUDGET = DIMS.index_budget
BLOCK_TOPK = TOKEN_BUDGET // COMPRESS_RATIO
# Position-bounded block top-k (M4 W3; [[2026-11-21 - q38fn topk bound]]): every top-k over the allocated block row
# searches only its first ``min(max(complete_blocks, BLOCK_TOPK), blocks)`` columns, ``complete_blocks`` the largest
# ``(P + 1) >> 2`` among the call's rows, through topk_large_indices' device-side ``valid_length_tensor`` (derived in
# the trace from the position, so one capture serves every position). The blocks past a row's position carry
# INDEXER_MASK_VALUE and rank below every valid (ReLU, >= 0) score, and the selection keeps only the first
# ``min(complete_blocks, BLOCK_TOPK)`` slots of each row, so the kept slots and their order are unchanged (bitwise,
# ties included: tests/test_topk_bound_device.py). Always on.
# Position-bounded indexer (M4 W5; [[2026-11-21 - q38fn indexer len]]): every indexer_score_dsa call whose block top-k is
# bounded passes the same device scalar as ``kv_len_tensor``, so the indexer scores (and writes) only the
# first ceil32(bound) columns, with those bands dealt over the whole core grid, instead of the whole allocated row. The
# columns past the bound are left unwritten (stale): sound because the only reader of the score row past the merge is
# the bounded top-k, which stops at the bound; the scores below it are bitwise the full call's (an unbounded top-k
# would read the stale columns). Always on.
# Position-bounded slab selection (W24; [[2026-11-23 - q38fn prefill traces]]): the streamed prefill's slab scores,
# their TP sum (all-gather), the causal block masks and the block top-k run over the first ``score_blocks`` columns of
# the compressed block row -- the smallest multiple of ``QWEN38_SLAB_SCORE_GRANULE`` blocks (default 4096 = 16k tokens)
# holding the slab's last-row top-k bound (:func:`slab_score_blocks`) -- instead of the allocated row, and each score
# tile's indexer call is bounded on device by its score block's top-k bound (``kv_len_tensor``, as the bounded indexer
# does for the chunk forms). Bitwise: the block top-k reads only the columns below its bound (at most the width), its
# order does not depend on the row width (W3), and every column below the bound is computed as before. Always on.
SLAB_SCORE_GRANULE_ENV = "QWEN38_SLAB_SCORE_GRANULE"
DEFAULT_SLAB_SCORE_GRANULE = 4096
# Key-split sparse_sdpa (M4 W7; [[2026-11-21 - q38fn sdpa split]]): every sparse_sdpa call passes num_key_splits, so a
# query row's selected keys (up to TOKEN_BUDGET + tail, 65 chunks of 32) are dealt over that many cores at run time and
# the partial softmax states merged up a tree (flash decode) instead of one core walking all chunks: 254 -> 44 us per
# decode row at 2,048 keys. The op caps the count so rows x splits fits the grid (the 32-row tile gets 3; 128-row
# slabs none), so the MTP verify runs sparse_sdpa on its R live rows only (see _sparse_sdpa). Not bitwise: the
# softmax partials are combined in a different order (bf16 running state, like the unsplit op's chunk-to-chunk
# state). Counts (measured, tools/m4/sdpa_split_check.py, 2,048 keys): 16 for one row (254 -> 44 us), 8 for more
# (R = 5: 254 -> 59 us; 16 is 64, the gather becomes DRAM bound); prefill tiles (>= 32 rows) are not split.
# ``QWEN38_SDPA_SPLIT=0`` is the off switch (one core per row, all rows); an integer >= 2 sets one count for every
# split call.
_SDPA_SPLIT_ENV = os.environ.get("QWEN38_SDPA_SPLIT", "1")
SDPA_SPLIT = _SDPA_SPLIT_ENV != "0"
SDPA_SPLIT_OVERRIDE = int(_SDPA_SPLIT_ENV) if _SDPA_SPLIT_ENV not in ("0", "1") else None
# Per call-site role (M4 W9, [[2026-11-22 - q38fn sdpa split mtp]]), each under the master switch above:
# ``decode`` the backbone's 1-row decode (and TP4's lanes), ``verify`` the backbone's MTP verify rows (R = 2..31),
# ``draft`` every call of the MTP layer's own QSA (its 1-row draft steps and its R-row alignment on the verify pass).
# ``QWEN38_SDPA_SPLIT_<ROLE>=0`` keeps that role on the one-core-per-row program (bitwise the unsplit op).
# Default: every role split. MTP 4 acceptance over 81 prompt pairs (13 + 2 long prompts greedy, 26 seeded sampled,
# 262k and 32k builds) moves with no systematic direction for any role mix (all vs off: 32 up / 37 down, sign test
# p = 0.63, mean +3 % tokens per pass): the drafts flip on near ties after any perturbation (even the one split
# 1-row step after the prefill). The draft split saves 0.7 ms per pass at 32k (65.3 vs 66.1 ms).
SDPA_SPLIT_ROLE_DEFAULTS = {"decode": "1", "verify": "1", "draft": "1"}
SDPA_SPLIT_ROLES = {
    role: os.environ.get(f"QWEN38_SDPA_SPLIT_{role.upper()}", default) != "0"
    for role, default in SDPA_SPLIT_ROLE_DEFAULTS.items()
}


# Multi-core block top-k (M4 W11; [[2026-11-22 - q38fn topk multicore]]): the decode, MTP verify and MTP draft top-k
# pass topk_large_indices' ``num_row_splits``, so a row's 512-wide chunks are dealt over up to that many cores at run
# time (from the device search bound) and the survivors merged up a binomial tree, instead of one core walking every
# chunk (the op's Classic body for rows past 32 chunks: 279 us per call on the 262k build's 65,536-block row). 1 row:
# 32 splits (279 -> 18 us at the full row, unchanged at short bounds); the verify's R live rows: 64 requested (the op
# caps it at cores / R: 22 for R = 5, 279 -> 20 us), on the live rows only (see _materialize_rows_chunk). Not bitwise:
# the kept values are the same multiset, but which of several blocks with exactly the k-th score are kept, and the
# order of tied blocks, can change (the Classic body's choice among ties is itself arbitrary: neither lowest nor
# highest index). Prefill chunks, slabs and TP4's lanes keep the one-core-per-row bodies. ``QWEN38_TOPK_MULTICORE=0``
# is the off switch; an integer >= 2 sets one requested count for every split call; per role
# ``QWEN38_TOPK_MULTICORE_{DECODE,VERIFY,DRAFT}=0`` (the roles as for the sdpa split below).
_TOPK_MULTICORE_ENV = os.environ.get("QWEN38_TOPK_MULTICORE", "1")
TOPK_MULTICORE = _TOPK_MULTICORE_ENV != "0"
TOPK_MULTICORE_OVERRIDE = int(_TOPK_MULTICORE_ENV) if _TOPK_MULTICORE_ENV not in ("0", "1") else None
TOPK_MULTICORE_ROLES = {
    role: os.environ.get(f"QWEN38_TOPK_MULTICORE_{role.upper()}", "1") != "0" for role in ("decode", "verify", "draft")
}
# Segmented fused top-k for wide prefill slab rows (T12; [[2026-11-26 - q38fn t12 streaming topk]]): the slab score
# blocks' top-k passes topk_large_indices' ``fused_long_rows``, so a score row of more than 32 chunks of 512 (score
# width > 16384 blocks: slab depth past ~64k tokens) is reduced in fused 32-chunk segments (exact (value, stamp) order
# inside a segment, segments merged by value) instead of the Classic body (every chunk merged by value): ~1.7x less
# top-k compute per chunk there. NOT bitwise: the kept values are the same multiset, but which blocks tied at the k-th
# score are kept, and the order of tied blocks, follow the segmented rule instead of Classic's merge network. Rows of
# at most 32 chunks (the 32k build, slabs below ~64k) are unchanged. Needs a build with the op parameter (core-op
# commit on ``q38fn/topk-stream-op``). Default ON (user-approved after gate v2, [[2026-11-26 - q38fn nb gate recal]]:
# oracle sets bitwise, depth 64k-160k KL vs the Classic order 0.0099, inside the benign controls' range).


# The plain batched lanes as B 1-row decode steps (M4 W14a, [[2026-11-22 - q38fn lanes tp2]]): each lane's row is
# computed as its own 1-row step computes it, so a lane's tokens are bitwise those of a separate 1-row run:
# * per-row search bounds: lane u's indexer call and its block top-k take lane u's own bound (topk_bound_value of P_u,
#   ``Qwen38TTNNQSA*LaneInputs.topk_valid_lengths``) instead of the largest lane's (the multi-core top-k deals a row's
#   chunks by its bound, so a larger bound can reorder tied blocks); the top-k runs once per lane row;
# * the 1-row split counts: the block top-k's ``num_row_splits`` and sparse_sdpa's ``num_key_splits`` per lane row
#   are the 1-row decode step's (32 / 16; the ops cap them at grid / rows);
# * the per-lane indexer form by default (the wide form scores every lane's whole allocated row, unbounded).
# Default on at TP1 / TP2; TP4's lanes keep their measured form (the largest lane's bound, the multi-row counts, the
# wide indexer). Tests may flip the module attribute.
LANES_AS_DECODE = TP_SIZE != 4


def topk_row_splits(rows: int, role: str) -> int | None:
    """topk_large_indices' ``num_row_splits`` for a block top-k over ``rows`` rows of a call-site ``role``
    (``TOPK_MULTICORE_ROLES``). None: the one-core-per-row program."""

    if role not in TOPK_MULTICORE_ROLES:
        raise ValueError(f"unknown block top-k split role {role!r}")
    if not TOPK_MULTICORE or not TOPK_MULTICORE_ROLES[role] or rows >= CHUNK_ROWS:
        return None
    if TOPK_MULTICORE_OVERRIDE is not None:
        return TOPK_MULTICORE_OVERRIDE
    return 32 if rows == 1 else 64


# L1 KV staging of the prefill sparse_sdpa (W40; [[2026-11-24 - q38fn sparse sdpa]]): a one-core-per-row call of at
# least ``QWEN38_SDPA_L1_STAGE_MIN_ROWS`` query rows passes ``kv_l1_stage_rows``, so the op's worker cores first copy a
# window of cache rows into their L1 (``QWEN38_SDPA_L1_STAGE_KB`` per core) and gather every selected key inside it
# from L1 instead of DRAM (the prefill call is bound by its DRAM gather: every slab row reads 2 MB of 1 KB rows from
# the same region). Bitwise: only where the bytes come from changes. The window ends at ``kv_valid_rows``: the slab's
# exclusive end P + rows (a paged cache: the pool rows of the request's pages, the physical span holding most of them),
# a host hint the op does not hash (a stale one only costs speed); without one the window is staged only when the
# whole cache fits.
SDPA_L1_STAGE_KB = int(os.environ.get("QWEN38_SDPA_L1_STAGE_KB", "1024"))
SDPA_L1_STAGE_MIN_ROWS = int(os.environ.get("QWEN38_SDPA_L1_STAGE_MIN_ROWS", "128"))

# The one-core-per-row sparse_sdpa calls (prefill chunks / slabs, unsplit verify rows; T6,
# [[2026-11-26 - q38fn t6 sparse sdpa]]), both bitwise:
#  - ``qk_start_dim = LOCAL_KV_WIDTH``: every query head is zero over the packed row's V columns, so the QK product skips
#    them;
#  - with at most 16 local heads (TP2 / TP4), the query is padded to 16 heads instead of 32 and the op runs on 16x32
#    tiles, half the per-key-chunk compute. The output then has 16 heads.
# Key-split calls (decode, draft, split verify) keep the 32-head query and the full product.
# The 16-head program's smaller query / state CBs leave room for a larger staging window:
# ``QWEN38_SDPA_L1_STAGE_KB_H16`` per core (default 1152 KB: 126,720 rows on 110 cores; the op fits up to ~1270 KB, but
# the model keeps L1 buffers near the top of L1, W40b saw one at 1,481,920 B, which caps the CBs' end ~1184 KB).
SPARSE_HALF_TILE_HEADS = 16
SDPA_L1_STAGE_KB_H16 = int(os.environ.get("QWEN38_SDPA_L1_STAGE_KB_H16", "1152"))


def sparse_query_heads(one_core_per_row: bool) -> int:
    """sparse_sdpa's padded query head count: 16 (16x32 tiles) for a one-core-per-row call when the local heads fit,
    else ``SPARSE_QUERY_HEADS``."""

    if one_core_per_row and QUERY_HEADS_PER_DEVICE <= SPARSE_HALF_TILE_HEADS:
        return SPARSE_HALF_TILE_HEADS
    return SPARSE_QUERY_HEADS


def sdpa_l1_stage_window(
    rows: int,
    cache_rows: int,
    row_bytes: int,
    num_cores: int,
    *,
    valid_end: int | None,
    page_row=None,
    page_size: int | None = None,
    stage_kb: int | None = None,
    min_rows: int | None = None,
) -> tuple[int | None, int | None]:
    """``(kv_l1_stage_rows, kv_valid_rows)`` of a one-core-per-row sparse_sdpa over ``rows`` query rows on a cache of
    ``cache_rows`` rows of ``row_bytes``; ``(None, None)`` leaves the call unstaged. ``valid_end`` is the logical
    exclusive end of the written rows (None: unknown); ``page_row`` / ``page_size`` the request's host page-table row
    when the cache is a paged pool (the window is then placed in pool rows)."""

    stage_kb = SDPA_L1_STAGE_KB if stage_kb is None else int(stage_kb)
    min_rows = SDPA_L1_STAGE_MIN_ROWS if min_rows is None else int(min_rows)
    if stage_kb <= 0 or rows < min_rows:
        return None, None
    capacity = (stage_kb * 1024 // int(row_bytes)) * int(num_cores)
    if capacity <= 0:
        return None, None
    if valid_end is None:
        # no hint: the op places the window at the cache's end, useful only when the whole cache fits
        return (capacity, None) if page_row is None and cache_rows <= capacity else (None, None)
    valid_end = min(int(valid_end), int(cache_rows))
    if page_row is None:
        return capacity, valid_end
    # paged: the request's pages [0, ceil(valid_end / page_size)) in pool rows; the window end that holds the most of
    # them (a sliding window over the sorted pages; a fresh allocation is one contiguous run), the latest on ties
    page_size = int(page_size)
    pages = sorted({int(page_row[i]) for i in range(-(-valid_end // page_size))})
    span = max(1, capacity // page_size)
    best, best_end, lo = 0, pages[-1] + 1, 0
    for hi, page in enumerate(pages):
        while page - pages[lo] >= span:
            lo += 1
        if hi - lo + 1 >= best:  # ties: the later span (the causal tail every row reads)
            best, best_end = hi - lo + 1, page + 1
    return capacity, min(best_end * page_size, int(cache_rows))


def sdpa_key_splits(rows: int, role: str | None = None) -> int | None:
    """sparse_sdpa's ``num_key_splits`` for ``rows`` query rows of a call-site ``role`` (``SDPA_SPLIT_ROLES``; None:
    only the master switch applies). None: the one-core-per-row program."""

    if role is not None and role not in SDPA_SPLIT_ROLES:
        raise ValueError(f"unknown sparse_sdpa split role {role!r}")
    if not SDPA_SPLIT or rows >= CHUNK_ROWS or (role is not None and not SDPA_SPLIT_ROLES[role]):
        # A prefill tile (32 or more rows) stays one core per row: the op could give it 3 splits (260 -> 185 us),
        # little against the prefill, and it would change the prefilled cache every later token reads.
        return None
    if SDPA_SPLIT_OVERRIDE is not None:
        return SDPA_SPLIT_OVERRIDE
    return 16 if rows == 1 else 8


# The served fused decode path (TP4 only: FUSED_TP_ADMITTED) runs one token's five K = 2560 projections as one
# DRAM-sharded linear against a merged weight: device d's columns are [index_q_d | index_k | qg_d | k_pair_d |
# v_pair_d] (index_k is the same on every device), and the fused tails read their windows of the one L1 output shard
# by first tile.  The five separate weights stay for the composed chain and the prefill chunk path; at TP2/TP1 the
# merged weight is not built.
PROJECTION_COLUMNS = (
    ("index_q", INDEX_QUERY_HEADS_PER_DEVICE * INDEX_HEAD_DIM),
    ("index_k", INDEX_HEAD_DIM),
    ("qg", 2 * LOCAL_QUERY_WIDTH),
    ("k", LOCAL_KV_WIDTH),
    ("v", LOCAL_KV_WIDTH),
)
PROJECTIONS_WIDTH = sum(width for _, width in PROJECTION_COLUMNS)  # 3840 at TP4
PROJECTION_FIRST_TILE = {
    name: sum(width for _, width in PROJECTION_COLUMNS[:index]) // ttnn.TILE_SIZE
    for index, (name, _) in enumerate(PROJECTION_COLUMNS)
}  # TP4: index_q 0, index_k 4, qg 8, k 104, v 112
# The ttnn/fused/qsa_* programs follow the process's TP (fused/qsa_block's geometry); which of them serve at a width is
# fused/registry.py TP_ADMITTED. The merged projection weight (the fused tails' one-linear form) is built at TP4 only:
# at TP2/TP1 the tails read the separate linears' shards.
FUSED_TP_ADMITTED = TP_SIZE == 4
# TP2 (QS1): the merged weight is the only resident copy of the five projections (from_checkpoint builds no separate
# weights: ~+0 DRAM). The decode programs run it as one linear (bitwise the five: each output tile sums its K tiles in
# the one-reader order whatever the other columns; measured -25 us per call q38, -23 us a3b) and every other path reads
# column windows of its output (decode chains, prefill chunks / slabs / row groups: one merged linear, then whole-tile
# column slices, the same bits). A container built with the separate weights (the dev tests' random ones) keeps them.
MERGED_ONLY_TP = TP_SIZE == 2
PROJECTION_WIDTH = dict(PROJECTION_COLUMNS)
# The chunk row counts the qsa_rows chunk programs serve (measured, trace replay at TP2/TP1: see the U3 lab note).
# Program 1 (score merge): TP4 its validated 32-row tile; TP2 also the 128-row chunk, whose rows the merge splits over
# cores (32 rows -20 us, 128 rows -53 us against the chain); TP1 has no merge.  Program 3 (selection): TP4's 32-row tile
# only -- at TP2/TP1 the per-row selection program is no faster than the chain on 32 rows and slower on 128 (+23 us
# TP2, +65 us TP1), so the chain serves.
ROWS_SCORE_FUSED_ROWS = (CHUNK_ROWS,) if TP_SIZE == 4 else (CHUNK_ROWS, LONG_CHUNK_ROWS)
ROWS_SELECTION_FUSED_ROWS = (CHUNK_ROWS,) if TP_SIZE == 4 else ()
# M4 W16c: on a paged state the chain needs one more step, the pool-row translation of all 2080 ids of every row
# (qsa_pages.paged_rows_composed, ~150 us per QSA layer on the 32-row verify tile at TP2), while the selection program's
# PAGED form maps the ids as it writes them: a paged chunk takes the program at every width (the verify tile and the
# 128-row chunk).
PAGED_ROWS_SELECTION_FUSED_ROWS = (CHUNK_ROWS, LONG_CHUNK_ROWS)
# U6 (MTP): the verify rows' main tail program (qsa_rows main_tail_rows): TP4's flat KV stage; D40 step B also TP2's,
# flat or paged (the stage translates its two blocks through table row 0), with program 5 (post_attention_rows) for the
# gate. TP1 (two local K/V heads) keeps the composed projections and packed KV write.
# QWEN38_QSA_ROWS_MAIN_TAIL=0: the chain at TP2.
ROWS_MAIN_TAIL_FUSED = TP_SIZE == 4 or (
    TP_SIZE == 2 and os.environ.get("QWEN38_QSA_ROWS_MAIN_TAIL", "1") != "0"
)
# D40 step A (D38 option A): the verify form's score gather / merge, top-k and selection run on the R live rows only
# (rows past R never reach the gather, the merge, the selection or sparse_sdpa's index slice). Bitwise: the gather
# moves bytes, and the merge and the selection are per-row programs (tests/test_qsa_block_device.py per row). The R-row
# block mask is cut once per pass in derive_qsa_verify_inputs. QWEN38_QSA_LIVE_ROWS=0: the 32-row form. TP2 only (the
# width it is proven at); TP4 keeps the 32-row form.
QSA_LIVE_ROWS = TP_SIZE == 2 and os.environ.get("QWEN38_QSA_LIVE_ROWS", "1") != "0"
# D40 step D: the R-row views through the attention at TP2: the fused main tail writes only the sparse query's R live
# rows (no query slice before the live sparse_sdpa) and program 5 reads the R-row attention, zero-filling the tile rows
# past it (no pad after it). Bitwise: the same bytes reach every op. QWEN38_QSA_LIVE_VIEWS=0: slice / pad.
QSA_LIVE_VIEWS = TP_SIZE == 2 and os.environ.get("QWEN38_QSA_LIVE_VIEWS", "1") != "0"
# DQ1 ([[2026-12-09 - q38fn qsa lanes batching]]): a batch pass's QSA layer runs its lanes around one hidden gather, one
# set of the five projections, one out-projection and one reduce-scatter on the lane-major batch tile
# (Qwen38TTNNQSA.forward_verify_shared); each lane's tails stay its own. QWEN38_QSA_LANES_SHARED=0: the per-lane body.
QSA_LANES_SHARED_ENV = "QWEN38_QSA_LANES_SHARED"


def qsa_lanes_shared_from_env(environ: Mapping[str, str] | None = None) -> bool:
    return (os.environ if environ is None else environ).get(QSA_LANES_SHARED_ENV, "1").strip() != "0"


# DQ2 ([[2026-12-09 - q38fn qsa tails batching]]): inside the shared body, the lanes' sparse_sdpa runs as one call over
# their B*R rows (one KV pool, pool-row indices, each row's B=1 key-split count) and program 5 gates the lane-major
# attention with the shared qg tile. QWEN38_QSA_LANES_SDPA=0: per-lane sdpa and gate (DQ1's body).
QSA_LANES_SDPA_ENV = "QWEN38_QSA_LANES_SDPA"


def qsa_lanes_sdpa_from_env(environ: Mapping[str, str] | None = None) -> bool:
    return (os.environ if environ is None else environ).get(QSA_LANES_SDPA_ENV, "1").strip() != "0"


# DQ2 item B: the shared body's five projections stacked into one tile once per layer, so each lane takes one row move
# (its rows of all five) instead of five, and the fused tails read their windows of it (the PROJECTION_FIRST_TILE
# offsets, as the TP4 merged projection's). Rides on the merged sparse_sdpa body (the gate reads the stack's qg window).
QSA_LANES_STACK_ENV = "QWEN38_QSA_LANES_STACK"


def qsa_lanes_stack_from_env(environ: Mapping[str, str] | None = None) -> bool:
    return (os.environ if environ is None else environ).get(QSA_LANES_STACK_ENV, "1").strip() != "0"


def live_neg_mask_applies(rows: int) -> bool:
    """Whether a verify pass of ``rows`` live rows cuts its R-row block mask (``live_neg_mask``; D40 step A)."""

    return QSA_LIVE_ROWS and TP_COLLECTIVES and rows < CHUNK_ROWS

MAX_CONTEXT = DIMS.max_position_embeddings
MAX_COMPRESSED_BLOCKS = MAX_CONTEXT // COMPRESS_RATIO
# The fused block-score gather moves the score row as pages of this many bf16 columns (2 KB): ttnn.all_gather's
# kernel headers refuse a page of 65,536 bytes or more (the whole row is 65,536 bytes at a 131072-token context).
SCORE_GATHER_PAGE = 1024
CACHE_WRITE_ROWS = 32
QSA_CACHE_CAPACITY_ALIGNMENT = COMPRESS_RATIO * CACHE_WRITE_ROWS
MIN_QSA_CACHE_CAPACITY = max(QSA_CACHE_CAPACITY_ALIGNMENT, BLOCK_TOPK * COMPRESS_RATIO)
MAX_SPECULATIVE_STEPS = 4
MASKED_INDEX = 0xFFFFFFFF

# Regular QSA needs TOKEN_BUDGET plus at most COMPRESS_RATIO-1 tail tokens.
# Reusing a frozen MTP selection can extend that tail by four draft positions.
MAX_REUSE_TAIL = COMPRESS_RATIO - 1 + MAX_SPECULATIVE_STEPS
MAX_SELECTED_TOKENS = TOKEN_BUDGET + MAX_REUSE_TAIL
SPARSE_INDEX_CAPACITY = math.ceil(MAX_SELECTED_TOKENS / ttnn.TILE_SIZE) * ttnn.TILE_SIZE

# Position-generic decode derives every position-dependent quantity on device from a UINT32 position scalar, so one
# graph serves every position. The query is row 0 of its own tile and the fixed indexer window is the tile past the
# last resident block, so every resident column is unmasked for that row; blocks at or past the complete-block count
# are hidden by adding the most negative finite BF16 value to their scores.
INDEXER_MASK_VALUE = -3.3895313892515355e38
KV_ROW_MASK = CACHE_WRITE_ROWS - 1
KV_BLOCK_START_MASK = 0xFFFFFFFF ^ KV_ROW_MASK
ALL_ONES_U32 = 0xFFFFFFFF


def require_tp4_body(body: str) -> None:
    """The MTP lanes verify body (and its fused programs) is built for TP4 only: at TP2/TP1 it refuses cleanly. The
    plain batched-lane body (MTP off) serves at every TP (M4 W14a)."""

    if TP_SIZE != 4:
        raise NotImplementedError(f"the QSA {body} is TP4 only; this process runs QWEN38_TP={TP_SIZE}")


def validate_qsa_cache_capacity(allocated_context: int) -> int:
    """Validate physical cache capacity without changing model semantics."""

    if isinstance(allocated_context, bool) or not isinstance(allocated_context, int):
        raise TypeError(f"QSA allocated context must be an integer, got {allocated_context!r}")
    if not MIN_QSA_CACHE_CAPACITY <= allocated_context <= MAX_CONTEXT:
        raise ValueError(
            f"QSA allocated context must be in [{MIN_QSA_CACHE_CAPACITY}, {MAX_CONTEXT}], " f"got {allocated_context}"
        )
    if allocated_context % QSA_CACHE_CAPACITY_ALIGNMENT:
        raise ValueError(
            f"QSA allocated context must be aligned to {QSA_CACHE_CAPACITY_ALIGNMENT} tokens, "
            f"got {allocated_context}"
        )
    return allocated_context


# Each expansion gather reads half the budget: the pinned runtime's ROW_MAJOR
# gather is exact only through its 1920-element single-core factory (the
# multi-core one past that width misplaces every slice not 64-byte aligned),
# and 4 KiB halves keep the joining concat on its aligned single-launch path.
EXPANSION_GATHER_WIDTH = TOKEN_BUDGET // 2


def qsa_row_constants() -> dict[str, torch.Tensor]:
    """Host values of the module's replicated UINT32 ROW_MAJOR rows, ``[1, 1, 1, width]`` int64.

    ``rep_index_lo`` / ``rep_index_hi`` gather each of the ``BLOCK_TOPK`` block starts four times (the two-gather form
    of a last-dim ``repeat_interleave``) and ``block_offsets`` adds the offset inside each block; ``sentinel_pad``
    completes the sparse row. The two step rows are twice ``SPARSE_INDEX_CAPACITY`` wide so one slice yields the mask
    row for any count. ``slot_zero`` is the metadata slot the generic body hands ``update_padded_kv_cache``.
    """

    ones = torch.full((SPARSE_INDEX_CAPACITY,), MASKED_INDEX)
    zeros = torch.zeros(SPARSE_INDEX_CAPACITY, dtype=torch.int64)
    rep_index = torch.arange(BLOCK_TOPK).repeat_interleave(COMPRESS_RATIO)
    rows = {
        "slot_zero": torch.zeros(1, dtype=torch.int64),
        "block_offsets": torch.arange(COMPRESS_RATIO).repeat(BLOCK_TOPK),
        "rep_index_lo": rep_index[:EXPANSION_GATHER_WIDTH],
        "rep_index_hi": rep_index[EXPANSION_GATHER_WIDTH:],
        "sentinel_pad": torch.full((SPARSE_INDEX_CAPACITY - TOKEN_BUDGET,), MASKED_INDEX),
        "arange_row": torch.arange(SPARSE_INDEX_CAPACITY),
        "keep_step": torch.cat([ones, zeros]),
        "sentinel_step": torch.cat([zeros, ones]),
    }
    return {name: values.to(torch.int64).reshape(1, 1, 1, -1) for name, values in rows.items()}


QSA_ROW_WIDTHS = {name: int(values.shape[-1]) for name, values in qsa_row_constants().items()}
# Eager per-token rows kept per mesh before the oldest is released.
SHARED_ROW_CACHE = 8
# Regime split: while the budget covers every complete block, scoring only orders the row, so the natural-order row
# could replace it. Off: the order changes the sparse_sdpa accumulation and the bf16 output moves past one ulp. The
# constructor's regime_split overrides the default per layer.
QSA_INDEXER_REGIME_SPLIT = False


def qsa_natural_row_regime(complete_blocks: int, *, regime_split: bool = QSA_INDEXER_REGIME_SPLIT) -> bool:
    """True when the row is every causal token in natural order and no block is scored.

    Without a complete block that is the only row; with the split on it also covers ``complete_blocks <= BLOCK_TOPK``,
    where the oracle selects every block and only the order inside the row differs.
    """

    if isinstance(complete_blocks, bool) or not isinstance(complete_blocks, int) or complete_blocks < 0:
        raise ValueError(f"complete block count must be a non-negative integer, got {complete_blocks!r}")
    return complete_blocks == 0 or (regime_split and complete_blocks <= BLOCK_TOPK)


def emulate_block_expansion(starts: torch.Tensor) -> torch.Tensor:
    """Host form of the device expansion of ``BLOCK_TOPK`` block starts, ``[TOKEN_BUDGET]`` int64.

    Two gathers of the start row with the half ``rep_index`` rows, their
    concat, and the UINT32 add of ``block_offsets``.
    """

    rows = {name: values.reshape(-1) for name, values in qsa_row_constants().items()}
    starts = starts.reshape(-1).to(torch.int64)
    if starts.numel() != BLOCK_TOPK:
        raise ValueError(f"block expansion takes {BLOCK_TOPK} starts, got {starts.numel()}")
    repeated = torch.cat([starts[rows["rep_index_lo"]], starts[rows["rep_index_hi"]]])
    return (repeated + rows["block_offsets"]) & MASKED_INDEX


def emulate_step_window(step: torch.Tensor, count: int) -> torch.Tensor:
    """Host form of the one-slice mask row: ``count`` leading entries of the step's first half."""

    if not 0 <= count <= SPARSE_INDEX_CAPACITY:
        raise ValueError(f"step window count must be in [0, {SPARSE_INDEX_CAPACITY}], got {count}")
    return step[..., SPARSE_INDEX_CAPACITY - count : 2 * SPARSE_INDEX_CAPACITY - count]


def emulate_sparse_row(
    expanded: torch.Tensor | None, *, complete_token_count: int, tail_start: int, context_length: int
) -> torch.Tensor:
    """Host form of the materialized sparse row, ``[SPARSE_INDEX_CAPACITY]`` int64.

    ``expanded`` is the ``TOKEN_BUDGET``-wide expansion of the top-k slots
    (``None`` selects every causal token in natural order).  The device
    builds the same bytes from the template ``[expanded | sentinel_pad]``,
    the keep window and the tail-and-sentinel row.
    """

    rows = {name: values.reshape(-1) for name, values in qsa_row_constants().items()}
    if expanded is None:
        if tail_start or complete_token_count:
            raise ValueError("a natural-order row has no scored blocks")
        return rows["arange_row"] | emulate_step_window(rows["sentinel_step"], context_length)
    valid_count = complete_token_count + context_length - tail_start
    template = torch.cat([expanded.reshape(-1).to(torch.int64), rows["sentinel_pad"]])
    keep = emulate_step_window(rows["keep_step"], complete_token_count)
    tail_ids = rows["arange_row"] + (tail_start - complete_token_count)
    tail = tail_ids & emulate_step_window(rows["sentinel_step"], complete_token_count)
    return (template & keep) | tail | emulate_step_window(rows["sentinel_step"], valid_count)


def _shape(tensor) -> tuple[int, ...]:
    return tuple(int(item) for item in tensor.shape)


def _tensor_key(tensor) -> tuple[str, int]:
    tensor_id = getattr(tensor, "tensor_id", None)
    if callable(tensor_id):
        tensor_id = tensor_id()
    return ("ttnn", int(tensor_id)) if tensor_id is not None else ("python", id(tensor))


def _deallocate(*tensors) -> None:
    seen: set[tuple[str, int]] = set()
    for tensor in tensors:
        if tensor is None:
            continue
        key = _tensor_key(tensor)
        if key in seen:
            continue
        seen.add(key)
        ttnn.deallocate(tensor)


def _cache_dir(
    root: str | Path,
    checkpoint: Qwen38Checkpoint,
    mesh_contract: Qwen38MeshContract,
    tt_metal_sha: str,
    source_kind: str,
    layer_index: int,
) -> Path:
    if layer_index < 0:
        raise ValueError("QSA layer index must be nonnegative")
    if source_kind not in ("backbone", "mtp"):
        raise ValueError(f"unknown QSA checkpoint source {source_kind!r}")
    if len(tt_metal_sha) != 40 or any(character not in "0123456789abcdef" for character in tt_metal_sha):
        raise ValueError(f"tt_metal_sha must be a lowercase 40-hex revision, got {tt_metal_sha!r}")
    physical = "-".join(str(value) for value in mesh_contract.physical_ids)
    path = (
        Path(root).resolve()
        / "qsa"
        / f"index-{INDEX_SHA256}"
        / f"config-{checkpoint.config.config_sha256}"
        / f"tt-metal-{tt_metal_sha}"
        / f"mesh-1x{TP_SIZE}-physical-{physical}"
        / source_kind
        / f"layer-{layer_index:02d}"
    )
    path.mkdir(parents=True, exist_ok=True)
    return path


def _require_shape(tensor, expected: tuple[int, ...], label: str) -> None:
    if _shape(tensor) != expected:
        raise RuntimeError(f"{label} shape must be {list(expected)}, got {tensor_metadata(tensor)}")


def fp_allocate_rows(rows: int, width: int, mesh):
    """An uninitialized ``[1, 1, rows, width]`` bf16 TILE DRAM tensor (a row group's gated rows, filled pass by pass)."""

    return ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, rows, width]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )


def _gather_hidden(hidden_sharded, memory_config):
    """The TP all-gather of the hidden-sharded rows into ``memory_config``; at TP1 the rows are already the whole hidden
    state and are copied there (a new tensor: the caller releases it, the input stays the caller's)."""

    if TP_COLLECTIVES:
        # the fused GR read that produced these rows may have gathered them already (fused/gr_read gather_into)
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_read as fused_gr_read

        full_hidden = fused_gr_read.take_gathered(hidden_sharded, memory_config)
        if full_hidden is not None:
            return full_hidden
        return ttnn.all_gather(hidden_sharded, dim=3, cluster_axis=TP_AXIS, memory_config=memory_config)
    if memory_config == ttnn.DRAM_MEMORY_CONFIG:
        full_hidden = ttnn.clone(hidden_sharded, memory_config=memory_config)
    else:
        full_hidden = ttnn.to_memory_config(hidden_sharded, memory_config)
    if same_buffer(full_hidden, hidden_sharded):
        raise RuntimeError("QSA TP1 hidden copy returned its input")
    _retag_tensor(full_hidden, reference=hidden_sharded, shard_dim=None)
    return full_hidden


def _sum_over_tp(partial, topology):
    """The TP sum of per-device partial rows already marked local partial; consumes ``partial``. TP4: ``all_reduce``
    (DRAM); on these ROW_MAJOR rows it runs its all_broadcast + moreh_sum composite, no reduce-scatter (the
    all_broadcast's semaphores are in L1 too, but that path did not reproduce the race on the 4-chip simulator).
    TP2: :func:`_sum_pair_by_gather`. TP1: the one partial is the sum."""

    if not TP_COLLECTIVES:
        return partial
    if TP_SIZE == 2:
        return _sum_pair_by_gather(partial)
    total = ttnn.all_reduce(partial, cluster_axis=TP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG, topology=topology)
    _deallocate(partial)
    return total


def _sum_pair_by_gather(partial):
    """The two devices' partial rows ``[1, 1, R, W]`` (BF16 ROW_MAJOR) summed as an all-gather and one local add,
    identically on both devices (device 0's rows + device 1's, one BF16 rounding).

    ``ttnn.all_reduce`` allocates its internal global semaphores at enqueue with no L1_SMALL option, the hazard of the
    reduce-scatter's (REDUCE_SCATTER_KWARGS); the all-gather has none. The rows travel as SCORE_GATHER_PAGE-column pages
    (the fused score merge's form: an all-gather page must stay under 64 KB)."""

    rows, width = _shape(partial)[2], _shape(partial)[3]
    page = SCORE_GATHER_PAGE if width % SCORE_GATHER_PAGE == 0 else width
    pages = rows * (width // page)
    if 2 * page >= 1 << 16:
        raise ValueError(f"QSA score rows of {width} columns have no all-gather page under 64 KB")
    dram = ttnn.DRAM_MEMORY_CONFIG
    paged = ttnn.reshape(partial, (1, 1, pages, page))
    gathered = ttnn.all_gather(paged, dim=2, cluster_axis=TP_AXIS, memory_config=dram)
    if not same_buffer(paged, partial):
        _deallocate(paged)
    _deallocate(partial)
    halves = [
        ttnn.slice(gathered, (0, 0, device * pages, 0), (1, 1, (device + 1) * pages, page), memory_config=dram)
        for device in range(TP_SIZE)
    ]
    _deallocate(gathered)
    total_paged = ttnn.add(halves[0], halves[1], memory_config=dram, fast_and_approximate_mode=False)
    _deallocate(*halves)
    total = ttnn.reshape(total_paged, (1, 1, rows, width))
    if not same_buffer(total, total_paged):
        _deallocate(total_paged)
    return total


def _upload_uint32(mesh_device, mesh_contract: Qwen38MeshContract, values: torch.Tensor, *, layout) -> Any:
    tensor = ttnn.from_torch(
        values.to(torch.int64).to(torch.uint32),
        dtype=ttnn.uint32,
        layout=layout,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
    )
    mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)
    return tensor


def _retag_tensor(tensor, *, reference, shard_dim: int | None) -> None:
    """Update mesh metadata after a local-only reshape/transpose/typecast.

    No bytes move here.  Every call follows an operation whose per-coordinate
    values and local shape were checked by the caller.  ``shard_dim=None`` means
    full-shape per-device values (replicated shape metadata); otherwise the
    second axis of the exact 1x4 mesh shards ``shard_dim``.
    """

    topology = reference.tensor_topology()
    placements = [ttnn.PlacementReplicate()]
    placements.append(ttnn.PlacementReplicate() if shard_dim is None else ttnn.PlacementShard(shard_dim))
    tensor.update_tensor_topology(
        ttnn.TensorTopology(topology.distribution_shape(), placements, topology.mesh_coords())
    )


def _canonicalize_zero_allocation_topology(tensor, mesh_contract: Qwen38MeshContract) -> None:
    """Give a ``ttnn.zeros`` result the canonical replicated ``(1, TP_SIZE)`` topology without moving bytes.

    The host fill reports the four workers as one distribution axis while keeping their 2-D mesh coordinates: accept
    only that exact flat representation and relabel it. The device fill (TILE bfloat16/float32 of at least 128 KiB
    per device) already reports the canonical form, which the replicated contract checks exactly.
    """

    topology = tensor.tensor_topology()
    raw_coordinates = tuple(topology.mesh_coords())
    distribution = tuple(int(value) for value in topology.distribution_shape())
    if distribution == (TP_SIZE,):
        coordinates = tuple(tuple(int(value) for value in coordinate) for coordinate in raw_coordinates)
        placements = tuple(type(value).__name__ for value in topology.placements())
        expected_coordinates = tuple((0, column) for column in range(TP_SIZE))
        if coordinates != expected_coordinates or placements != ("PlacementReplicate",):
            raise RuntimeError(
                f"device zero allocation topology is not the exact flat replicated TP{TP_SIZE} form: "
                f"distribution={distribution} coordinates={coordinates} placements={placements}"
            )
        tensor.update_tensor_topology(
            ttnn.TensorTopology(
                ttnn.MeshShape(*mesh_contract.mesh_shape),
                [ttnn.PlacementReplicate(), ttnn.PlacementReplicate()],
                raw_coordinates,
            )
        )
    mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)


def kv_head_of(device: int, slot: int = 0) -> int:
    """The checkpoint K/V head of local K/V slot ``slot`` on device ``device``: the head the slot's query heads read
    (TP4: ``device // 2``; TP2: ``device``; TP1: ``slot``)."""

    if not (0 <= device < TP_SIZE and 0 <= slot < LOCAL_KV_HEADS):
        raise ValueError(f"no local K/V slot {slot} on device {device} at TP={TP_SIZE}")
    return (device * QUERY_HEADS_PER_DEVICE + slot * LOCAL_GROUP_QUERY_HEADS) // QUERY_HEADS_PER_KV_HEAD


def _expanded_pair_kv(weight: torch.Tensor) -> torch.Tensor:
    """Return checkpoint rows as the device-major local K/V heads (:func:`kv_head_of`).

    TP4: ``[kv0, kv0, kv1, kv1]``, so devices 0/1 own independent copies of KV head 0 while devices 2/3 own head 1
    (intentional pair grouping, represented as a sharded topology). TP2 and TP1: ``[kv0, kv1]``, one head per device
    or both on the one device. The result shards over TP on its rows.
    """

    if tuple(weight.shape) != (KV_HEADS * HEAD_DIM, HIDDEN_SIZE):
        raise ValueError(f"QSA K/V checkpoint weight has unexpected shape {tuple(weight.shape)}")
    heads = weight.reshape(KV_HEADS, HEAD_DIM, HIDDEN_SIZE)
    order = [kv_head_of(device, slot) for device in range(TP_SIZE) for slot in range(LOCAL_KV_HEADS)]
    return torch.stack([heads[head] for head in order], dim=0).reshape(EXPANDED_KV_HEADS * HEAD_DIM, HIDDEN_SIZE)


def qsa_device_weight_blocks(
    qg: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor, index_qk: torch.Tensor
) -> dict[str, tuple[torch.Tensor, int | None]]:
    """The host ``[1, 1, K_total, N_total]`` blocks of the device projection weights from the checkpoint ``[out, in]``
    tensors, each with its mesh shard axis (3 or 2; None: replicated): device d's local ``[K, N]`` is the d-th slice
    (``qg`` heads [q_h | gate_h], the local K/V heads of :func:`_expanded_pair_kv`, ``out`` row-parallel, the device's
    index-query heads, the one index key replicated)."""

    index_q = index_qk[: INDEX_QUERY_HEADS * INDEX_HEAD_DIM]
    index_k = index_qk[INDEX_QUERY_HEADS * INDEX_HEAD_DIM :]
    return {
        "qg": (qg.transpose(0, 1).reshape(1, 1, HIDDEN_SIZE, 2 * QUERY_WIDTH), 3),
        "k": (_expanded_pair_kv(k).transpose(0, 1).reshape(1, 1, HIDDEN_SIZE, TP_SIZE * LOCAL_KV_WIDTH), 3),
        "v": (_expanded_pair_kv(v).transpose(0, 1).reshape(1, 1, HIDDEN_SIZE, TP_SIZE * LOCAL_KV_WIDTH), 3),
        "out": (out.transpose(0, 1).reshape(1, 1, QUERY_WIDTH, HIDDEN_SIZE), 2),
        "index_q": (index_q.transpose(0, 1).reshape(1, 1, HIDDEN_SIZE, INDEX_QUERY_HEADS * INDEX_HEAD_DIM), 3),
        "index_k": (index_k.transpose(0, 1).reshape(1, 1, HIDDEN_SIZE, INDEX_HEAD_DIM), None),
    }


def _merged_projections(
    qg: torch.Tensor, k: torch.Tensor, v: torch.Tensor, index_q: torch.Tensor, index_k: torch.Tensor
) -> torch.Tensor:
    """The merged projection weight ``[1, 1, HIDDEN_SIZE, TP_SIZE * PROJECTIONS_WIDTH]`` from the checkpoint tensors
    (``[out, in]`` rows).  Under the same dim-3 shard as the separate weights, device d's ``PROJECTIONS_WIDTH`` columns
    are ``[index_q_d | index_k | qg_d | k_pair_d | v_pair_d]`` in ``PROJECTION_COLUMNS`` order, each block the device's
    block of that separate weight (``index_k`` whole on every device), so the linear against it computes exactly the
    five separate linears' columns side by side."""

    per_device = {
        "index_q": index_q.transpose(0, 1).reshape(HIDDEN_SIZE, TP_SIZE, -1),
        "qg": qg.transpose(0, 1).reshape(HIDDEN_SIZE, TP_SIZE, -1),
        "k": _expanded_pair_kv(k).transpose(0, 1).reshape(HIDDEN_SIZE, TP_SIZE, LOCAL_KV_WIDTH),
        "v": _expanded_pair_kv(v).transpose(0, 1).reshape(HIDDEN_SIZE, TP_SIZE, LOCAL_KV_WIDTH),
    }
    replicated = {"index_k": index_k.transpose(0, 1)}
    blocks = []
    for device in range(TP_SIZE):
        for name, width in PROJECTION_COLUMNS:
            block = replicated[name] if name in replicated else per_device[name][:, device]
            if tuple(block.shape) != (HIDDEN_SIZE, width):
                raise ValueError(
                    f"merged projection block {name} is {tuple(block.shape)}, expected ({HIDDEN_SIZE}, {width})"
                )
            blocks.append(block)
    return torch.cat(blocks, dim=1).reshape(1, 1, HIDDEN_SIZE, TP_SIZE * PROJECTIONS_WIDTH)


@dataclass(frozen=True)
class Qwen38QSASelectionGeometry:
    context_length: int
    complete_blocks: int
    selected_blocks: int
    complete_token_count: int
    tail_start: int
    tail_count: int


def qsa_selection_geometry(context_length: int) -> Qwen38QSASelectionGeometry:
    """Pure geometry used by both runtime guards and no-device tests."""

    if not 1 <= context_length <= MAX_CONTEXT:
        raise ValueError(f"QSA context length must be in [1, {MAX_CONTEXT}], got {context_length}")
    complete_blocks, tail_count = divmod(context_length, COMPRESS_RATIO)
    selected_blocks = min(BLOCK_TOPK, complete_blocks)
    return Qwen38QSASelectionGeometry(
        context_length=context_length,
        complete_blocks=complete_blocks,
        selected_blocks=selected_blocks,
        complete_token_count=selected_blocks * COMPRESS_RATIO,
        tail_start=complete_blocks * COMPRESS_RATIO,
        tail_count=tail_count,
    )


@dataclass(frozen=True)
class Qwen38TTNNQSAWeights:
    """Static QSA tensors with the exact placement of the process's TP (``k_pair_grouped`` / ``v_pair_grouped``: the
    device's local K/V heads, :func:`_expanded_pair_kv`)."""

    source_kind: str
    layer_index: int
    qg: Any
    k_pair_grouped: Any
    v_pair_grouped: Any
    out: Any
    q_norm: Any
    k_norm: Any
    index_q: Any
    index_k: Any
    index_q_norm: Any
    index_k_norm: Any
    # The six projection weights' dtype (QWEN38_DENSE_WEIGHT_DTYPE); the norms stay BF16.
    weight_dtype: Any = ttnn.bfloat16
    # the served fused path's merged [index_q | index_k | qg | k | v] weight (None in a container built without it,
    # which runs the five separate linears)
    projections: Any = None

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: Qwen38Checkpoint,
        placement: Qwen38Placement,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        cache_root: str | Path,
        *,
        layer_index: int,
        tt_metal_sha: str,
        weight_dtype=None,
        _mtp: bool = False,
    ) -> "Qwen38TTNNQSAWeights":
        mesh_contract.validate_mesh(mesh_device)
        if weight_dtype is None:
            weight_dtype = ttnn.bfloat16  # the production path
        dense_dtype_tag(weight_dtype)
        config = checkpoint.config
        if placement.config.config_sha256 != config.config_sha256:
            raise ValueError("placement and checkpoint configurations differ")
        if tuple(placement.mesh_shape) != MESH_SHAPE:
            raise ValueError(f"placement mesh {placement.mesh_shape} is not the pinned {MESH_SHAPE}")
        if tuple(placement.physical_ids) != mesh_contract.physical_ids:
            raise ValueError(
                f"placement physical order {placement.physical_ids} differs from admitted "
                f"{mesh_contract.physical_ids}"
            )
        if _mtp:
            if not 0 <= layer_index < config.mtp_layers:
                raise ValueError(f"MTP QSA layer index is outside [0, {config.mtp_layers}): {layer_index}")
            source_kind = "mtp"
            prefix = f"mtp.layers.{layer_index}.self_attn."
        else:
            if not 0 <= layer_index < config.num_hidden_layers:
                raise ValueError(f"QSA layer index is outside [0, {config.num_hidden_layers}): {layer_index}")
            if config.layer_types[layer_index] != "full_attention":
                raise ValueError(f"layer {layer_index} is {config.layer_types[layer_index]!r}, not full_attention")
            source_kind = "backbone"
            prefix = f"model.language_model.layers.{layer_index}.self_attn."
        pinned = (
            config.hidden_size,
            config.qsa_query_heads,
            config.qsa_kv_heads,
            config.qsa_head_dim,
            config.qsa_rope_dim,
            config.index_query_heads,
            config.index_kv_heads,
            config.index_head_dim,
            config.index_budget,
            config.index_compress_ratio,
            config.max_position_embeddings,
        )
        expected = (
            HIDDEN_SIZE,
            QUERY_HEADS,
            KV_HEADS,
            HEAD_DIM,
            ROPE_DIM,
            INDEX_QUERY_HEADS,
            INDEX_KV_HEADS,
            INDEX_HEAD_DIM,
            TOKEN_BUDGET,
            COMPRESS_RATIO,
            MAX_CONTEXT,
        )
        if pinned != expected:
            raise ValueError(f"checkpoint QSA geometry {pinned} does not match pinned target {expected}")
        if config.rms_norm_eps != 1e-6:
            raise ValueError(f"pinned QSA RMS epsilon must be 1e-6, got {config.rms_norm_eps}")

        def load(name: str, expected_shape: tuple[int, ...]) -> torch.Tensor:
            value = checkpoint.tensor(prefix + name)
            if tuple(value.shape) != expected_shape or value.dtype != torch.bfloat16:
                raise ValueError(
                    f"{prefix}{name} must be BF16 {expected_shape}, got {value.dtype} {tuple(value.shape)}"
                )
            return value

        qg = load("q_proj.weight", (2 * QUERY_WIDTH, HIDDEN_SIZE))
        k = load("k_proj.weight", (KV_HEADS * HEAD_DIM, HIDDEN_SIZE))
        v = load("v_proj.weight", (KV_HEADS * HEAD_DIM, HIDDEN_SIZE))
        out = load("o_proj.weight", (HIDDEN_SIZE, QUERY_WIDTH))
        q_norm = load("q_norm.weight", (HEAD_DIM,))
        k_norm = load("k_norm.weight", (HEAD_DIM,))
        index_qk = load(
            "indexer.index_qk_proj.weight",
            ((INDEX_QUERY_HEADS + INDEX_KV_HEADS) * INDEX_HEAD_DIM, HIDDEN_SIZE),
        )
        index_q_norm = load("indexer.q_layernorm.weight", (INDEX_HEAD_DIM,))
        index_k_norm = load("indexer.k_layernorm.weight", (INDEX_HEAD_DIM,))

        cache = _cache_dir(
            cache_root,
            checkpoint,
            mesh_contract,
            tt_metal_sha,
            source_kind,
            layer_index,
        )
        output_mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 3))
        input_mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 2))
        replicate_mapper = replicate_tensor_2d_mesh_mapper(mesh_device)

        def upload(value: torch.Tensor, name: str, mapper, memory_config, dtype=ttnn.bfloat16):
            # a matmul weight of another dtype packs on the host (bf16 -> bfp8 / bfp4) into a tagged tensorbin
            return ttnn.as_tensor(
                value.to(torch.bfloat16).contiguous(),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=memory_config,
                mesh_mapper=mapper,
                cache_file_name=cache / dense_weight_name(name, dtype),
            )

        # Projection weights are DRAM width-sharded for the decode matmul program, under tensorbin names no interleaved
        # cache uses.
        blocks = qsa_device_weight_blocks(qg, k, v, out, index_qk)
        separate = not MERGED_ONLY_TP

        def upload_separate(*args, **kwargs):
            return upload(*args, **kwargs) if separate else None

        qg_tt = upload_separate(
            blocks["qg"][0],
            "qg_dram_sharded",
            output_mapper,
            dram_sharded_weight_memory_config(mesh_device, HIDDEN_SIZE, 2 * LOCAL_QUERY_WIDTH),
            dtype=weight_dtype,
        )
        k_tt = upload_separate(
            blocks["k"][0],
            "k_pair_grouped_dram_sharded",
            output_mapper,
            dram_sharded_weight_memory_config(mesh_device, HIDDEN_SIZE, LOCAL_KV_WIDTH),
            dtype=weight_dtype,
        )
        v_tt = upload_separate(
            blocks["v"][0],
            "v_pair_grouped_dram_sharded",
            output_mapper,
            dram_sharded_weight_memory_config(mesh_device, HIDDEN_SIZE, LOCAL_KV_WIDTH),
            dtype=weight_dtype,
        )
        out_tt = upload(
            blocks["out"][0],
            "out_dram_sharded",
            input_mapper,
            dram_sharded_weight_memory_config(mesh_device, LOCAL_QUERY_WIDTH, HIDDEN_SIZE),
            dtype=weight_dtype,
        )

        index_q = index_qk[: INDEX_QUERY_HEADS * INDEX_HEAD_DIM]
        index_k = index_qk[INDEX_QUERY_HEADS * INDEX_HEAD_DIM :]
        index_q_tt = upload_separate(
            blocks["index_q"][0],
            "index_q_dram_sharded",
            output_mapper,
            dram_sharded_weight_memory_config(mesh_device, HIDDEN_SIZE, INDEX_QUERY_HEADS_PER_DEVICE * INDEX_HEAD_DIM),
            dtype=weight_dtype,
        )
        index_k_tt = upload_separate(
            blocks["index_k"][0],
            "index_k_dram_sharded",
            replicate_mapper,
            dram_sharded_weight_memory_config(mesh_device, HIDDEN_SIZE, INDEX_HEAD_DIM),
            dtype=weight_dtype,
        )
        # The served fused path's one-linear form of the five projections above: the same device blocks side by side.
        # TP4 keeps both forms; TP2 (MERGED_ONLY_TP) builds this one only; TP1 the separate ones only.
        projections_tt = (
            upload(
                _merged_projections(qg, k, v, index_q, index_k),
                "qsa_proj_dram_sharded",
                output_mapper,
                dram_sharded_weight_memory_config(mesh_device, HIDDEN_SIZE, PROJECTIONS_WIDTH),
                dtype=weight_dtype,
            )
            if FUSED_TP_ADMITTED or MERGED_ONLY_TP
            else None
        )

        # Qwen4Exp norms are zero-centred: the checkpoint stores delta-gamma.
        # Norm vectors are elementwise operands, not matmul weights: interleaved DRAM.
        def norm(value: torch.Tensor, name: str):
            return upload((value.float() + 1.0).reshape(1, 1, 1, -1), name, replicate_mapper, ttnn.DRAM_MEMORY_CONFIG)

        q_norm_tt = norm(q_norm, "q_norm_offset")
        k_norm_tt = norm(k_norm, "k_norm_offset")
        index_q_norm_tt = norm(index_q_norm, "index_q_norm_offset")
        index_k_norm_tt = norm(index_k_norm, "index_k_norm_offset")

        if separate:
            mesh_contract.validate_tensor(qg_tt, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
            mesh_contract.validate_tensor(k_tt, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=3)
            mesh_contract.validate_tensor(v_tt, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=3)
            mesh_contract.validate_tensor(index_q_tt, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
            mesh_contract.validate_tensor(index_k_tt, placement=TensorPlacement.REPLICATED)
        mesh_contract.validate_tensor(out_tt, placement=TensorPlacement.HEAD_SHARDED, shard_dim=2)
        if projections_tt is not None:
            mesh_contract.validate_tensor(projections_tt, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        for value in (q_norm_tt, k_norm_tt, index_q_norm_tt, index_k_norm_tt):
            mesh_contract.validate_tensor(value, placement=TensorPlacement.REPLICATED)
        result = cls(
            source_kind=source_kind,
            layer_index=layer_index,
            qg=qg_tt,
            k_pair_grouped=k_tt,
            v_pair_grouped=v_tt,
            out=out_tt,
            q_norm=q_norm_tt,
            k_norm=k_norm_tt,
            index_q=index_q_tt,
            index_k=index_k_tt,
            index_q_norm=index_q_norm_tt,
            index_k_norm=index_k_norm_tt,
            weight_dtype=weight_dtype,
            projections=projections_tt,
        )
        result.validate(mesh_contract)
        return result

    @classmethod
    def from_mtp_checkpoint(
        cls,
        checkpoint: Qwen38Checkpoint,
        placement: Qwen38Placement,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        cache_root: str | Path,
        *,
        mtp_layer_index: int = 0,
        tt_metal_sha: str,
        weight_dtype=None,
    ) -> "Qwen38TTNNQSAWeights":
        """Load the checkpoint's real MTP QSA tensors with the same TP contract."""

        return cls.from_checkpoint(
            checkpoint,
            placement,
            mesh_device,
            mesh_contract,
            cache_root,
            layer_index=mtp_layer_index,
            tt_metal_sha=tt_metal_sha,
            weight_dtype=weight_dtype,
            _mtp=True,
        )

    def validate(self, mesh_contract: Qwen38MeshContract) -> None:
        if self.source_kind not in ("backbone", "mtp"):
            raise RuntimeError(f"unknown QSA weight source {self.source_kind!r}")
        expected = (
            ("qg", self.qg, TensorPlacement.HEAD_SHARDED, 3, (1, 1, HIDDEN_SIZE, 2 * LOCAL_QUERY_WIDTH)),
            ("k", self.k_pair_grouped, TensorPlacement.KV_PAIR_GROUPED, 3, (1, 1, HIDDEN_SIZE, LOCAL_KV_WIDTH)),
            ("v", self.v_pair_grouped, TensorPlacement.KV_PAIR_GROUPED, 3, (1, 1, HIDDEN_SIZE, LOCAL_KV_WIDTH)),
            ("out", self.out, TensorPlacement.HEAD_SHARDED, 2, (1, 1, LOCAL_QUERY_WIDTH, HIDDEN_SIZE)),
            (
                "index_q",
                self.index_q,
                TensorPlacement.HEAD_SHARDED,
                3,
                (1, 1, HIDDEN_SIZE, INDEX_QUERY_HEADS_PER_DEVICE * INDEX_HEAD_DIM),
            ),
        )
        if self.projections is not None:
            # a dim-3 shard like qg is the topology the contract checks; the column windows inside keep their own
            # placements (index_k replicated, k/v pair-grouped), which _merged_projections fixes at assembly
            expected += (
                (
                    "projections",
                    self.projections,
                    TensorPlacement.HEAD_SHARDED,
                    3,
                    (1, 1, HIDDEN_SIZE, PROJECTIONS_WIDTH),
                ),
            )
        if self.merged_only:
            if self.projections is None:
                raise RuntimeError("a QSA container without the separate projection weights needs the merged one")
            # only the out projection and the merged weight are resident (MERGED_ONLY_TP)
            expected = tuple(entry for entry in expected if entry[0] in ("out", "projections"))
        for name, tensor, placement, shard_dim, shape in expected:
            mesh_contract.validate_tensor(tensor, placement=placement, shard_dim=shard_dim)
            _require_shape(tensor, shape, f"QSA {name} weight")
            if tensor.dtype != self.weight_dtype:
                raise RuntimeError(f"QSA {name} weight must be {self.weight_dtype}, got {tensor.dtype}")
        for name, tensor, width in (
            ("q_norm", self.q_norm, HEAD_DIM),
            ("k_norm", self.k_norm, HEAD_DIM),
            ("index_k", self.index_k, INDEX_HEAD_DIM),
            ("index_q_norm", self.index_q_norm, INDEX_HEAD_DIM),
            ("index_k_norm", self.index_k_norm, INDEX_HEAD_DIM),
        ):
            if tensor is None and name == "index_k" and self.merged_only:
                continue
            mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)
            expected_shape = (1, 1, HIDDEN_SIZE, width) if name == "index_k" else (1, 1, 1, width)
            _require_shape(tensor, expected_shape, f"QSA {name} weight")
            expected_dtype = self.weight_dtype if name == "index_k" else ttnn.bfloat16  # index_k is a matmul weight
            if tensor.dtype != expected_dtype:
                raise RuntimeError(f"QSA {name} weight must be {expected_dtype}, got {tensor.dtype}")

    @property
    def merged_only(self) -> bool:
        """The five projections live only in ``projections`` (TP2 from the checkpoint, MERGED_ONLY_TP)."""

        return self.qg is None

    def deallocate(self) -> None:
        """Release all resident weights owned by this container."""

        _deallocate(
            self.qg,
            self.k_pair_grouped,
            self.v_pair_grouped,
            self.out,
            self.q_norm,
            self.k_norm,
            self.index_q,
            self.index_k,
            self.index_q_norm,
            self.index_k_norm,
            self.projections,
        )


@dataclass(frozen=True)
class Qwen38TTNNQSASelection:
    """Selected complete blocks plus one materialized sparse-kernel row.

    ``complete_indices`` is the ``TOKEN_BUDGET``-wide expansion of the top-k block slots in score order (the first
    ``complete_token_count`` are real); it excludes the incomplete tail so an MTP caller can reuse the frozen block
    choice and append in-flight positions from ``tail_start``. ``None``: no block was scored and the row is every
    causal token in natural order. ``sparse_indices`` is released with the view unless ``owns_sparse_indices`` is false
    (a per-token row the layers share).
    """

    layer_index: int
    epoch: int
    source_view_id: int
    source_position: int
    tail_start: int
    complete_indices: Any | None
    complete_token_count: int
    owns_complete_indices: bool
    sparse_indices: Any
    valid_token_count: int
    owns_sparse_indices: bool = True


@dataclass
class _SharedRow:
    """A per-token UINT32 row built once per mesh and read by every QSA layer at that position."""

    mesh_device: Any
    tensor: Any
    retained: bool  # owned by a module's trace-retained inputs; released with them, never evicted


@dataclass(frozen=True)
class Qwen38TTNNQSAState:
    """Append-only QSA decode state with rollback-safe length metadata."""

    layer_index: int
    epoch: int
    view_id: int
    next_position: int
    compressed_blocks: int
    raw_tail_count: int
    raw_index_tail: Any | None
    packed_kv_cache: Any
    compressed_index_cache: Any
    kv_staging: Any
    kv_staging_owned: bool
    last_selection: Qwen38TTNNQSASelection | None = None


@dataclass(frozen=True)
class Qwen38TTNNQSAResult:
    hidden_sharded: Any
    state: Qwen38TTNNQSAState
    selection: Qwen38TTNNQSASelection


@dataclass(frozen=True)
class Qwen38TTNNQSAPositionConstants:
    """Replicated UINT32 constants shared by every QSA layer of one model.

    ``arange32_col`` is TILE so the row one-hots compare against a TILE view
    of the position and stay TILE for the in-place staging/ring selects; the
    row constants are ROW_MAJOR like the UINT32 index rows they combine with.
    """

    allocated_compressed_blocks: int
    arange32_col: Any
    arange_blocks: Any
    arange_row: Any
    all_ones: Any
    high27_mask: Any

    @classmethod
    def build(
        cls,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        allocated_compressed_blocks: int,
    ) -> "Qwen38TTNNQSAPositionConstants":
        mesh_contract.validate_mesh(mesh_device)
        blocks = validate_qsa_cache_capacity(allocated_compressed_blocks * COMPRESS_RATIO) // COMPRESS_RATIO

        def upload(values: torch.Tensor, layout=ttnn.ROW_MAJOR_LAYOUT):
            return _upload_uint32(mesh_device, mesh_contract, values, layout=layout)

        return cls(
            allocated_compressed_blocks=blocks,
            arange32_col=upload(torch.arange(ttnn.TILE_SIZE).reshape(1, 1, ttnn.TILE_SIZE, 1), ttnn.TILE_LAYOUT),
            arange_blocks=upload(torch.arange(blocks).reshape(1, 1, 1, blocks)),
            arange_row=upload(torch.arange(SPARSE_INDEX_CAPACITY).reshape(1, 1, 1, SPARSE_INDEX_CAPACITY)),
            all_ones=upload(torch.full((1, 1, 1, 1), ALL_ONES_U32)),
            high27_mask=upload(torch.full((1, 1, 1, 1), KV_BLOCK_START_MASK)),
        )

    def deallocate(self) -> None:
        _deallocate(self.arange32_col, self.arange_blocks, self.arange_row, self.all_ones, self.high27_mask)


@dataclass(frozen=True)
class Qwen38TTNNQSAPositionInputs:
    """Per-token device tensors derived from the position; shared by all QSA layers.

    Integer rows are UINT32 ROW_MAJOR, the row one-hots BF16 TILE ``[1,1,32,1]``
    (exact 0.0/1.0 multiply masks), ``block_index_i32`` INT32 ``[1]`` for
    ``paged_update_cache``.
    """

    kv_block_start: Any
    kv_row_hit: Any
    kv_row_keep: Any
    ring_hit: Any
    ring_keep: Any
    block_index_i32: Any
    indexer_neg_mask: Any
    row_keep_bits: Any
    row_fill: Any
    # UINT32 ROW_MAJOR [1,1,1,1] min(max(complete_blocks, BLOCK_TOPK), blocks): the block top-k's device-side search
    # bound (topk_large_indices valid_length_tensor); None searches the whole allocated row.
    topk_valid_length: Any = None

    def deallocate(self) -> None:
        _deallocate(
            self.kv_block_start,
            self.kv_row_hit,
            self.kv_row_keep,
            self.ring_hit,
            self.ring_keep,
            self.block_index_i32,
            self.indexer_neg_mask,
            self.row_keep_bits,
            self.row_fill,
            self.topk_valid_length,
        )


def derive_qsa_position_inputs(
    position_scalar, constants: Qwen38TTNNQSAPositionConstants
) -> Qwen38TTNNQSAPositionInputs:
    """Derive table rows 4-17 of the position spec with exact UINT32 device ops.

    ``position_scalar`` is the replicated UINT32 ROW_MAJOR ``[1,1,1,1]`` counter
    ``P``.  No value is read back to the host and no integer passes through a
    float stage: the only casts are the 0/1 masks to BF16 and the block index
    to INT32.
    """

    _require_shape(position_scalar, (1, 1, 1, 1), "QSA position scalar")
    if position_scalar.dtype != ttnn.uint32 or position_scalar.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise RuntimeError(f"QSA position scalar must be UINT32 ROW_MAJOR, got {tensor_metadata(position_scalar)}")
    dram = ttnn.DRAM_MEMORY_CONFIG
    u32 = ttnn.uint32

    def one_hot(position_tiled, modulus_mask: int):
        # eq() writes 0/1 UINT32; the typecast is exact and rsub(x, 1.0) is
        # exact on {0.0, 1.0}.  Padded tile columns are never read: every
        # consumer broadcasts column 0.
        remainder = ttnn.bitwise_and(position_tiled, modulus_mask, memory_config=dram)
        hit_bits = ttnn.eq(constants.arange32_col, remainder, dtype=u32, memory_config=dram)
        hit = ttnn.typecast(hit_bits, ttnn.bfloat16, memory_config=dram)
        keep = ttnn.rsub(hit, 1.0, memory_config=dram)
        _deallocate(remainder, hit_bits)
        return hit, keep

    position_tiled = ttnn.to_layout(position_scalar, ttnn.TILE_LAYOUT, memory_config=dram)
    kv_row_hit, kv_row_keep = one_hot(position_tiled, KV_ROW_MASK)
    ring_hit, ring_keep = one_hot(position_tiled, COMPRESS_RATIO - 1)
    _deallocate(position_tiled)

    kv_block_start = ttnn.bitwise_and(position_scalar, constants.high27_mask, memory_config=dram)
    block_index = ttnn.bitwise_right_shift(position_scalar, 2, memory_config=dram)
    block_index_i32 = ttnn.reshape(ttnn.typecast(block_index, ttnn.int32, memory_config=dram), (1,))
    _deallocate(block_index)

    # context_length = P + 1; complete_blocks = context_length // 4 (qsa_selection_geometry).
    context_length = ttnn.add(position_scalar, 1, memory_config=dram)
    complete_blocks = ttnn.bitwise_right_shift(context_length, 2, memory_config=dram)
    valid_bits = ttnn.lt(constants.arange_blocks, complete_blocks, dtype=u32, memory_config=dram)
    valid = ttnn.typecast(valid_bits, ttnn.bfloat16, memory_config=dram)
    invalid = ttnn.rsub(valid, 1.0, memory_config=dram)
    indexer_neg_mask = ttnn.multiply(invalid, INDEXER_MASK_VALUE, memory_config=dram)
    _deallocate(valid_bits, valid, invalid)
    topk_valid_length = _topk_bound_from_blocks(complete_blocks, constants.allocated_compressed_blocks)

    # lo = 4 * min(BLOCK_TOPK, complete_blocks) expanded tokens, then the
    # causal tail [lo, hi) of absolute ids, then sentinels; the tail ids and
    # the sentinels occupy disjoint slots, so one OR'd row carries both.
    selected_blocks = ttnn.minimum(complete_blocks, BLOCK_TOPK, memory_config=dram)
    lo = ttnn.bitwise_left_shift(selected_blocks, 2, memory_config=dram)
    tail_count = ttnn.bitwise_and(context_length, COMPRESS_RATIO - 1, memory_config=dram)
    hi = ttnn.add(lo, tail_count, memory_config=dram)
    before_lo = ttnn.lt(constants.arange_row, lo, dtype=u32, memory_config=dram)
    row_keep_bits = ttnn.multiply(before_lo, constants.all_ones, memory_config=dram)
    skipped_blocks = ttnn.subtract(complete_blocks, selected_blocks, memory_config=dram)
    tail_shift = ttnn.bitwise_left_shift(skipped_blocks, 2, memory_config=dram)
    tail_ids = ttnn.add(constants.arange_row, tail_shift, memory_config=dram)
    from_lo = ttnn.ge(constants.arange_row, lo, dtype=u32, memory_config=dram)
    before_hi = ttnn.lt(constants.arange_row, hi, dtype=u32, memory_config=dram)
    tail_bits = ttnn.multiply(from_lo, before_hi, memory_config=dram)
    row_tail_fill = ttnn.multiply(tail_ids, tail_bits, memory_config=dram)
    from_hi = ttnn.ge(constants.arange_row, hi, dtype=u32, memory_config=dram)
    row_sentinel_bits = ttnn.multiply(from_hi, constants.all_ones, memory_config=dram)
    row_fill = ttnn.bitwise_or(row_tail_fill, row_sentinel_bits, memory_config=dram)
    _deallocate(
        context_length,
        complete_blocks,
        selected_blocks,
        lo,
        tail_count,
        hi,
        before_lo,
        skipped_blocks,
        tail_shift,
        tail_ids,
        from_lo,
        before_hi,
        tail_bits,
        row_tail_fill,
        from_hi,
        row_sentinel_bits,
    )
    return Qwen38TTNNQSAPositionInputs(
        kv_block_start=kv_block_start,
        kv_row_hit=kv_row_hit,
        kv_row_keep=kv_row_keep,
        ring_hit=ring_hit,
        ring_keep=ring_keep,
        block_index_i32=block_index_i32,
        indexer_neg_mask=indexer_neg_mask,
        row_keep_bits=row_keep_bits,
        row_fill=row_fill,
        topk_valid_length=topk_valid_length,
    )


def topk_bound_value(last_position: int, blocks: int) -> int:
    """Host image of the block top-k's search bound for rows up to position ``last_position``:
    ``min(max((last_position + 1) >> 2, BLOCK_TOPK), blocks)``, the columns that hold every block a row can keep."""

    return min(max((int(last_position) + 1) >> 2, BLOCK_TOPK), int(blocks))


def slab_score_granule_from_env() -> int:
    """``QWEN38_SLAB_SCORE_GRANULE``: the slab score width's granule in compressed blocks (a positive multiple of
    SCORE_GATHER_PAGE: the TP sum's all-gather pages)."""

    value = os.environ.get(SLAB_SCORE_GRANULE_ENV, "").strip()
    granule = int(value) if value else DEFAULT_SLAB_SCORE_GRANULE
    if granule <= 0 or granule % SCORE_GATHER_PAGE:
        raise ValueError(f"{SLAB_SCORE_GRANULE_ENV} must be a positive multiple of {SCORE_GATHER_PAGE}, got {value!r}")
    return granule


def slab_score_blocks(position: int, rows: int, blocks: int, *, granule: int | None = None) -> int:
    """The score width (compressed blocks) of a ``rows``-row slab at ``position``: its last row's
    top-k bound (:func:`topk_bound_value`, the largest bound of its score blocks) rounded up to ``granule`` blocks and
    capped at ``blocks`` (the allocated row)."""

    granule = slab_score_granule_from_env() if granule is None else int(granule)
    bound = topk_bound_value(int(position) + int(rows) - 1, blocks)
    return min(int(blocks), -(-bound // granule) * granule)


def slab_score_widths(blocks: int, *, granule: int | None = None) -> tuple[int, ...]:
    """Every score width :func:`slab_score_blocks` can return for an allocated row of ``blocks`` (ascending; the last is
    ``blocks``): the chain warms each one at open, since its programs (the indexer's paged rows, the mask, the top-k
    and the gather at that width) may not compile after the decode captures."""

    blocks = int(blocks)
    granule = slab_score_granule_from_env() if granule is None else int(granule)
    first = -(-min(BLOCK_TOPK, blocks) // granule) * granule
    return tuple(sorted({min(blocks, width) for width in range(first, blocks + granule, granule)}))


def _topk_bound_from_blocks(complete_blocks, blocks: int):
    """``min(max(complete_blocks, BLOCK_TOPK), blocks)`` on a UINT32 ``[1,1,1,1]`` (exact integer ops). The clamp keeps
    the bound inside the row for rows past the allocation (pad rows at its end), which the op would reject."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    raised = ttnn.maximum(complete_blocks, BLOCK_TOPK, memory_config=dram)
    bound = ttnn.minimum(raised, blocks, memory_config=dram)
    _deallocate(raised)
    return bound


def topk_search_bound(position_scalar, *, blocks: int, rows: int = 1):
    """The block top-k's search bound for the rows at ``P .. P + rows - 1`` (``P`` the UINT32 ROW_MAJOR ``[1,1,1,1]``
    position scalar) as a UINT32 ROW_MAJOR ``[1,1,1,1]`` device scalar: :func:`topk_bound_value` of the last row,
    derived in the trace (four tiny ops), so a captured trace stays valid as ``P`` grows."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    context_length = ttnn.add(position_scalar, rows, memory_config=dram)
    complete_blocks = ttnn.bitwise_right_shift(context_length, 2, memory_config=dram)
    bound = _topk_bound_from_blocks(complete_blocks, blocks)
    _deallocate(context_length, complete_blocks)
    return bound


def _row_max_u32(row):
    """The largest entry of a UINT32 ROW_MAJOR ``[1,1,1,W]`` row (W a power of two) as a ``[1,1,1,1]`` scalar: a
    halving tree of slices and elementwise maxima (exact, no reduction op on uint32)."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    width = int(row.shape[-1])
    if width & (width - 1):
        raise ValueError(f"row max needs a power-of-two width, got {width}")
    current = row
    while width > 1:
        half = width // 2
        low = ttnn.slice(current, (0, 0, 0, 0), (1, 1, 1, half), memory_config=dram)
        high = ttnn.slice(current, (0, 0, 0, half), (1, 1, 1, width), memory_config=dram)
        reduced = ttnn.maximum(low, high, memory_config=dram)
        _deallocate(low, high, None if current is row else current)
        current, width = reduced, half
    if current is row:
        current = ttnn.clone(row, memory_config=dram)
    return current


def topk_search_bound_row(position_row, *, blocks: int, rows: int = 1):
    """:func:`topk_search_bound` of the largest position of a UINT32 ROW_MAJOR ``[1,1,1,32]`` row (the lanes' P_u, or
    the lane verify's row positions): one bound for every row of the call, exact for each row (its own masked columns
    rank below its valid ones)."""

    largest = _row_max_u32(position_row)
    bound = topk_search_bound(largest, blocks=blocks, rows=rows)
    _deallocate(largest)
    return bound


def topk_search_bounds_lanes(position_row, *, lanes: int, blocks: int) -> tuple[Any, ...]:
    """:func:`topk_search_bound` of each lane's own position: lane u's UINT32 ROW_MAJOR ``[1,1,1,1]`` bound from entry
    u of the ``[1,1,1,32]`` position row (a slice, then the 1-row step's four ops), derived in the trace."""

    bounds = []
    for lane in range(lanes):
        scalar = ttnn.slice(position_row, (0, 0, 0, lane), (1, 1, 1, lane + 1), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        bounds.append(topk_search_bound(scalar, blocks=blocks))
        _deallocate(scalar)
    return tuple(bounds)


def _lane_bound(lanes, lane: int):
    """Lane ``lane``'s search bound: its own (LANES_AS_DECODE's ``topk_valid_lengths``) or the shared largest one."""

    return lanes.topk_valid_lengths[lane] if lanes.topk_valid_lengths else lanes.topk_valid_length


def _indexer_bound(bound) -> dict[str, Any]:
    """indexer_score_dsa's keywords for the block top-k's device search bound (``kv_len_tensor``, a K row count): empty
    (the whole allocated row is scored) when there is no bound."""

    return {"kv_len_tensor": bound} if bound is not None else {}


def _topk_bound(bound) -> dict[str, Any]:
    """The block top-k's keywords for a device search bound (``valid_length_tensor``); empty (the whole row is
    searched) when there is no bound."""

    return {"valid_length_tensor": bound} if bound is not None else {}


def emulate_qsa_position_inputs(position: int, *, allocated_compressed_blocks: int) -> dict[str, torch.Tensor]:
    """Torch reference of :func:`derive_qsa_position_inputs` (same names, shapes, dtypes).

    UINT32 values are ``torch.int64`` in ``[0, 2**32)``; the BF16 one-hot masks match bit for bit.
    ``indexer_neg_mask`` is a select, not the device's ``(1.0 - valid) * INDEXER_MASK_VALUE``: the device's BF16
    multiply of ``0.0`` by a negative scalar returns ``+0.0`` (torch gives ``-0.0``), so visible blocks are ``+0.0``.
    """

    if isinstance(position, bool) or not isinstance(position, int) or not 0 <= position < MAX_CONTEXT:
        raise ValueError(f"QSA position must be an integer in [0, {MAX_CONTEXT}), got {position!r}")
    blocks = validate_qsa_cache_capacity(allocated_compressed_blocks * COMPRESS_RATIO) // COMPRESS_RATIO
    geometry = qsa_selection_geometry(position + 1)
    lo = geometry.complete_token_count
    hi = lo + geometry.tail_count
    one = torch.tensor(1.0, dtype=torch.bfloat16)

    def one_hot(row: int) -> tuple[torch.Tensor, torch.Tensor]:
        hit = (torch.arange(CACHE_WRITE_ROWS) == row).to(torch.bfloat16).reshape(1, 1, CACHE_WRITE_ROWS, 1)
        return hit, one - hit

    kv_row_hit, kv_row_keep = one_hot(position % CACHE_WRITE_ROWS)
    ring_hit, ring_keep = one_hot(position % COMPRESS_RATIO)
    valid = (torch.arange(blocks) < geometry.complete_blocks).to(torch.bfloat16).reshape(1, 1, 1, blocks)
    slots = torch.arange(SPARSE_INDEX_CAPACITY, dtype=torch.int64).reshape(1, 1, 1, SPARSE_INDEX_CAPACITY)
    return {
        "kv_block_start": torch.full((1, 1, 1, 1), position & KV_BLOCK_START_MASK, dtype=torch.int64),
        "kv_row_hit": kv_row_hit,
        "kv_row_keep": kv_row_keep,
        "ring_hit": ring_hit,
        "ring_keep": ring_keep,
        "block_index_i32": torch.tensor([position // COMPRESS_RATIO], dtype=torch.int32),
        "indexer_neg_mask": torch.where(
            valid.bool(), torch.zeros_like(valid), torch.full_like(valid, INDEXER_MASK_VALUE)
        ),
        "row_keep_bits": (slots < lo).to(torch.int64) * ALL_ONES_U32,
        "row_fill": (slots + (geometry.tail_start - lo)) * ((slots >= lo) & (slots < hi)).to(torch.int64)
        | (slots >= hi).to(torch.int64) * ALL_ONES_U32,
        "topk_valid_length": torch.full((1, 1, 1, 1), topk_bound_value(position, blocks), dtype=torch.int64),
    }


# --------------------------------------------------------------------------- prefill chunk (32 or 128 rows)
# One chunk holds ``rows`` positions P .. P + rows - 1 with P % 32 == 0. Every per-row quantity is the 1-row derivation
# on a same-shape template whose row j carries j, so the only broadcast is the scalar P. The 128-row form runs the
# row-shaped ops on four tiles at once and the DRAM-sharded linears and the indexer once per tile.

CHUNK_BLOCKS = CHUNK_ROWS // COMPRESS_RATIO


def chunk_blocks(rows: int) -> int:
    """Complete compressed blocks of one chunk form (8 or 32)."""

    return chunk_row_tiles(rows) * CHUNK_BLOCKS


def qsa_chunk_constant_rows(allocated_compressed_blocks: int, rows: int = CHUNK_ROWS) -> dict[str, torch.Tensor]:
    """Host images of the chunk constants (UINT32 rows as int64; the two bf16 select tiles as float).

    ``pool_select`` ``[32, rows]`` row i holds 0.25 at columns 4i .. 4i+3, so ``pool_select @ raw_keys`` is the block
    mean of the raw index keys (exact power-of-two products, one bf16 rounding: the decode ring's value).
    ``row_select[i]`` picks row i, so block i's compressed row becomes the one-row input of ``paged_update_cache``.
    """

    blocks = validate_qsa_cache_capacity(allocated_compressed_blocks * COMPRESS_RATIO) // COMPRESS_RATIO
    tiles = chunk_row_tiles(rows)
    block_count = chunk_blocks(rows)
    slab = is_slab_rows(rows)
    # The slab's block starts span several lane tiles (512 blocks at 2048 rows); the chunk forms one.
    block_tiles = -(-block_count // CHUNK_ROWS)
    row_index = torch.arange(rows, dtype=torch.int64).reshape(1, 1, rows, 1)
    lanes = torch.arange(block_tiles * CHUNK_ROWS, dtype=torch.int64)
    block_start_lanes = torch.where(lanes < block_count, lanes * COMPRESS_RATIO, torch.zeros_like(lanes))
    pool_select = torch.zeros(block_tiles * CHUNK_ROWS, rows)
    for block in range(block_count):
        pool_select[block, block * COMPRESS_RATIO : (block + 1) * COMPRESS_RATIO] = 1.0 / COMPRESS_RATIO
    row_selects = torch.zeros(0 if slab else block_count, CHUNK_ROWS, CHUNK_ROWS)
    for block in range(0 if slab else block_count):
        row_selects[block, 0, block] = 1.0
    if slab:
        # The slab derives its block mask by a broadcast comparison of the block index row against the per-row
        # complete-block column (no [rows, blocks] templates) and writes its compressed tiles through a page table.
        return {
            "arange32_lanes": torch.arange(rows, dtype=torch.int64).reshape(1, 1, tiles, CHUNK_ROWS),
            "block_start_lanes": block_start_lanes.reshape(1, 1, block_tiles, CHUNK_ROWS),
            "row_index_col": row_index,
            "arange_blocks_row": torch.arange(blocks, dtype=torch.int64).reshape(1, 1, 1, blocks),
            "page_offsets": torch.arange(block_tiles, dtype=torch.int64).reshape(1, 1, 1, block_tiles),
            "row_index_slots": row_index.expand(1, 1, rows, SPARSE_INDEX_CAPACITY).contiguous(),
            "arange_slots_rows": torch.arange(SPARSE_INDEX_CAPACITY, dtype=torch.int64)
            .reshape(1, 1, 1, SPARSE_INDEX_CAPACITY)
            .expand(1, 1, rows, SPARSE_INDEX_CAPACITY)
            .contiguous(),
            "all_ones_rows": torch.full((1, 1, rows, SPARSE_INDEX_CAPACITY), ALL_ONES_U32, dtype=torch.int64),
            "block_offsets_rows": qsa_row_constants()["block_offsets"].expand(1, 1, rows, TOKEN_BUDGET).contiguous(),
            "sentinel_pad_rows": qsa_row_constants()["sentinel_pad"]
            .expand(1, 1, rows, SPARSE_INDEX_CAPACITY - TOKEN_BUDGET)
            .contiguous(),
            "pool_select": pool_select.reshape(1, 1, block_tiles * CHUNK_ROWS, rows),
            "row_selects": row_selects.reshape(0, 1, 1, CHUNK_ROWS, CHUNK_ROWS),
        }
    return {
        "arange32_lanes": torch.arange(rows, dtype=torch.int64).reshape(1, 1, tiles, CHUNK_ROWS),
        "block_start_lanes": block_start_lanes.reshape(1, 1, 1, CHUNK_ROWS),
        "row_index_blocks": row_index.expand(1, 1, rows, blocks).contiguous(),
        "arange_blocks_rows": torch.arange(blocks, dtype=torch.int64)
        .reshape(1, 1, 1, blocks)
        .expand(1, 1, rows, blocks)
        .contiguous(),
        "row_index_slots": row_index.expand(1, 1, rows, SPARSE_INDEX_CAPACITY).contiguous(),
        "arange_slots_rows": torch.arange(SPARSE_INDEX_CAPACITY, dtype=torch.int64)
        .reshape(1, 1, 1, SPARSE_INDEX_CAPACITY)
        .expand(1, 1, rows, SPARSE_INDEX_CAPACITY)
        .contiguous(),
        "all_ones_rows": torch.full((1, 1, rows, SPARSE_INDEX_CAPACITY), ALL_ONES_U32, dtype=torch.int64),
        "block_offsets_rows": qsa_row_constants()["block_offsets"].expand(1, 1, rows, TOKEN_BUDGET).contiguous(),
        "sentinel_pad_rows": qsa_row_constants()["sentinel_pad"]
        .expand(1, 1, rows, SPARSE_INDEX_CAPACITY - TOKEN_BUDGET)
        .contiguous(),
        "pool_select": pool_select.reshape(1, 1, CHUNK_ROWS, rows),
        "row_selects": row_selects.reshape(block_count, 1, 1, CHUNK_ROWS, CHUNK_ROWS),
    }


# The slab keeps at most this many bytes of hoisted QSA block masks (rows / 512 masks of [512, blocks] BF16); past it,
# or when the free DRAM after the build would not hold the masks plus the slab's working set, the slab derives the
# masks per layer instead.
HOISTED_MASK_BYTES_MAX = 64 << 20


def _mib(value: int) -> str:
    return f"{value / 2**20:.1f} MiB"


def hoisted_mask_bytes(rows: int, blocks: int) -> int:
    """The bytes of a slab's hoisted block masks: one BF16 ``[512, blocks]`` mask per 512-row score block."""

    return (rows // SLAB_SCORE_BLOCK_ROWS) * SLAB_SCORE_BLOCK_ROWS * blocks * 2


@dataclass(frozen=True)
class Qwen38HoistedMaskAdmission:
    """Whether a slab hoists its QSA block masks (derived once per slab) and the numbers the decision was taken
    on: the masks' bytes against ``HOISTED_MASK_BYTES_MAX``, and the free DRAM per device after the build against the
    masks plus the slab's working set (``prefill_dense.slab_working_set_bytes``, the dense admission's term).  ``hoist``
    False leaves the masks to the per-layer derivation; ``reason`` says why either way."""

    hoist: bool
    rows: int
    blocks: int
    mask_bytes: int
    limit_bytes: int
    free_bytes_per_device: int | None
    slab_working_set_bytes: int | None
    reason: str

    def admits(self, blocks: int) -> bool:
        """The same decision for a narrower score width (:func:`slab_score_blocks`): the masks of ``blocks`` columns within the
        cap and, when the free DRAM was given, beside the slab's working set."""

        if blocks == self.blocks:
            return self.hoist
        needed = hoisted_mask_bytes(self.rows, blocks)
        if needed > self.limit_bytes:
            return False
        return self.free_bytes_per_device is None or self.free_bytes_per_device >= needed + int(
            self.slab_working_set_bytes or 0
        )


def admit_hoisted_masks(
    rows: int,
    blocks: int,
    *,
    free_bytes_per_device: int | None = None,
    slab_working_set: int | None = None,
    limit: int = HOISTED_MASK_BYTES_MAX,
) -> Qwen38HoistedMaskAdmission:
    """The hoist admission on numbers alone (no device): the masks fit the cap and, when the free DRAM is given, the
    free bytes hold the masks plus the slab's working set; otherwise the per-layer form, with the numbers."""

    mib = _mib
    mask_bytes = hoisted_mask_bytes(rows, blocks)
    numbers = dict(
        rows=rows,
        blocks=blocks,
        mask_bytes=mask_bytes,
        limit_bytes=limit,
        free_bytes_per_device=free_bytes_per_device,
        slab_working_set_bytes=slab_working_set,
    )
    masks = f"{mib(mask_bytes)} of hoisted QSA block masks per slab ({rows} rows, {blocks} blocks)"
    if mask_bytes > limit:
        return Qwen38HoistedMaskAdmission(
            hoist=False,
            reason=f"{masks} exceed the {mib(limit)} cap (HOISTED_MASK_BYTES_MAX): the masks are derived per layer",
            **numbers,
        )
    if free_bytes_per_device is not None:
        if slab_working_set is None:
            raise ValueError("the hoist admission on free DRAM needs the slab's working-set term")
        needed = mask_bytes + slab_working_set
        if free_bytes_per_device < needed:
            return Qwen38HoistedMaskAdmission(
                hoist=False,
                reason=(
                    f"{masks} plus the slab's {mib(slab_working_set)} working set = {mib(needed)} exceed the "
                    f"{mib(free_bytes_per_device)} of DRAM free per device after the build: the masks are derived "
                    "per layer"
                ),
                **numbers,
            )
        return Qwen38HoistedMaskAdmission(
            hoist=True,
            reason=(
                f"{masks} within the {mib(limit)} cap; {mib(free_bytes_per_device)} free per device hold them plus "
                f"the slab's {mib(slab_working_set)} working set"
            ),
            **numbers,
        )
    return Qwen38HoistedMaskAdmission(hoist=True, reason=f"{masks} within the {mib(limit)} cap", **numbers)


def slab_hoisted_mask_admission(mesh_device, rows: int, blocks: int) -> Qwen38HoistedMaskAdmission | None:
    """The slab's hoist decision, taken once when its QSA chunk constants are built (after the build, before the
    slab runs): None when the rows are not a slab's, else :func:`admit_hoisted_masks` on the allocator's free DRAM
    per device at that point and the slab's working-set term.  Every slab of the process then follows the one
    decision (the trace never branches on it)."""

    if not is_slab_rows(rows):
        return None
    view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM)
    free = int(view.total_bytes_free_per_bank) * int(view.num_banks)
    admission = admit_hoisted_masks(
        rows, blocks, free_bytes_per_device=free, slab_working_set=slab_working_set_bytes(rows)
    )
    logger.info(
        "prefill slab QSA block masks {}: {}", "hoisted" if admission.hoist else "derived per layer", admission.reason
    )
    return admission


@dataclass(frozen=True)
class Qwen38TTNNQSAChunkConstants:
    """Replicated constants of one chunk form, one set per model per row count.

    UINT32 ROW_MAJOR: the lane rows added to the position's index row for the RoPE lookups, the ``[1,1,rows,blocks]``
    and ``[1,1,rows,2080]`` same-shape templates of the per-row geometry and the 1-row index rows repeated per row.
    BF16 TILE: ``pool_select``, the ``row_selects`` (see :func:`qsa_chunk_constant_rows`) and the zero V half of the
    sparse_sdpa query rows.
    """

    allocated_compressed_blocks: int
    rows: int
    arange32_lanes: Any
    block_start_lanes: Any
    row_index_blocks: Any
    arange_blocks_rows: Any
    row_index_slots: Any
    arange_slots_rows: Any
    all_ones_rows: Any
    block_offsets_rows: Any
    sentinel_pad_rows: Any
    pool_select: Any
    row_selects: tuple[Any, ...]
    zero_value_half_rows: Any
    # The slab's mask operands (UINT32 TILE ``[1,1,1,blocks]`` and ROW_MAJOR ``[1,1,rows,1]``) and its page-table
    # offsets (``[1,1,1,btiles]`` ROW_MAJOR); None for the chunk forms, whose ``row_index_blocks`` /
    # ``arange_blocks_rows`` templates are None for the slab.
    arange_blocks_row: Any = None
    row_index_col: Any = None
    page_offsets: Any = None
    # The slab's hoist decision for its QSA block masks, taken once here by slab_hoisted_mask_admission; None for
    # the chunk forms.  derive_qsa_chunk_inputs hoists the masks when it says so and leaves them to the layers
    # otherwise.
    hoist_masks: Qwen38HoistedMaskAdmission | None = None

    @property
    def block_tiles(self) -> int:
        """Lane tiles of the block starts (1 for the chunk forms, 16 at 2048 rows)."""

        return int(_shape(self.block_start_lanes)[2])

    @classmethod
    def build(
        cls,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        allocated_compressed_blocks: int,
        *,
        rows: int = CHUNK_ROWS,
    ) -> "Qwen38TTNNQSAChunkConstants":
        """A slab's hoist admission is taken here."""

        mesh_contract.validate_mesh(mesh_device)
        host = qsa_chunk_constant_rows(allocated_compressed_blocks, rows)
        slab = is_slab_rows(rows)
        blocks = int((host["arange_blocks_row"] if slab else host["row_index_blocks"]).shape[-1])
        hoist_masks = slab_hoisted_mask_admission(mesh_device, rows, blocks) if slab else None
        uploaded: list[Any] = []

        def upload_uint32(name: str, layout=ttnn.ROW_MAJOR_LAYOUT):
            if name not in host:
                return None
            tensor = _upload_uint32(mesh_device, mesh_contract, host[name], layout=layout)
            uploaded.append(tensor)
            return tensor

        def upload_bf16(values: torch.Tensor, label: str):
            tensor = ttnn.from_torch(
                values.to(torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
            )
            uploaded.append(tensor)
            _require_shape(tensor, tuple(values.shape), label)
            mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)
            return tensor

        try:
            return cls(
                allocated_compressed_blocks=blocks,
                rows=rows,
                arange32_lanes=upload_uint32("arange32_lanes"),
                block_start_lanes=upload_uint32("block_start_lanes"),
                row_index_blocks=upload_uint32("row_index_blocks"),
                arange_blocks_rows=upload_uint32("arange_blocks_rows"),
                row_index_slots=upload_uint32("row_index_slots"),
                arange_slots_rows=upload_uint32("arange_slots_rows"),
                all_ones_rows=upload_uint32("all_ones_rows"),
                block_offsets_rows=upload_uint32("block_offsets_rows"),
                sentinel_pad_rows=upload_uint32("sentinel_pad_rows"),
                pool_select=upload_bf16(host["pool_select"], "QSA chunk pool select"),
                row_selects=tuple(
                    upload_bf16(host["row_selects"][block], f"QSA chunk row select {block}")
                    for block in range(0 if slab else chunk_blocks(rows))
                ),
                zero_value_half_rows=upload_bf16(
                    torch.zeros(1, LOCAL_GROUP_QUERY_HEADS, rows, HEAD_DIM), "QSA chunk zero value half rows"
                ),
                arange_blocks_row=upload_uint32("arange_blocks_row", ttnn.TILE_LAYOUT),
                row_index_col=upload_uint32("row_index_col"),
                page_offsets=upload_uint32("page_offsets"),
                hoist_masks=hoist_masks,
            )
        except BaseException:
            _deallocate(*uploaded)
            raise

    def deallocate(self) -> None:
        _deallocate(
            *(
                tensor
                for tensor in (
                    self.arange32_lanes,
                    self.block_start_lanes,
                    self.row_index_blocks,
                    self.arange_blocks_rows,
                    self.row_index_slots,
                    self.arange_slots_rows,
                    self.all_ones_rows,
                    self.block_offsets_rows,
                    self.sentinel_pad_rows,
                    self.pool_select,
                    *self.row_selects,
                    self.zero_value_half_rows,
                    self.arange_blocks_row,
                    self.row_index_col,
                    self.page_offsets,
                )
                if tensor is not None
            )
        )


@dataclass(frozen=True)
class Qwen38TTNNQSAChunkInputs:
    """Per-chunk device tensors derived from the position; shared by all QSA layers.

    ``kv_block_start`` UINT32 ``[1,1,1,1]`` (= P), ``block_index_i32`` rows / 4 INT32 ``[1]`` (P/4 + i; the 32-row
    forms, one ``paged_update_cache`` per compressed block), ``compressed_tile_i32`` INT32 ``[1,1]`` (= P / 128; the
    128-row chunk's page table: its 32 compressed rows are one tile-aligned block of the cache, written by one
    ``paged_fill_cache``), ``indexer_neg_mask`` BF16 ROW_MAJOR ``[1,1,rows,blocks]`` and the UINT32 ROW_MAJOR
    ``[1,1,rows,2080]`` ``row_keep_bits`` / ``row_fill``: row j is the 1-row input at position P + j.
    """

    rows: int
    kv_block_start: Any
    block_index_i32: tuple[Any, ...]
    indexer_neg_mask: Any
    row_keep_bits: Any
    row_fill: Any
    compressed_tile_i32: Any = None
    # The slab: per row j the complete-block count (P + j + 1) // 4 as a UINT32 TILE column ``[1,1,rows,1]``; its
    # block mask is derived from it per score block (``indexer_neg_mask`` is None).
    complete_blocks_col: Any = None
    # The slab when its hoist is admitted: the causal block mask of every SLAB_SCORE_BLOCK_ROWS-row score block, BF16
    # ROW_MAJOR ``[1,1,512,blocks]``, derived once from ``complete_blocks_col`` and read by every QSA layer.
    block_masks: tuple[Any, ...] = ()
    # The block top-k's device search bound, UINT32 ROW_MAJOR ``[1,1,1,1]``: topk_bound_value of the last
    # template row (``topk_valid_length``), or for the slab one per SLAB_SCORE_BLOCK_ROWS-row score block
    # (``topk_valid_lengths``, the last row of each block). None / () search the whole allocated row.
    topk_valid_length: Any = None
    topk_valid_lengths: tuple[Any, ...] = ()
    # The slab's score width (host int): its scores, masks and top-k cover the first ``score_blocks``
    # compressed blocks (:func:`slab_score_blocks`); None covers the allocated row. ``score_arange_row`` is the
    # constants' ``arange_blocks_row`` cut to that width (UINT32 TILE ``[1,1,1,score_blocks]``; None at full width).
    score_blocks: int | None = None
    score_arange_row: Any = None
    # The chunk's host exclusive end P + rows when its caller knows P (the streamed prefill's eager passes): the
    # sparse_sdpa L1 staging window's end (:func:`sdpa_l1_stage_window`); None: unknown (the slab falls back to its
    # score width's bound 4 * score_blocks).
    kv_valid_rows: int | None = None

    def deallocate(self) -> None:
        _deallocate(
            self.score_arange_row,
            self.kv_block_start,
            *self.block_index_i32,
            self.indexer_neg_mask,
            self.row_keep_bits,
            self.row_fill,
            self.compressed_tile_i32,
            self.complete_blocks_col,
            *self.block_masks,
            self.topk_valid_length,
            *self.topk_valid_lengths,
        )


def _derive_slab_tile_inputs(position_scalar, chunk: Qwen38TTNNQSAChunkConstants):
    """The slab's page table and complete-block column: P % 128 == 0 makes its rows / 4 compressed rows the cache's
    tiles P / 128 .. P / 128 + btiles - 1 (one ``paged_fill_cache`` page table, INT32 ``[1, btiles]``); the per-row
    complete-block count (P + j + 1) // 4 as a UINT32 TILE column ``[1,1,rows,1]`` for the broadcast block mask (the
    same exact UINT32 ops as the chunk forms' templates, on the ``[rows, 1]`` column, then one tilize)."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    tile_index = ttnn.bitwise_right_shift(position_scalar, 7, memory_config=dram)
    tile_indices = ttnn.add(chunk.page_offsets, tile_index, memory_config=dram)
    compressed_tile_i32 = ttnn.reshape(
        ttnn.typecast(tile_indices, ttnn.int32, memory_config=dram), (1, chunk.block_tiles)
    )
    _deallocate(tile_index, tile_indices)
    context_rows = ttnn.add(chunk.row_index_col, position_scalar, memory_config=dram)
    context_rows_plus = ttnn.add(context_rows, 1, memory_config=dram)
    complete_rows_rm = ttnn.bitwise_right_shift(context_rows_plus, 2, memory_config=dram)
    complete_blocks_col = ttnn.to_layout(complete_rows_rm, ttnn.TILE_LAYOUT, memory_config=dram)
    _deallocate(context_rows, context_rows_plus, complete_rows_rm)
    return compressed_tile_i32, complete_blocks_col


def slab_block_mask(complete_blocks_col, arange_blocks_row, start: int, value: float):
    """The causal block mask of the SLAB_SCORE_BLOCK_ROWS-row score block at ``start``: block b of row j is hidden when
    b >= complete(j), by a broadcast comparison bitwise equal to the chunk forms' row templates; ``value`` is what a
    hidden block's score gains. The per-layer and per-slab derivations share this function, so they agree bitwise."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    # A one-block slab has no sub-range: ttnn.slice over a full extent returns its input, so the column is the block.
    one_block = _shape(complete_blocks_col)[2] == SLAB_SCORE_BLOCK_ROWS
    complete_col = (
        complete_blocks_col
        if one_block
        else ttnn.slice(
            complete_blocks_col, (0, 0, start, 0), (1, 1, start + SLAB_SCORE_BLOCK_ROWS, 1), memory_config=dram
        )
    )
    invalid_bits = ttnn.ge(arange_blocks_row, complete_col, dtype=ttnn.uint32, memory_config=dram)
    invalid = ttnn.typecast(invalid_bits, ttnn.bfloat16, memory_config=dram)
    mask_tiled = ttnn.multiply(invalid, value, memory_config=dram)
    mask = ttnn.to_layout(mask_tiled, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
    _deallocate(None if one_block else complete_col, invalid_bits, invalid, mask_tiled)
    return mask


def _slab_score_admits(blocks: int, chunk) -> bool:
    """Whether a slab's score blocks take the TP2 slab score program (qsa_slab_score): whole 1024-column chunks and the
    slab position on device (``chunk.kv_block_start``); otherwise the chain serves."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_slab

    return qsa_slab.score_merge_admits(blocks) and getattr(chunk, "kv_block_start", None) is not None


def slab_select_fused() -> bool:
    """Whether the slab's selection runs the ``qsa_slab`` programs (W33): its chunk inputs then carry no
    ``row_keep_bits`` / ``row_fill`` (the select program derives them from the position), and its block masks and
    sparse rows come from ``qsa_slab``. One switch for the derivation and every QSA layer's selection."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import fused as fused_kernels

    return fused_kernels.enabled("qsa_slab")


def _derive_keep_fill(position_scalar, chunk: "Qwen38TTNNQSAChunkConstants"):
    """``row_keep_bits`` / ``row_fill`` of a chunk's rows: the 1-row chain on the ``[1,1,rows,2080]`` templates."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    u32 = ttnn.uint32
    positions = ttnn.add(chunk.row_index_slots, position_scalar, memory_config=dram)
    context_length = ttnn.add(positions, 1, memory_config=dram)
    complete_blocks = ttnn.bitwise_right_shift(context_length, 2, memory_config=dram)
    selected_blocks = ttnn.minimum(complete_blocks, BLOCK_TOPK, memory_config=dram)
    lo = ttnn.bitwise_left_shift(selected_blocks, 2, memory_config=dram)
    tail_count = ttnn.bitwise_and(context_length, COMPRESS_RATIO - 1, memory_config=dram)
    hi = ttnn.add(lo, tail_count, memory_config=dram)
    before_lo = ttnn.lt(chunk.arange_slots_rows, lo, dtype=u32, memory_config=dram)
    row_keep_bits = ttnn.multiply(before_lo, chunk.all_ones_rows, memory_config=dram)
    skipped_blocks = ttnn.subtract(complete_blocks, selected_blocks, memory_config=dram)
    tail_shift = ttnn.bitwise_left_shift(skipped_blocks, 2, memory_config=dram)
    tail_ids = ttnn.add(chunk.arange_slots_rows, tail_shift, memory_config=dram)
    from_lo = ttnn.ge(chunk.arange_slots_rows, lo, dtype=u32, memory_config=dram)
    before_hi = ttnn.lt(chunk.arange_slots_rows, hi, dtype=u32, memory_config=dram)
    tail_bits = ttnn.multiply(from_lo, before_hi, memory_config=dram)
    row_tail_fill = ttnn.multiply(tail_ids, tail_bits, memory_config=dram)
    from_hi = ttnn.ge(chunk.arange_slots_rows, hi, dtype=u32, memory_config=dram)
    row_sentinel_bits = ttnn.multiply(from_hi, chunk.all_ones_rows, memory_config=dram)
    row_fill = ttnn.bitwise_or(row_tail_fill, row_sentinel_bits, memory_config=dram)
    _deallocate(
        positions,
        context_length,
        complete_blocks,
        selected_blocks,
        lo,
        tail_count,
        hi,
        before_lo,
        skipped_blocks,
        tail_shift,
        tail_ids,
        from_lo,
        before_hi,
        tail_bits,
        row_tail_fill,
        from_hi,
        row_sentinel_bits,
    )
    return row_keep_bits, row_fill


def derive_qsa_chunk_inputs(
    position_scalar,
    constants: Qwen38TTNNQSAPositionConstants,
    chunk: Qwen38TTNNQSAChunkConstants,
    *,
    completed_blocks: int | None = None,
    score_blocks: int | None = None,
    kv_valid_rows: int | None = None,
) -> Qwen38TTNNQSAChunkInputs:
    """:func:`derive_qsa_position_inputs` for the rows of a chunk: the same exact UINT32 ops on the
    same-shape templates, with ``P`` the only broadcast operand (``pos = row_index + P``).  The staging
    and ring one-hots have no chunk form: the slab and the compressed blocks are written whole.
    ``completed_blocks`` is the number of compressed block indices derived (P // 4 + i): the chunk's (eight at 32
    rows, 32 at 128 rows: the default), or the two a verify pass can complete.  A slab's block masks are derived
    here, once, when the chunk constants' hoist admission says so (``chunk.hoist_masks``).  ``score_blocks`` (a slab:
    :func:`slab_score_blocks` of its host position) narrows its scores, masks and top-k to the row's first
    ``score_blocks`` blocks (None or the allocated count: the whole row)."""

    _require_shape(position_scalar, (1, 1, 1, 1), "QSA position scalar")
    if position_scalar.dtype != ttnn.uint32 or position_scalar.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise RuntimeError(f"QSA position scalar must be UINT32 ROW_MAJOR, got {tensor_metadata(position_scalar)}")
    dram = ttnn.DRAM_MEMORY_CONFIG
    u32 = ttnn.uint32
    blocks = chunk.allocated_compressed_blocks
    rows = chunk.rows
    if blocks != constants.allocated_compressed_blocks:
        raise ValueError(
            f"QSA chunk constants were built for {blocks} blocks, "
            f"the position constants for {constants.allocated_compressed_blocks}"
        )

    # A prefill chunk derives its own block count (8 or 32) on its own templates; the verify rows (R <= 32, not a
    # chunk form) name theirs and read the 32-row chunk templates clamped to R rows.
    chunk_form = rows in CHUNK_ROW_COUNTS or is_slab_rows(rows)
    template_rows = rows if chunk_form else CHUNK_ROWS
    max_blocks = chunk_blocks(rows) if chunk_form else CHUNK_BLOCKS
    if completed_blocks is None:
        completed_blocks = max_blocks
    if (
        isinstance(completed_blocks, bool)
        or type(completed_blocks) is not int
        or not 1 <= completed_blocks <= max_blocks
    ):
        raise ValueError(f"QSA chunk inputs derive 1..{max_blocks} block indices, got {completed_blocks!r}")
    kv_block_start = ttnn.bitwise_and(position_scalar, constants.high27_mask, memory_config=dram)
    block_indices_i32 = []
    compressed_tile_i32 = None
    complete_blocks_col = None
    slab = is_slab_rows(template_rows)
    block_masks: tuple[Any, ...] = ()
    score_arange_row = None
    if score_blocks is not None:
        if not slab:
            raise ValueError("a score width is a slab input")
        # whole tiles, and whole all-gather pages past one page's width (_sum_pair_by_gather)
        if (
            type(score_blocks) is not int
            or not 0 < score_blocks <= blocks
            or score_blocks % ttnn.TILE_SIZE
            or (2 * score_blocks >= 1 << 16 and score_blocks % SCORE_GATHER_PAGE)
        ):
            raise ValueError(
                f"a slab's score width must be at most the allocated {blocks} blocks, whole tiles and (past "
                f"{(1 << 15) - 1} columns) whole {SCORE_GATHER_PAGE}-column pages, got {score_blocks!r}"
            )
        if score_blocks == blocks:
            score_blocks = None
    if slab:
        compressed_tile_i32, complete_blocks_col = _derive_slab_tile_inputs(position_scalar, chunk)
        if score_blocks is not None:
            score_arange_row = ttnn.slice(
                chunk.arange_blocks_row, (0, 0, 0, 0), (1, 1, 1, score_blocks), memory_config=dram
            )
        mask_arange = chunk.arange_blocks_row if score_arange_row is None else score_arange_row
        admission = chunk.hoist_masks
        if admission is not None and admission.admits(blocks if score_blocks is None else score_blocks):
            # The masks depend on P and the row index only, so they are derived once per slab (bitwise the per-layer
            # derivation: the same function on the same operands) and read by all QSA layers.  The admission
            # (slab_hoisted_mask_admission, taken once with the chunk constants) leaves them to the layers past the
            # byte cap or without the DRAM headroom.
            if (admission.rows, admission.blocks) != (template_rows, blocks):
                raise ValueError(
                    f"the hoist admission was taken for {admission.rows} rows x {admission.blocks} blocks, the slab "
                    f"derives {template_rows} x {blocks}"
                )
            if slab_select_fused():
                from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_slab

                mask_width = blocks if score_blocks is None else score_blocks
                block_masks = tuple(
                    qsa_slab.block_mask(kv_block_start, start, SLAB_SCORE_BLOCK_ROWS, mask_width, INDEXER_MASK_VALUE)
                    for start in range(0, template_rows, SLAB_SCORE_BLOCK_ROWS)
                )
            else:
                block_masks = tuple(
                    slab_block_mask(complete_blocks_col, mask_arange, start, INDEXER_MASK_VALUE)
                    for start in range(0, template_rows, SLAB_SCORE_BLOCK_ROWS)
                )
    elif template_rows == LONG_CHUNK_ROWS:
        # P % 128 == 0: the chunk's 32 compressed rows are the cache's tile P / 128, one paged_fill_cache page.
        tile_index = ttnn.bitwise_right_shift(position_scalar, 7, memory_config=dram)
        compressed_tile_i32 = ttnn.reshape(ttnn.typecast(tile_index, ttnn.int32, memory_config=dram), (1, 1))
        _deallocate(tile_index)
    else:
        block_index = ttnn.bitwise_right_shift(position_scalar, 2, memory_config=dram)
        for block in range(completed_blocks):
            shifted = block_index if block == 0 else ttnn.add(block_index, block, memory_config=dram)
            block_indices_i32.append(ttnn.reshape(ttnn.typecast(shifted, ttnn.int32, memory_config=dram), (1,)))
            if block:
                _deallocate(shifted)
        _deallocate(block_index)

    # The top-k search bound of the chunk's rows (of each slab score block's rows): the last row's complete blocks. A
    # verify pass's templates are clamped to its R rows (rows past R repeat row R - 1), so its last row is P + R - 1.
    topk_valid_length = None
    topk_valid_lengths: tuple[Any, ...] = ()
    if slab:
        topk_valid_lengths = tuple(
            topk_search_bound(position_scalar, blocks=blocks, rows=start + SLAB_SCORE_BLOCK_ROWS)
            for start in range(0, template_rows, SLAB_SCORE_BLOCK_ROWS)
        )
    else:
        topk_valid_length = topk_search_bound(position_scalar, blocks=blocks, rows=rows)

    # Per row j: context = P + j + 1, complete = context // 4; blocks at or past complete are masked (the slab
    # masks per score block from complete_blocks_col instead).
    indexer_neg_mask = None
    if not slab:
        context_blocks = ttnn.add(chunk.row_index_blocks, position_scalar, memory_config=dram)
        context_blocks_plus = ttnn.add(context_blocks, 1, memory_config=dram)
        complete_blocks_rows = ttnn.bitwise_right_shift(context_blocks_plus, 2, memory_config=dram)
        valid_bits = ttnn.lt(chunk.arange_blocks_rows, complete_blocks_rows, dtype=u32, memory_config=dram)
        valid = ttnn.typecast(valid_bits, ttnn.bfloat16, memory_config=dram)
        invalid = ttnn.rsub(valid, 1.0, memory_config=dram)
        indexer_neg_mask = ttnn.multiply(invalid, INDEXER_MASK_VALUE, memory_config=dram)
        _deallocate(context_blocks, context_blocks_plus, complete_blocks_rows, valid_bits, valid, invalid)

    # The sparse row per row j, as the 1-row chain on [1,1,32,2080] operands (a fused slab: in its select program).
    if slab and slab_select_fused():
        row_keep_bits = row_fill = None
    else:
        row_keep_bits, row_fill = _derive_keep_fill(position_scalar, chunk)
    inputs = Qwen38TTNNQSAChunkInputs(
        rows=template_rows,
        kv_block_start=kv_block_start,
        block_index_i32=tuple(block_indices_i32),
        indexer_neg_mask=indexer_neg_mask,
        row_keep_bits=row_keep_bits,
        row_fill=row_fill,
        compressed_tile_i32=compressed_tile_i32,
        complete_blocks_col=complete_blocks_col,
        block_masks=block_masks,
        topk_valid_length=topk_valid_length,
        topk_valid_lengths=topk_valid_lengths,
        score_blocks=score_blocks,
        score_arange_row=score_arange_row,
        kv_valid_rows=None if kv_valid_rows is None else int(kv_valid_rows),
    )
    score_width = blocks if score_blocks is None else score_blocks
    for name, tensor, shape, dtype, layout in (
        ("kv_block_start", kv_block_start, (1, 1, 1, 1), u32, ttnn.ROW_MAJOR_LAYOUT),
        *(
            (f"topk_valid_lengths[{i}]", t, (1, 1, 1, 1), u32, ttnn.ROW_MAJOR_LAYOUT)
            for i, t in enumerate(topk_valid_lengths or (topk_valid_length,))
        ),
        *(
            (
                (
                    "indexer_neg_mask",
                    indexer_neg_mask,
                    (1, 1, template_rows, blocks),
                    ttnn.bfloat16,
                    ttnn.ROW_MAJOR_LAYOUT,
                ),
            )
            if indexer_neg_mask is not None
            else (("complete_blocks_col", complete_blocks_col, (1, 1, template_rows, 1), u32, ttnn.TILE_LAYOUT),)
        ),
        *(
            (
                f"block_masks[{i}]",
                mask,
                (1, 1, SLAB_SCORE_BLOCK_ROWS, score_width),
                ttnn.bfloat16,
                ttnn.ROW_MAJOR_LAYOUT,
            )
            for i, mask in enumerate(block_masks)
        ),
        *(
            (
                ("row_keep_bits", row_keep_bits, (1, 1, template_rows, SPARSE_INDEX_CAPACITY), u32, ttnn.ROW_MAJOR_LAYOUT),
                ("row_fill", row_fill, (1, 1, template_rows, SPARSE_INDEX_CAPACITY), u32, ttnn.ROW_MAJOR_LAYOUT),
            )
            if row_keep_bits is not None
            else ()
        ),
        *(
            (f"block_index_i32[{i}]", t, (1,), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
            for i, t in enumerate(block_indices_i32)
        ),
        *(
            (
                (
                    "compressed_tile_i32",
                    compressed_tile_i32,
                    (1, chunk.block_tiles if slab else 1),
                    ttnn.int32,
                    ttnn.ROW_MAJOR_LAYOUT,
                ),
            )
            if compressed_tile_i32 is not None
            else ()
        ),
    ):
        _require_shape(tensor, shape, f"QSA chunk input {name}")
        if tensor.dtype != dtype or tensor.layout != layout:
            raise RuntimeError(
                f"QSA chunk input {name} must be {dtype} {layout} {list(shape)}, got {tensor_metadata(tensor)}"
            )
    return inputs


def emulate_qsa_chunk_inputs(
    position: int, *, allocated_compressed_blocks: int, rows: int = CHUNK_ROWS
) -> dict[str, torch.Tensor]:
    """Torch reference of :func:`derive_qsa_chunk_inputs`: row j is :func:`emulate_qsa_position_inputs` at P + j."""

    if isinstance(position, bool) or not isinstance(position, int) or position % CHUNK_ROWS:
        raise ValueError(f"QSA chunk position must be an integer multiple of {CHUNK_ROWS}, got {position!r}")
    per_row = [
        emulate_qsa_position_inputs(position + row, allocated_compressed_blocks=allocated_compressed_blocks)
        for row in range(rows)
    ]
    slab = is_slab_rows(rows)
    long = rows == LONG_CHUNK_ROWS or slab
    inputs = {
        "kv_block_start": per_row[0]["kv_block_start"],
        # The 128-row chunk and the slab write their compressed rows as tiles (the page table below), not block by
        # block.
        "block_index_i32": tuple(
            torch.tensor([position // COMPRESS_RATIO + block], dtype=torch.int32)
            for block in range(0 if long else chunk_blocks(rows))
        ),
        "indexer_neg_mask": None if slab else torch.cat([row["indexer_neg_mask"] for row in per_row], dim=2),
        "row_keep_bits": torch.cat([row["row_keep_bits"] for row in per_row], dim=2),
        "row_fill": torch.cat([row["row_fill"] for row in per_row], dim=2),
    }
    blocks = per_row[0]["indexer_neg_mask"].shape[-1]
    if slab:
        inputs["topk_valid_lengths"] = tuple(
            torch.full((1, 1, 1, 1), topk_bound_value(position + start + SLAB_SCORE_BLOCK_ROWS - 1, blocks), dtype=torch.int64)
            for start in range(0, rows, SLAB_SCORE_BLOCK_ROWS)
        )
    else:
        inputs["topk_valid_length"] = torch.full(
            (1, 1, 1, 1), topk_bound_value(position + rows - 1, blocks), dtype=torch.int64
        )
    if slab:
        block_tiles = -(-chunk_blocks(rows) // CHUNK_ROWS)
        inputs["compressed_tile_i32"] = (
            torch.arange(block_tiles, dtype=torch.int32) + position // LONG_CHUNK_ROWS
        ).reshape(1, block_tiles)
        # (P + j + 1) // 4 per row: the slab's mask operand (its mask per row j is the 1-row mask at P + j).
        inputs["complete_blocks_col"] = (
            (torch.arange(rows, dtype=torch.int64) + position + 1) // COMPRESS_RATIO
        ).reshape(1, 1, rows, 1)
    elif long:
        inputs["compressed_tile_i32"] = torch.tensor([[position // LONG_CHUNK_ROWS]], dtype=torch.int32)
    return inputs


def chunk_handoff_ring_select_rows(prefilled: int) -> torch.Tensor:
    """Host image of the BF16 ``[1,1,32,32]`` 0/1 select whose matmul with the last chunk's kept raw keys is the
    raw-key ring at ``P = prefilled``: row j < prefilled % 4 picks kept row (prefilled % 32) - (prefilled % 4) + j,
    the raw key of position (prefilled & ~3) + j; every other row is zero (the ring's rows past the open block)."""

    if isinstance(prefilled, bool) or type(prefilled) is not int or prefilled < 0:
        raise ValueError(f"prefilled position count must be a non-negative int, got {prefilled!r}")
    select = torch.zeros(1, 1, CHUNK_ROWS, CHUNK_ROWS, dtype=torch.bfloat16)
    first = prefilled % CHUNK_ROWS - prefilled % COMPRESS_RATIO
    for row in range(prefilled % COMPRESS_RATIO):
        select[0, 0, row, first + row] = 1.0
    return select


def verify_handoff_ring_select_rows(position: int) -> torch.Tensor:
    """Host image of the BF16 ``[1,1,32,32]`` 0/1 select whose matmul with a verify state's raw history (rows
    0..2 = the raw keys of positions P - 3 .. P - 1) is the raw-key ring at ``P = position``: ring row j <
    P % 4 picks history row 3 - P % 4 + j, the raw key of position (P & ~3) + j; every other row is zero (the
    form :func:`chunk_handoff_ring_select_rows` leaves)."""

    if isinstance(position, bool) or type(position) is not int or position < 0:
        raise ValueError(f"position must be a non-negative int, got {position!r}")
    select = torch.zeros(1, 1, CHUNK_ROWS, CHUNK_ROWS, dtype=torch.bfloat16)
    open_rows = position % COMPRESS_RATIO
    for row in range(open_rows):
        select[0, 0, row, RAW_HISTORY_ROWS - open_rows + row] = 1.0
    return select


def verify_handoff_read_indices_rows(position: int, page_table=None) -> torch.Tensor:
    """Host image (int32 ``[1,1,32]``) of the verify hand-off's cache read: the 32 positions of the KV block at
    ``P & ~31``; with ``page_table`` (a :class:`Qwen38QSAPageTable`, M4 W16b) their pool rows through its host mirror
    (a 32-row block never crosses a page)."""

    if isinstance(position, bool) or type(position) is not int or position < 0:
        raise ValueError(f"position must be a non-negative int, got {position!r}")
    block_start = position - position % CACHE_WRITE_ROWS
    if page_table is not None:
        if not page_table.covers(block_start + CACHE_WRITE_ROWS):
            raise ValueError(f"the page table's {len(page_table.block_ids)} blocks do not hold row {block_start + 31}")
        block_start = page_table.physical_row(block_start)
    return (torch.arange(CACHE_WRITE_ROWS, dtype=torch.int32) + block_start).reshape(1, 1, CACHE_WRITE_ROWS)


@dataclass
class Qwen38TTNNQSAHandoffInputs:
    """U18: the verify hand-off's two position-dependent inputs as persistent device tensors, shared by every QSA
    layer (they depend on ``P`` alone): the cache read indices and the raw-key ring select. The host writes them
    (:meth:`write`) before a hand-off that reads them, so the hand-off can be captured once per ring residue."""

    read_indices: Any
    ring_select: Any
    position: int | None = None
    # PAGED (M4 W16b): the chain's Qwen38QSAPageTable; the read indices are written as pool rows through its mirror
    page_table: Any = None

    @classmethod
    def allocate(cls, mesh_device, page_table=None) -> "Qwen38TTNNQSAHandoffInputs":
        replicate = replicate_tensor_2d_mesh_mapper(mesh_device)
        read_indices = ttnn.from_torch(
            verify_handoff_read_indices_rows(0),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate,
        )
        ring_select = ttnn.from_torch(
            verify_handoff_ring_select_rows(0),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate,
        )
        return cls(read_indices, ring_select, 0, page_table)

    def write(self, mesh_device, position: int) -> None:
        """Host writes of ``P``'s read indices and ring select (outside any trace)."""

        replicate = replicate_tensor_2d_mesh_mapper(mesh_device)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                verify_handoff_read_indices_rows(position, self.page_table),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=replicate,
            ),
            self.read_indices,
        )
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                verify_handoff_ring_select_rows(position),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=replicate,
            ),
            self.ring_select,
        )
        self.position = position

    def tensors(self) -> tuple[Any, Any]:
        return self.read_indices, self.ring_select

    def deallocate(self) -> None:
        for tensor in (self.read_indices, self.ring_select):
            if tensor is not None and tensor.is_allocated():
                ttnn.deallocate(tensor)


# --------------------------------------------------------------------------- MTP v2 verify (R = k + 1 rows at any P)
# The verify body runs the R rows P .. P + R - 1 of one pass on the chunk path's 32-row operands at an
# arbitrary P (rows R .. 31 of every tile are padding: zero hidden rows, geometry of row R - 1).  Two
# facts bound the state it touches: R <= VERIFY_MAX_ROWS rows complete at most two compressed blocks
# (P // 4 and P // 4 + 1) and span at most two 32-row KV blocks (P & ~31 and the next one).  Both blocks of
# each kind are written every pass, so the op sequence never depends on P.
VERIFY_MAX_ROWS = 6
VERIFY_COMPLETED_BLOCKS = 2
RAW_HISTORY_ROWS = COMPRESS_RATIO - 1
RAW_WINDOW_TILE_ROWS = 2 * CACHE_WRITE_ROWS
STAGE_LANE_BIAS = CACHE_WRITE_ROWS


def qsa_verify_constant_rows(rows: int, allocated_compressed_blocks: int) -> dict[str, torch.Tensor]:
    """Host images of the verify constants of one row count (UINT32 as int64; the bf16 select stack as float).

    The row index templates are clamped to ``rows - 1`` so pad rows take the last real row's geometry (finite attention,
    no position past the pass). ``stage_a_lanes[i, j] = i - j + 32`` / ``stage_b_lanes = i - j + 64`` equal
    ``P % 32 + 32`` exactly where staging row i of the current / next KV block takes new row j. Row ``P % 4`` of
    ``pool_select_stack`` pools blocks P // 4 and P // 4 + 1 from the raw window ``[history tile | new rows tile]``; a
    block that does not complete in the pass pools finite garbage the per-row mask hides until it is rewritten.
    """

    if isinstance(rows, bool) or type(rows) is not int or not 1 <= rows <= VERIFY_MAX_ROWS:
        raise ValueError(f"QSA verify path admits 1..{VERIFY_MAX_ROWS} rows, got {rows!r}")
    blocks = validate_qsa_cache_capacity(allocated_compressed_blocks * COMPRESS_RATIO) // COMPRESS_RATIO
    clamped = torch.arange(CHUNK_ROWS, dtype=torch.int64).clamp(max=rows - 1).reshape(1, 1, CHUNK_ROWS, 1)
    lane = torch.arange(CHUNK_ROWS, dtype=torch.int64)
    offset = lane.reshape(CHUNK_ROWS, 1) - lane.reshape(1, CHUNK_ROWS)  # i - j
    new_row = lane.reshape(1, CHUNK_ROWS) < rows
    stack = torch.zeros(CHUNK_ROWS, CHUNK_ROWS * RAW_WINDOW_TILE_ROWS)
    for remainder in range(COMPRESS_RATIO):
        select = torch.zeros(CHUNK_ROWS, RAW_WINDOW_TILE_ROWS)
        for lane_in_block in range(COMPRESS_RATIO):
            if lane_in_block < remainder:
                select[0, RAW_HISTORY_ROWS - remainder + lane_in_block] = 1.0 / COMPRESS_RATIO
            elif lane_in_block - remainder < rows:
                select[0, CACHE_WRITE_ROWS + lane_in_block - remainder] = 1.0 / COMPRESS_RATIO
            if COMPRESS_RATIO - remainder + lane_in_block < rows:
                select[1, CACHE_WRITE_ROWS + COMPRESS_RATIO - remainder + lane_in_block] = 1.0 / COMPRESS_RATIO
        stack[remainder] = select.reshape(-1)
    return {
        "row_index_blocks": clamped.expand(1, 1, CHUNK_ROWS, blocks).contiguous(),
        "row_index_slots": clamped.expand(1, 1, CHUNK_ROWS, SPARSE_INDEX_CAPACITY).contiguous(),
        "stage_a_lanes": torch.where(new_row, offset + STAGE_LANE_BIAS, torch.zeros_like(offset)).reshape(
            1, 1, CHUNK_ROWS, CHUNK_ROWS
        ),
        "stage_b_lanes": torch.where(new_row, offset + 2 * STAGE_LANE_BIAS, torch.zeros_like(offset)).reshape(
            1, 1, CHUNK_ROWS, CHUNK_ROWS
        ),
        "arange32_row": lane.reshape(1, 1, 1, CHUNK_ROWS),
        "pool_select_stack": stack.reshape(1, 1, CHUNK_ROWS, CHUNK_ROWS * RAW_WINDOW_TILE_ROWS),
        "rows_u32": torch.tensor([[[[rows]]]], dtype=torch.int64),
    }


# --------------------------------------------------------------------------- batched lanes (32 rows)
# B lanes decode together in one 32-row tile (row u = lane u; the position row carries P_u). The KV cache is one
# [1,1,B*C,512] ROW_MAJOR tensor with lane u at rows [uC, (u+1)C): sparse_sdpa reads one cache by absolute row id, so
# every id of row u carries the offset u*C. The compressed cache is [B,1,blocks+32,128] (user u = lane u); staging and
# the raw-key ring are per-lane slot tiles written by exact 0/1 selection matmuls.

INDEXER_FORMS = ("wide", "per_lane")
LANE_CORE_GRID_WIDTH = 8


def lane_kv_offsets(lanes: int, allocated_context: int, *, paged: bool = False) -> list[int]:
    """Row offset of every lane's KV region in the flat cache: ``u * C`` for the active lanes, 0 for idle rows (their
    ids then point into lane 0's region, always in range).  ``paged`` (M4 W14b): all 0, the lanes' ids are lane-local
    logical rows that each lane's page-table row translates."""

    lanes = require_lane_count(lanes, label="QSA lane count")
    capacity = validate_qsa_cache_capacity(allocated_context)
    if paged:
        return [0] * MAX_LANES
    return [lane * capacity if lane < lanes else 0 for lane in range(MAX_LANES)]


def qsa_lane_constant_rows(lanes: int, allocated_context: int, *, paged: bool = False) -> dict[str, torch.Tensor]:
    """Host images of the lane constants (UINT32 rows as int64; the bf16 select tiles as float).

    ``arange32_tile`` ``[1,1,32,32]`` element ``(r, u) = r``; ``lane_indicator`` ``[1,B,32,32]`` element
    ``(u; r, c) = c == u``; ``kv_offsets_row`` ``[1,1,1,32]`` lane ``u = u*C`` (0 past the active lanes);
    ``block_offsets_lanes`` ``[1,1,32,2048]`` and ``arange_slots_lanes`` ``[1,1,32,2080]``: the chunk's rows plus
    row ``u``'s offset.
    """

    offsets = torch.tensor(lane_kv_offsets(lanes, allocated_context, paged=paged), dtype=torch.int64)
    rows = torch.arange(MAX_LANES, dtype=torch.int64)
    indicator = torch.zeros(1, lanes, MAX_LANES, MAX_LANES)
    for lane in range(lanes):
        indicator[0, lane, :, lane] = 1.0
    return {
        "arange32_tile": rows.reshape(1, 1, MAX_LANES, 1).expand(1, 1, MAX_LANES, MAX_LANES).contiguous(),
        "lane_indicator": indicator,
        "kv_offsets_row": offsets.reshape(1, 1, 1, MAX_LANES),
        "block_offsets_lanes": qsa_row_constants()["block_offsets"].reshape(1, 1, 1, TOKEN_BUDGET)
        + offsets.reshape(1, 1, MAX_LANES, 1),
        "arange_slots_lanes": torch.arange(SPARSE_INDEX_CAPACITY, dtype=torch.int64).reshape(1, 1, 1, -1)
        + offsets.reshape(1, 1, MAX_LANES, 1),
    }


def lane_core_range_set(lanes: int):
    """``lanes`` cores row-wise over an 8-wide grid: one compressed-row user per core for ``paged_update_cache``."""

    lanes = require_lane_count(lanes, label="QSA lane count")
    return ttnn.num_cores_to_corerangeset(
        lanes, ttnn.CoreCoord(LANE_CORE_GRID_WIDTH, -(-lanes // LANE_CORE_GRID_WIDTH)), True
    )


@dataclass(frozen=True)
class Qwen38TTNNQSALaneConstants:
    """Replicated constants of one lane count, one set per model (see :func:`qsa_lane_constant_rows`).

    UINT32 TILE ``arange32_tile``; BF16 TILE ``lane_indicator``; UINT32 ROW_MAJOR ``kv_offsets_row``,
    ``block_offsets_lanes``, ``arange_slots_lanes``; ``compressed_rows_memory_config`` height-shards the
    ``[1,B,1,128]`` compressed rows one user per core; ``indexer_form`` picks the wide or the per-lane indexer.
    """

    lanes: int
    allocated_context: int
    indexer_form: str
    arange32_tile: Any
    lane_indicator: Any
    kv_offsets_row: Any
    block_offsets_lanes: Any
    arange_slots_lanes: Any
    compressed_rows_memory_config: Any
    # M4 W14b: the paged lanes' constants (every lane offset 0: lane-local ids through the lanes' page table)
    paged: bool = False

    @classmethod
    def build(
        cls,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        *,
        lanes: int,
        allocated_context: int,
        indexer_form: str = "wide",
        paged: bool = False,
    ) -> "Qwen38TTNNQSALaneConstants":
        mesh_contract.validate_mesh(mesh_device)
        lanes = require_lane_count(lanes, label="QSA lane count")
        allocated_context = validate_qsa_cache_capacity(allocated_context)
        if indexer_form not in INDEXER_FORMS:
            raise ValueError(f"QSA lane indexer form must be one of {INDEXER_FORMS}, got {indexer_form!r}")
        if paged and indexer_form != "per_lane":
            raise ValueError("the paged lanes score with the per-lane indexer (one table row per call)")
        host = qsa_lane_constant_rows(lanes, allocated_context, paged=paged)
        uploaded: list[Any] = []

        def upload_uint32(name: str, layout):
            tensor = _upload_uint32(mesh_device, mesh_contract, host[name], layout=layout)
            uploaded.append(tensor)
            return tensor

        try:
            indicator = ttnn.from_torch(
                host["lane_indicator"].to(torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
            )
            uploaded.append(indicator)
            _require_shape(indicator, (1, lanes, MAX_LANES, MAX_LANES), "QSA lane indicator")
            mesh_contract.validate_tensor(indicator, placement=TensorPlacement.REPLICATED)
            return cls(
                lanes=lanes,
                allocated_context=allocated_context,
                indexer_form=indexer_form,
                arange32_tile=upload_uint32("arange32_tile", ttnn.TILE_LAYOUT),
                lane_indicator=indicator,
                kv_offsets_row=upload_uint32("kv_offsets_row", ttnn.ROW_MAJOR_LAYOUT),
                block_offsets_lanes=upload_uint32("block_offsets_lanes", ttnn.ROW_MAJOR_LAYOUT),
                arange_slots_lanes=upload_uint32("arange_slots_lanes", ttnn.ROW_MAJOR_LAYOUT),
                compressed_rows_memory_config=ttnn.create_sharded_memory_config(
                    (ttnn.TILE_SIZE, INDEX_HEAD_DIM),
                    lane_core_range_set(lanes),
                    ttnn.ShardStrategy.HEIGHT,
                    ttnn.ShardOrientation.ROW_MAJOR,
                    use_height_and_width_as_shard_shape=True,
                ),
                paged=paged,
            )
        except BaseException:
            _deallocate(*uploaded)
            raise

    def deallocate(self) -> None:
        _deallocate(
            self.arange32_tile,
            self.lane_indicator,
            self.kv_offsets_row,
            self.block_offsets_lanes,
            self.arange_slots_lanes,
        )


@dataclass(frozen=True)
class Qwen38TTNNQSALaneInputs:
    """Per-step device tensors derived from the position row; shared by all QSA layers.

    Row u of each per-row field is the 1-row input at ``P_u`` (tail ids carrying lane u's KV offset). The KV and ring
    hit tiles / keep columns are the per-lane selection operands; ``kv_block_start`` (``P_u & ~31``, no lane offset)
    and ``kv_row_hit`` are what the fused QSA kernels read, so this object is the ``position`` of the fused lane body
    (:meth:`Qwen38TTNNQSA._forward_decode_lanes_fused`).
    """

    kv_row_start_row: Any
    kv_row_start_lanes: tuple[Any, ...]
    block_index_i32: Any
    kv_hit_tiles: Any
    kv_keep_col: Any
    ring_hit_tiles: Any
    ring_keep_col: Any
    indexer_neg_mask: Any
    row_keep_bits: Any
    row_fill: Any
    kv_block_start: Any
    kv_row_hit: Any
    # The block top-k's device search bound, UINT32 ROW_MAJOR [1,1,1,1]: topk_bound_value of the
    # largest lane position (pad lanes repeat lane 0's), one bound for all 32 rows; None searches the whole row.
    topk_valid_length: Any = None
    # LANES_AS_DECODE: lane u's own bound (topk_bound_value of P_u), one UINT32 [1,1,1,1] per lane; () uses the above.
    topk_valid_lengths: tuple[Any, ...] = ()

    def deallocate(self) -> None:
        _deallocate(
            *self.topk_valid_lengths,
            self.kv_row_start_row,
            *self.kv_row_start_lanes,
            self.block_index_i32,
            self.kv_hit_tiles,
            self.kv_keep_col,
            self.ring_hit_tiles,
            self.ring_keep_col,
            self.indexer_neg_mask,
            self.row_keep_bits,
            self.row_fill,
            self.kv_block_start,
            self.kv_row_hit,
            self.topk_valid_length,
        )


@dataclass(frozen=True)
class Qwen38TTNNQSAFusedLaneInputs:
    """The fused QSA lane body's position inputs alone (the fused position derive's lane form): the five fields of
    :class:`Qwen38TTNNQSALaneInputs` the six programs read.  ``kv_block_start`` UINT32 ROW_MAJOR ``[1,1,1,32]``
    (P_u & ~31), ``kv_row_hit`` BF16 TILE ``[1,B,32,1]``, ``indexer_neg_mask`` BF16 ROW_MAJOR ``[1,1,32,blocks]``,
    ``row_keep_bits`` / ``row_fill`` UINT32 ROW_MAJOR ``[1,1,32,2080]``.  The lane chain refuses it (it needs the
    selection tiles and scalars)."""

    kv_block_start: Any
    kv_row_hit: Any
    indexer_neg_mask: Any
    row_keep_bits: Any
    row_fill: Any
    topk_valid_length: Any = None  # as Qwen38TTNNQSALaneInputs.topk_valid_length
    topk_valid_lengths: tuple[Any, ...] = ()  # as Qwen38TTNNQSALaneInputs.topk_valid_lengths

    def deallocate(self) -> None:
        _deallocate(
            *self.topk_valid_lengths,
            self.kv_block_start,
            self.kv_row_hit,
            self.indexer_neg_mask,
            self.row_keep_bits,
            self.row_fill,
            self.topk_valid_length,
        )


FUSED_LANE_INPUT_FIELDS = tuple(Qwen38TTNNQSAFusedLaneInputs.__dataclass_fields__)


def derive_qsa_lane_inputs(
    position_row,
    constants: Qwen38TTNNQSAPositionConstants,
    chunk: Qwen38TTNNQSAChunkConstants,
    lanes: Qwen38TTNNQSALaneConstants,
) -> Qwen38TTNNQSALaneInputs:
    """:func:`derive_qsa_position_inputs` for the lanes of a position row: the chunk's same-shape templates with
    row u = ``P_u`` (the row reshaped to a ``[32,1]`` column and repeated along the width, no arithmetic), then the
    chunk derivation's exact UINT32 ops with lane u's KV offset in the tail ids; the one-hots compare the
    ``arange32_tile`` rows against the row's remainders (row broadcast) and become the per-lane selection tiles
    through the lane indicator (batch broadcast of the one-hot) and the keep columns through a row sum."""

    _require_shape(position_row, POSITION_INDEX_ROW_SHAPE, "QSA position row")
    if position_row.dtype != ttnn.uint32 or position_row.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise RuntimeError(f"QSA position row must be UINT32 ROW_MAJOR, got {tensor_metadata(position_row)}")
    dram = ttnn.DRAM_MEMORY_CONFIG
    u32 = ttnn.uint32
    blocks = chunk.allocated_compressed_blocks
    if blocks != constants.allocated_compressed_blocks:
        raise ValueError(
            f"QSA chunk constants were built for {blocks} blocks, "
            f"the position constants for {constants.allocated_compressed_blocks}"
        )
    if lanes.allocated_context != blocks * COMPRESS_RATIO:
        raise ValueError(
            f"QSA lane constants were built for {lanes.allocated_context} tokens, "
            f"the position constants for {blocks * COMPRESS_RATIO}"
        )
    count = lanes.lanes

    # Lane u's slab row in the flat cache, as one row and as B scalars; its compressed block as B INT32 users.
    # kv_block_start (no lane offset) is kept: the fused kernels read lane u's P_u & ~31 from it.
    kv_block_start = ttnn.bitwise_and(position_row, constants.high27_mask, memory_config=dram)
    kv_row_start_row = ttnn.add(kv_block_start, lanes.kv_offsets_row, memory_config=dram)
    kv_row_start_lanes = tuple(
        ttnn.slice(kv_row_start_row, (0, 0, 0, lane), (1, 1, 1, lane + 1), memory_config=dram) for lane in range(count)
    )
    block_index = ttnn.bitwise_right_shift(position_row, 2, memory_config=dram)
    block_index_lanes = (
        block_index
        if count == MAX_LANES
        else ttnn.slice(block_index, (0, 0, 0, 0), (1, 1, 1, count), memory_config=dram)
    )
    block_index_i32 = ttnn.reshape(ttnn.typecast(block_index_lanes, ttnn.int32, memory_config=dram), (count,))
    _deallocate(block_index, None if block_index_lanes is block_index else block_index_lanes)

    def one_hot(modulus_mask: int):
        # Row broadcast of the [1,1,1,32] remainder row over the [1,1,32,32] arange rows: element (r, u) hits when
        # r == P_u mod (mask + 1).  eq() writes 0/1 UINT32; the typecast is exact.  The lane indicator keeps column
        # u of lane u's copy (the selection tile); its row sum is that column (the hit column), and rsub(x, 1.0) is
        # exact on {0.0, 1.0}.
        remainder = ttnn.bitwise_and(position_row, modulus_mask, memory_config=dram)
        remainder_tiled = ttnn.to_layout(remainder, ttnn.TILE_LAYOUT, memory_config=dram)
        hit_bits = ttnn.eq(lanes.arange32_tile, remainder_tiled, dtype=u32, memory_config=dram)
        hit = ttnn.typecast(hit_bits, ttnn.bfloat16, memory_config=dram)
        hit_tiles = ttnn.multiply(lanes.lane_indicator, hit, memory_config=dram)
        hit_col = ttnn.sum(hit_tiles, dim=3, keepdim=True, memory_config=dram)
        keep_col = ttnn.rsub(hit_col, 1.0, memory_config=dram)
        _deallocate(remainder, remainder_tiled, hit_bits, hit)
        return hit_tiles, keep_col, hit_col

    # The KV hit column (lane u's one-hot of P_u % 32) is kept: it is the fused kernels' kv_row_hit per lane.
    kv_hit_tiles, kv_keep_col, kv_row_hit = one_hot(KV_ROW_MASK)
    ring_hit_tiles, ring_keep_col, ring_hit_col = one_hot(COMPRESS_RATIO - 1)
    _deallocate(ring_hit_col)

    # Column form of the templates: row u carries P_u along the whole width.  The column is a ROW_MAJOR view of
    # the resident row (fresh id, same buffer): never deallocated.
    lane_column = ttnn.reshape(position_row, (1, 1, MAX_LANES, 1))
    context_blocks = ttnn.repeat(lane_column, (1, 1, 1, blocks), memory_config=dram)
    positions = ttnn.repeat(lane_column, (1, 1, 1, SPARSE_INDEX_CAPACITY), memory_config=dram)

    # Per lane u: context = P_u + 1, complete = context // 4; blocks at or past complete are masked.
    context_blocks_plus = ttnn.add(context_blocks, 1, memory_config=dram)
    complete_blocks_rows = ttnn.bitwise_right_shift(context_blocks_plus, 2, memory_config=dram)
    valid_bits = ttnn.lt(chunk.arange_blocks_rows, complete_blocks_rows, dtype=u32, memory_config=dram)
    valid = ttnn.typecast(valid_bits, ttnn.bfloat16, memory_config=dram)
    invalid = ttnn.rsub(valid, 1.0, memory_config=dram)
    indexer_neg_mask = ttnn.multiply(invalid, INDEXER_MASK_VALUE, memory_config=dram)
    _deallocate(context_blocks, context_blocks_plus, complete_blocks_rows, valid_bits, valid, invalid)
    topk_valid_length = topk_search_bound_row(position_row, blocks=blocks)

    # The sparse row per lane u, as the 1-row chain on [1,1,32,2080] operands (the chunk derivation's ops); the
    # tail ids start from row u's offset arange, so they address lane u's region of the flat cache.
    context_length = ttnn.add(positions, 1, memory_config=dram)
    complete_blocks = ttnn.bitwise_right_shift(context_length, 2, memory_config=dram)
    selected_blocks = ttnn.minimum(complete_blocks, BLOCK_TOPK, memory_config=dram)
    lo = ttnn.bitwise_left_shift(selected_blocks, 2, memory_config=dram)
    tail_count = ttnn.bitwise_and(context_length, COMPRESS_RATIO - 1, memory_config=dram)
    hi = ttnn.add(lo, tail_count, memory_config=dram)
    before_lo = ttnn.lt(chunk.arange_slots_rows, lo, dtype=u32, memory_config=dram)
    row_keep_bits = ttnn.multiply(before_lo, chunk.all_ones_rows, memory_config=dram)
    skipped_blocks = ttnn.subtract(complete_blocks, selected_blocks, memory_config=dram)
    tail_shift = ttnn.bitwise_left_shift(skipped_blocks, 2, memory_config=dram)
    tail_ids = ttnn.add(lanes.arange_slots_lanes, tail_shift, memory_config=dram)
    from_lo = ttnn.ge(chunk.arange_slots_rows, lo, dtype=u32, memory_config=dram)
    before_hi = ttnn.lt(chunk.arange_slots_rows, hi, dtype=u32, memory_config=dram)
    tail_bits = ttnn.multiply(from_lo, before_hi, memory_config=dram)
    row_tail_fill = ttnn.multiply(tail_ids, tail_bits, memory_config=dram)
    from_hi = ttnn.ge(chunk.arange_slots_rows, hi, dtype=u32, memory_config=dram)
    row_sentinel_bits = ttnn.multiply(from_hi, chunk.all_ones_rows, memory_config=dram)
    row_fill = ttnn.bitwise_or(row_tail_fill, row_sentinel_bits, memory_config=dram)
    _deallocate(
        positions,
        context_length,
        complete_blocks,
        selected_blocks,
        lo,
        tail_count,
        hi,
        before_lo,
        skipped_blocks,
        tail_shift,
        tail_ids,
        from_lo,
        before_hi,
        tail_bits,
        row_tail_fill,
        from_hi,
        row_sentinel_bits,
    )
    inputs = Qwen38TTNNQSALaneInputs(
        kv_row_start_row=kv_row_start_row,
        kv_row_start_lanes=kv_row_start_lanes,
        block_index_i32=block_index_i32,
        kv_hit_tiles=kv_hit_tiles,
        kv_keep_col=kv_keep_col,
        ring_hit_tiles=ring_hit_tiles,
        ring_keep_col=ring_keep_col,
        indexer_neg_mask=indexer_neg_mask,
        row_keep_bits=row_keep_bits,
        row_fill=row_fill,
        kv_block_start=kv_block_start,
        kv_row_hit=kv_row_hit,
        topk_valid_length=topk_valid_length,
    )
    for name, tensor, shape, dtype, layout in (
        ("kv_row_start_row", kv_row_start_row, POSITION_INDEX_ROW_SHAPE, u32, ttnn.ROW_MAJOR_LAYOUT),
        *(
            (f"kv_row_start_lanes[{lane}]", scalar, (1, 1, 1, 1), u32, ttnn.ROW_MAJOR_LAYOUT)
            for lane, scalar in enumerate(kv_row_start_lanes)
        ),
        ("block_index_i32", block_index_i32, (count,), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
        ("kv_hit_tiles", kv_hit_tiles, (1, count, MAX_LANES, MAX_LANES), ttnn.bfloat16, ttnn.TILE_LAYOUT),
        ("kv_keep_col", kv_keep_col, (1, count, MAX_LANES, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT),
        ("ring_hit_tiles", ring_hit_tiles, (1, count, MAX_LANES, MAX_LANES), ttnn.bfloat16, ttnn.TILE_LAYOUT),
        ("ring_keep_col", ring_keep_col, (1, count, MAX_LANES, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT),
        ("indexer_neg_mask", indexer_neg_mask, (1, 1, MAX_LANES, blocks), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
        ("row_keep_bits", row_keep_bits, (1, 1, MAX_LANES, SPARSE_INDEX_CAPACITY), u32, ttnn.ROW_MAJOR_LAYOUT),
        ("row_fill", row_fill, (1, 1, MAX_LANES, SPARSE_INDEX_CAPACITY), u32, ttnn.ROW_MAJOR_LAYOUT),
        ("kv_block_start", kv_block_start, POSITION_INDEX_ROW_SHAPE, u32, ttnn.ROW_MAJOR_LAYOUT),
        ("kv_row_hit", kv_row_hit, (1, count, MAX_LANES, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT),
        ("topk_valid_length", topk_valid_length, (1, 1, 1, 1), u32, ttnn.ROW_MAJOR_LAYOUT),
    ):
        _require_shape(tensor, shape, f"QSA lane input {name}")
        if tensor.dtype != dtype or tensor.layout != layout:
            raise RuntimeError(
                f"QSA lane input {name} must be {dtype} {layout} {list(shape)}, got {tensor_metadata(tensor)}"
            )
    return inputs


def emulate_qsa_lane_inputs(positions, *, allocated_compressed_blocks: int, lanes: int) -> dict[str, torch.Tensor]:
    """Torch reference of :func:`derive_qsa_lane_inputs` (same names as its tensor fields): row / user u is
    :func:`emulate_qsa_position_inputs` at ``positions[u]`` (32 lane positions, any residues: the emulation does
    not enforce the residue rule) with lane u's KV offset added to its slab row and its tail ids."""

    values = [int(value) for value in positions]
    if len(values) != MAX_LANES:
        raise ValueError(f"QSA lane emulation needs {MAX_LANES} lane positions, got {len(values)}")
    blocks = validate_qsa_cache_capacity(allocated_compressed_blocks * COMPRESS_RATIO) // COMPRESS_RATIO
    offsets = lane_kv_offsets(lanes, blocks * COMPRESS_RATIO)
    rows = [emulate_qsa_position_inputs(value, allocated_compressed_blocks=blocks) for value in values]
    slots = torch.arange(SPARSE_INDEX_CAPACITY, dtype=torch.int64).reshape(1, 1, 1, SPARSE_INDEX_CAPACITY)
    fills = []
    for lane, (value, row) in enumerate(zip(values, rows)):
        geometry = qsa_selection_geometry(value + 1)
        lo = geometry.complete_token_count
        tail = ((slots >= lo) & (slots < lo + geometry.tail_count)).to(torch.int64)
        fills.append(row["row_fill"] + offsets[lane] * tail)
    indicator = torch.zeros(1, lanes, MAX_LANES, MAX_LANES, dtype=torch.bfloat16)
    for lane in range(lanes):
        indicator[0, lane, :, lane] = 1.0
    hit = {
        name: torch.stack([rows[lane][name][0, 0] for lane in range(lanes)]).reshape(1, lanes, MAX_LANES, 1)
        for name in ("kv_row_hit", "ring_hit")
    }
    return {
        "kv_row_start_row": torch.cat([row["kv_block_start"] for row in rows], dim=3)
        + torch.tensor(offsets, dtype=torch.int64).reshape(1, 1, 1, MAX_LANES),
        "block_index_i32": torch.cat([rows[lane]["block_index_i32"] for lane in range(lanes)]),
        "kv_hit_tiles": hit["kv_row_hit"] * indicator,
        "kv_keep_col": torch.tensor(1.0, dtype=torch.bfloat16) - hit["kv_row_hit"],
        "ring_hit_tiles": hit["ring_hit"] * indicator,
        "ring_keep_col": torch.tensor(1.0, dtype=torch.bfloat16) - hit["ring_hit"],
        "indexer_neg_mask": torch.cat([row["indexer_neg_mask"] for row in rows], dim=2),
        "row_keep_bits": torch.cat([row["row_keep_bits"] for row in rows], dim=2),
        "row_fill": torch.cat(fills, dim=2),
        "kv_block_start": torch.cat([row["kv_block_start"] for row in rows], dim=3),
        "kv_row_hit": hit["kv_row_hit"],
        "topk_valid_length": torch.full((1, 1, 1, 1), topk_bound_value(max(values), blocks), dtype=torch.int64),
    }


@dataclass(frozen=True)
class Qwen38TTNNQSAVerifyConstants:
    """Replicated constants of the verify path for one row count, beside one set of chunk constants.

    Exposes the six template names :func:`derive_qsa_chunk_inputs` reads (the row index templates clamped to
    ``rows``), so a verify pass's per-row masks and sparse rows are the chunk derivation on the clamped templates; plus
    the staging lane rows and ``pool_select_stack``, read with one exact one-hot matmul per pass.
    """

    rows: int
    chunk: Qwen38TTNNQSAChunkConstants
    row_index_blocks: Any
    row_index_slots: Any
    stage_a_lanes: Any
    stage_b_lanes: Any
    arange32_row: Any
    pool_select_stack: Any
    select_compute_config: Any
    rows_u32: Any = None  # R as a UINT32 ROW_MAJOR [1,1,1,1] scalar: the fused verify rows form reads it on the core

    @property
    def allocated_compressed_blocks(self) -> int:
        return self.chunk.allocated_compressed_blocks

    @property
    def arange_blocks_rows(self):
        return self.chunk.arange_blocks_rows

    @property
    def arange_slots_rows(self):
        return self.chunk.arange_slots_rows

    @property
    def all_ones_rows(self):
        return self.chunk.all_ones_rows

    @classmethod
    def build(
        cls, mesh_device, mesh_contract: Qwen38MeshContract, chunk: Qwen38TTNNQSAChunkConstants, *, rows: int
    ) -> "Qwen38TTNNQSAVerifyConstants":
        mesh_contract.validate_mesh(mesh_device)
        host = qsa_verify_constant_rows(rows, chunk.allocated_compressed_blocks)
        uploaded: list[Any] = []

        def upload_uint32(name: str, layout):
            tensor = _upload_uint32(mesh_device, mesh_contract, host[name], layout=layout)
            uploaded.append(tensor)
            return tensor

        try:
            stack = ttnn.from_torch(
                host["pool_select_stack"].to(torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
            )
            uploaded.append(stack)
            _require_shape(stack, (1, 1, CHUNK_ROWS, CHUNK_ROWS * RAW_WINDOW_TILE_ROWS), "QSA verify pool select stack")
            mesh_contract.validate_tensor(stack, placement=TensorPlacement.REPLICATED)
            return cls(
                rows=rows,
                chunk=chunk,
                row_index_blocks=upload_uint32("row_index_blocks", ttnn.ROW_MAJOR_LAYOUT),
                row_index_slots=upload_uint32("row_index_slots", ttnn.ROW_MAJOR_LAYOUT),
                stage_a_lanes=upload_uint32("stage_a_lanes", ttnn.TILE_LAYOUT),
                stage_b_lanes=upload_uint32("stage_b_lanes", ttnn.TILE_LAYOUT),
                arange32_row=upload_uint32("arange32_row", ttnn.TILE_LAYOUT),
                pool_select_stack=stack,
                rows_u32=upload_uint32("rows_u32", ttnn.ROW_MAJOR_LAYOUT),
                select_compute_config=ttnn.WormholeComputeKernelConfig(
                    math_fidelity=ttnn.MathFidelity.HiFi4,
                    math_approx_mode=False,
                    fp32_dest_acc_en=True,
                    packer_l1_acc=False,
                ),
            )
        except BaseException:
            _deallocate(*uploaded)
            raise

    def deallocate(self) -> None:
        _deallocate(
            self.row_index_blocks,
            self.row_index_slots,
            self.stage_a_lanes,
            self.stage_b_lanes,
            self.arange32_row,
            self.pool_select_stack,
            self.rows_u32,
        )


@dataclass(frozen=True)
class Qwen38TTNNQSAVerifyInputs:
    """Per-pass device tensors of the verify path, derived from ``P``; shared by every QSA layer.

    ``chunk`` holds the per-row masks and sparse rows on the clamped templates and the two block indices a pass can
    complete (P // 4, P // 4 + 1). The staging selects place new row j at staging row P % 32 + j of the current / next
    KV block, ``stage_keep`` keeps the committed rows below P % 32, and ``pool_select`` pools the two blocks out of the
    raw window. ``single_row`` (the draft rows) never reaches the next KV or compressed block, so those fields are None.
    ``position`` and ``rows_u32`` are references for the fused verify rows form, not released here.
    """

    chunk: Qwen38TTNNQSAChunkInputs
    kv_block_start_next: Any
    kv_read_indices: Any
    kv_read_row: Any
    stage_keep: Any
    stage_a_select: Any
    stage_b_select: Any
    pool_select: Any
    single_row: bool = False
    position: Any = None
    rows_u32: Any = None
    rows: int = CHUNK_ROWS  # R, the pass's live rows (host constant of the verify constants); rows past R are padding
    paged: bool = False  # M4 W16b: kv_read_indices are pool rows through the chain's page table
    # D40 A (QSA_LIVE_ROWS): the chunk's block mask cut to its R live rows, BF16 ROW_MAJOR [1, 1, R, blocks]; None
    # when the live-row score does not serve (R = 32, no collective, or no 32-row mask)
    live_neg_mask: Any = None

    def deallocate(self) -> None:
        self.chunk.deallocate()
        _deallocate(
            self.live_neg_mask,
            self.kv_block_start_next,
            self.kv_read_row,
            self.stage_keep,
            self.stage_a_select,
            self.stage_b_select,
            self.pool_select,
        )


def derive_qsa_single_row_chunk(
    position_scalar,
    position_row,
    constants: Qwen38TTNNQSAPositionConstants,
    verify: Qwen38TTNNQSAVerifyConstants,
    *,
    zero_row,
    cos_table,
    sin_table,
) -> Qwen38TTNNQSAChunkInputs:
    """D19: the chunk inputs of ``derive_qsa_verify_inputs(single_row=True)`` (the MTP draft rows) with the 32-row
    masks, sparse rows and top-k bound from one ``position_derive_lanes`` program instead of ~35 uint32 ops on the
    ``[32, blocks]`` / ``[32, 2080]`` templates.

    ``position_row`` is ``P`` in all 32 lanes (UINT32 ROW_MAJOR ``[1,1,1,32]``), ``zero_row`` a UINT32 zero row (no
    lane KV offset, no rotary shift). With one live row the verify templates are clamped to row 0, so every template
    row is the 1-row derive at ``P``: lane u of the lanes program at ``P_u = P``, bitwise (exact integer and copy work
    on both sides; ``tests/test_d19_draft_derive_device.py``). The program's RoPE and KV-hit outputs are unused."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import position_derive as pd

    if verify.rows != 1:
        raise ValueError(f"the single-row chunk derive serves one live row, got {verify.rows}")
    dram = ttnn.DRAM_MEMORY_CONFIG
    outs = pd.position_derive_lanes(
        position_row,
        zero_row,
        cos_table,
        sin_table,
        blocks=constants.allocated_compressed_blocks,
        lanes=1,
        rope_shift_row=zero_row,
    )
    for name in ("kv_block_start", "kv_row_hit", "index_row", "block_start_row", "cos", "sin", "block_start_cos",
                 "block_start_sin"):
        ttnn.deallocate(outs[name])
    kv_block_start = ttnn.bitwise_and(position_scalar, constants.high27_mask, memory_config=dram)
    block_index = ttnn.bitwise_right_shift(position_scalar, 2, memory_config=dram)
    block_index_i32 = ttnn.reshape(ttnn.typecast(block_index, ttnn.int32, memory_config=dram), (1,))
    _deallocate(block_index)
    return Qwen38TTNNQSAChunkInputs(
        rows=CHUNK_ROWS,
        kv_block_start=kv_block_start,
        block_index_i32=(block_index_i32,),
        indexer_neg_mask=outs["indexer_neg_mask"],
        row_keep_bits=outs["row_keep_bits"],
        row_fill=outs["row_fill"],
        topk_valid_length=outs["topk_valid_length"],
    )


def derive_qsa_verify_inputs(
    position_scalar,
    constants: Qwen38TTNNQSAPositionConstants,
    verify: Qwen38TTNNQSAVerifyConstants,
    *,
    single_row: bool = False,
    page_table=None,
    page_size: int = 0,
    chunk: Qwen38TTNNQSAChunkInputs | None = None,
) -> Qwen38TTNNQSAVerifyInputs:
    """:func:`derive_qsa_chunk_inputs` on the clamped templates plus the two-block staging selects.

    Exact UINT32 ops on the replicated scalar ``P``; the only casts are the 0/1 selects to BF16 and the pool select
    (one row of a 0.25-valued stack picked by a one-hot matmul). No value is read back to the host.

    PAGED (``page_table`` the chain's int32 table tensor, ``page_size``; M4 W16b): the KV read indices are pool rows
    (one translation per step, shared by every layer's pool: all pools share the table).
    """

    if chunk is None:
        chunk = derive_qsa_chunk_inputs(
            position_scalar, constants, verify, completed_blocks=1 if single_row else VERIFY_COMPLETED_BLOCKS
        )
    elif not single_row:
        raise ValueError("precomputed chunk inputs serve the single-row (draft) form only")
    dram = ttnn.DRAM_MEMORY_CONFIG
    u32 = ttnn.uint32
    allocated: list[Any] = []
    try:
        kv_block_start_next = None
        if not single_row:
            kv_block_start_next = ttnn.add(chunk.kv_block_start, CACHE_WRITE_ROWS, memory_config=dram)
            allocated.append(kv_block_start_next)
        # The rank-3 index row is a view of the rank-4 add result (a new tensor id over the same buffer, as the
        # device-token embedding's index reshape): the rank-4 row stays alive as the owner and is the one released.
        read_row = ttnn.add(verify.chunk.arange32_lanes, chunk.kv_block_start, memory_config=dram)
        if page_table is not None:
            from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_pages

            logical_row = read_row
            read_row = qsa_pages.paged_rows_composed(logical_row, page_table, page_size)
            _deallocate(logical_row)
        allocated.append(read_row)
        kv_read_indices = ttnn.reshape(read_row, (1, 1, CACHE_WRITE_ROWS))

        position_tiled = ttnn.to_layout(position_scalar, ttnn.TILE_LAYOUT, memory_config=dram)
        remainder = ttnn.bitwise_and(position_tiled, KV_ROW_MASK, memory_config=dram)  # P % 32
        keep_bits = ttnn.lt(constants.arange32_col, remainder, dtype=u32, memory_config=dram)
        stage_keep = ttnn.typecast(keep_bits, ttnn.bfloat16, memory_config=dram)
        allocated.append(stage_keep)
        lane_key = ttnn.add(remainder, STAGE_LANE_BIAS, memory_config=dram)  # P % 32 + 32
        a_bits = ttnn.eq(verify.stage_a_lanes, lane_key, dtype=u32, memory_config=dram)
        stage_a_select = ttnn.typecast(a_bits, ttnn.bfloat16, memory_config=dram)
        allocated.append(stage_a_select)
        stage_b_select = b_bits = None
        if not single_row:
            b_bits = ttnn.eq(verify.stage_b_lanes, lane_key, dtype=u32, memory_config=dram)
            stage_b_select = ttnn.typecast(b_bits, ttnn.bfloat16, memory_config=dram)
            allocated.append(stage_b_select)
        block_remainder = ttnn.bitwise_and(position_tiled, COMPRESS_RATIO - 1, memory_config=dram)  # P % 4
        onehot_bits = ttnn.eq(verify.arange32_row, block_remainder, dtype=u32, memory_config=dram)
        onehot = ttnn.typecast(onehot_bits, ttnn.bfloat16, memory_config=dram)
        select_flat = ttnn.matmul(
            onehot, verify.pool_select_stack, memory_config=dram, compute_kernel_config=verify.select_compute_config
        )
        _require_shape(select_flat, (1, 1, 1, CHUNK_ROWS * RAW_WINDOW_TILE_ROWS), "QSA verify pool select row")
        # The last dim changes: a real relayout into a new buffer, not a view of select_flat.
        pool_select = ttnn.reshape(select_flat, (1, 1, CHUNK_ROWS, RAW_WINDOW_TILE_ROWS))
        allocated.append(pool_select)
        _deallocate(
            position_tiled,
            remainder,
            keep_bits,
            lane_key,
            a_bits,
            b_bits,
            block_remainder,
            onehot_bits,
            onehot,
            select_flat,
        )
    except BaseException:
        chunk.deallocate()
        _deallocate(*allocated)
        raise
    live_neg_mask = None
    if live_neg_mask_applies(verify.rows) and chunk.indexer_neg_mask is not None:
        blocks = _shape(chunk.indexer_neg_mask)[3]
        live_neg_mask = ttnn.slice(chunk.indexer_neg_mask, (0, 0, 0, 0), (1, 1, verify.rows, blocks), memory_config=dram)
    inputs = Qwen38TTNNQSAVerifyInputs(
        live_neg_mask=live_neg_mask,
        chunk=chunk,
        kv_block_start_next=kv_block_start_next,
        kv_read_indices=kv_read_indices,
        kv_read_row=read_row,
        stage_keep=stage_keep,
        stage_a_select=stage_a_select,
        stage_b_select=stage_b_select,
        pool_select=pool_select,
        single_row=single_row,
        position=position_scalar,
        rows_u32=verify.rows_u32,
        rows=verify.rows,
        paged=page_table is not None,
    )
    for name, tensor, shape, dtype, layout in (
        ("kv_block_start_next", kv_block_start_next, (1, 1, 1, 1), u32, ttnn.ROW_MAJOR_LAYOUT),
        ("kv_read_indices", kv_read_indices, (1, 1, CACHE_WRITE_ROWS), u32, ttnn.ROW_MAJOR_LAYOUT),
        ("stage_keep", stage_keep, (1, 1, CACHE_WRITE_ROWS, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT),
        ("stage_a_select", stage_a_select, (1, 1, CACHE_WRITE_ROWS, CHUNK_ROWS), ttnn.bfloat16, ttnn.TILE_LAYOUT),
        ("stage_b_select", stage_b_select, (1, 1, CACHE_WRITE_ROWS, CHUNK_ROWS), ttnn.bfloat16, ttnn.TILE_LAYOUT),
        ("pool_select", pool_select, (1, 1, CHUNK_ROWS, RAW_WINDOW_TILE_ROWS), ttnn.bfloat16, ttnn.TILE_LAYOUT),
    ):
        if tensor is None:
            if single_row and name in ("kv_block_start_next", "stage_b_select"):
                continue
            raise RuntimeError(f"QSA verify input {name} is missing")
        _require_shape(tensor, shape, f"QSA verify input {name}")
        if tensor.dtype != dtype or tensor.layout != layout:
            raise RuntimeError(
                f"QSA verify input {name} must be {dtype} {layout} {list(shape)}, got {tensor_metadata(tensor)}"
            )
    return inputs


def emulate_qsa_verify_inputs(position: int, *, rows: int, allocated_compressed_blocks: int) -> dict[str, torch.Tensor]:
    """Torch reference of :func:`derive_qsa_verify_inputs`: row j of the chunk fields is the 1-row derivation at
    ``P + min(j, rows - 1)``; the staging selects and the pool select are the host constants at ``P``."""

    if isinstance(position, bool) or not isinstance(position, int) or not 0 <= position < MAX_CONTEXT:
        raise ValueError(f"QSA position must be an integer in [0, {MAX_CONTEXT}), got {position!r}")
    host = qsa_verify_constant_rows(rows, allocated_compressed_blocks)
    per_row = [
        emulate_qsa_position_inputs(
            position + min(row, rows - 1), allocated_compressed_blocks=allocated_compressed_blocks
        )
        for row in range(CHUNK_ROWS)
    ]
    remainder = position % CACHE_WRITE_ROWS
    block_start = position & KV_BLOCK_START_MASK
    lane = torch.arange(CHUNK_ROWS, dtype=torch.int64)
    return {
        "chunk": {
            "kv_block_start": per_row[0]["kv_block_start"],
            "block_index_i32": tuple(
                torch.tensor([position // COMPRESS_RATIO + block], dtype=torch.int32)
                for block in range(VERIFY_COMPLETED_BLOCKS)
            ),
            "indexer_neg_mask": torch.cat([row["indexer_neg_mask"] for row in per_row], dim=2),
            "row_keep_bits": torch.cat([row["row_keep_bits"] for row in per_row], dim=2),
            "row_fill": torch.cat([row["row_fill"] for row in per_row], dim=2),
            "topk_valid_length": torch.full(
                (1, 1, 1, 1), topk_bound_value(position + rows - 1, allocated_compressed_blocks), dtype=torch.int64
            ),
        },
        "kv_block_start_next": torch.full((1, 1, 1, 1), block_start + CACHE_WRITE_ROWS, dtype=torch.int64),
        "kv_read_indices": (lane + block_start).reshape(1, 1, CACHE_WRITE_ROWS),
        "stage_keep": (lane < remainder).to(torch.bfloat16).reshape(1, 1, CACHE_WRITE_ROWS, 1),
        "stage_a_select": (host["stage_a_lanes"] == remainder + STAGE_LANE_BIAS).to(torch.bfloat16),
        "stage_b_select": (host["stage_b_lanes"] == remainder + STAGE_LANE_BIAS).to(torch.bfloat16),
        "pool_select": host["pool_select_stack"][0, 0, position % COMPRESS_RATIO]
        .reshape(1, 1, CHUNK_ROWS, RAW_WINDOW_TILE_ROWS)
        .to(torch.bfloat16),
    }


@dataclass(frozen=True)
class Qwen38TTNNQSAVerifyState:
    """Per-layer verify-path state beside the generic state: ``raw_history`` ``[1,1,32,128]`` BF16 TILE holds
    at rows 0..2 the raw index keys of positions P - 3 .. P - 1 (rows 3..31 exactly zero); ``raw_rows`` holds
    the last pass's raw keys (row j = position P_prev + j) so the next pass can select the history committed
    by that pass.  Both have fixed addresses.  The KV staging of the generic state is not used: the verify
    path reads the resident rows of the current block straight out of the cache."""

    layer_index: int
    epoch: int
    raw_history: Any
    raw_rows: Any


@dataclass(frozen=True)
class Qwen38TTNNQSAChunkState:
    """Per-layer fixed-address sources of the prefill hand-off: the chunk's own ``[v|k]`` slab ``[1,1,rows,256]``
    (the open block's staging when the prompt ends inside it) and its raw index keys ``[1,1,rows,128]`` (the
    ring slots of an incomplete last block).  Written whole by every chunk, read by the eager fix-up (the
    32-row state's; a prompt ending inside a block always ends in a 32-row chunk)."""

    layer_index: int
    epoch: int
    rows: int
    kept_kv: Any
    kept_raw: Any


@dataclass(frozen=True)
class Qwen38TTNNQSAGenericState:
    """Fixed-address QSA state for the position-generic body.

    ``kv_staging`` is BF16 TILE (the pinned runtime rejects a preallocated
    output for ROW_MAJOR binary operands) and is untilized once per token for
    the ROW_MAJOR cache write.  ``raw_key_ring`` rows 4-31 are never written
    and stay exactly zero, so a scaled sum over all 32 rows is the block mean.
    ``compressed_index_cache`` has one tile more than the resident blocks: the
    indexer's fixed query window, never written.
    """

    layer_index: int
    epoch: int
    packed_kv_cache: Any
    compressed_index_cache: Any
    kv_staging: Any
    raw_key_ring: Any
    # PAGED (M4 W16b, qsa_paged): the two caches are the layer's shared pools (KV [1, 1, NB bs, KV_ROW_WIDTH], index
    # [NB, 1, bs / 4, 128]) addressed through the chain's page table; the release leaves the pools and the table.
    paged: Qwen38QSAPagedBinding | None = None


# ---------------------------------------------------------------------- paged generic state helpers (M4 W16b, qsa_paged)
# Module functions (not methods) so the composed bodies' unit tests can drive them with a plain owner object.


def _qsa_state_paged(state) -> bool:
    """A paged generic state (M4 W16b) or a paged lane state (M4 W14b); False for the flat states."""

    return isinstance(state, (Qwen38TTNNQSAGenericState, Qwen38TTNNQSALaneState)) and state.paged is not None


def _paged_kwargs(state) -> dict:
    """``page_table`` / ``page_size`` of the fused PAGED programs (empty when flat)."""

    if not _qsa_state_paged(state):
        return {}
    return {"page_table": state.paged.page_table.tensor, "page_size": state.paged.paging.page_size}


def _paged_table_kwargs(state) -> dict:
    """``paged_update_cache``'s ``page_table`` on the index pool (empty when flat): the op's batch-0 stick is the
    table's row 0, the request."""

    return {"page_table": state.paged.page_table.tensor} if _qsa_state_paged(state) else {}


def _paged_lane_table_rows(state):
    """``paged_update_cache``'s ``page_table`` for a B-lane write (``(None, None)`` when flat): the op takes user ``u``'s
    table row as row ``u`` of a ``[B, max_blocks]`` table (it checks the table's first dim against the input's B), so the
    lanes' ``[1, 1, 32, max_blocks]`` table is viewed as ``[32, max_blocks]`` (same pages) and cut to its first B rows.
    Returns ``(kwargs, temporary)``; the caller frees the temporary after the write."""

    if not _qsa_state_paged(state):
        return {}, None
    table = state.paged.page_table.tensor
    rows, width = int(table.shape[-2]), int(table.shape[-1])
    flat = ttnn.experimental.view(table, (rows, width))  # same pages
    if state.lanes == rows:
        return {"page_table": flat}, None
    cut = ttnn.slice(flat, (0, 0), (state.lanes, width), memory_config=ttnn.DRAM_MEMORY_CONFIG)
    return {"page_table": cut}, cut


def _paged_indexer_kwargs(state, allocated_compressed_blocks: int) -> dict:
    """``indexer_score_dsa``'s keywords on the index pool: the logical k is the flat cache's ``blocks + 32`` rows of the
    request in table row 0 (the window tile on entries that are always 0, read as zero keys)."""

    if not _qsa_state_paged(state):
        return {}
    return {
        "page_table": state.paged.page_table.tensor,
        "paged_block_rows": state.paged.paging.index_block_rows,
        "paged_user_rows": allocated_compressed_blocks + ttnn.TILE_SIZE,
        "paged_wide": False,
        "cache_batch_idx": 0,
    }


def _paged_lane_indexer_kwargs(state, allocated_compressed_blocks: int, lane: int) -> dict:
    """The per-lane indexer call's paged keywords (M4 W14b): lane ``lane``'s row of the lanes' table (empty when flat)."""

    kwargs = _paged_indexer_kwargs(state, allocated_compressed_blocks)
    if kwargs:
        kwargs["cache_batch_idx"] = lane
    return kwargs


def _paged_selection_ids(owner, sparse_indices, state):
    """The composed chains' selection rows (logical token ids) as pool rows through table row 0, sentinels kept; the
    flat state's rows are returned as they are (``owner`` = the QSA module: its sentinel pad tags the result)."""

    if not _qsa_state_paged(state):
        return sparse_indices
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_pages

    physical = qsa_pages.paged_rows_composed(sparse_indices, state.paged.page_table.tensor, state.paged.paging.page_size)
    _require_shape(physical, tuple(_shape(sparse_indices)), "paged QSA sparse indices")
    _deallocate(sparse_indices)
    _retag_tensor(physical, reference=owner.sentinel_pad, shard_dim=None)
    return physical



@dataclass(frozen=True)
class Qwen38TTNNQSALaneState:
    """Fixed-address QSA state of B decode lanes (the layout of the batched-lanes section).

    ``packed_kv_cache`` ``[1,1,B*C,512]`` BF16 ROW_MAJOR (lane u at rows ``[uC, (u+1)C)``);
    ``compressed_index_cache`` ``[B,1,blocks+32,128]`` BF16 TILE (user u = lane u, the last tile of every user
    the never-written indexer window) and ``compressed_index_cache_flat``, the same buffer viewed
    ``[1,1,B*(blocks+32),128]`` for the wide indexer (a view: released with the cache, never alone);
    ``kv_staging`` ``[1,B,32,512]`` and ``raw_key_ring`` ``[1,B,32,128]`` BF16 TILE, lane u's slot tiles.
    """

    layer_index: int
    epoch: int
    lanes: int
    packed_kv_cache: Any
    compressed_index_cache: Any
    compressed_index_cache_flat: Any
    kv_staging: Any
    raw_key_ring: Any
    # Scratch rows past the last lane's region ([B*C, B*C + kv_scratch_rows)): the MTP lanes verify redirects an
    # inactive lane's two KV block writes there, so no write of a parked lane can land in another lane's region.
    kv_scratch_rows: int = 0
    # PAGED (M4 W14b, qsa_paged): the two caches are the layer's shared pools (the B=1 chain's), addressed through the
    # lanes' own page table (row u = lane u, lane-local logical rows: no lane offset; an inactive lane's row is the
    # null block); ``compressed_index_cache_flat`` is None (the per-lane indexer only).  The release leaves the pools.
    paged: Qwen38QSAPagedBinding | None = None


# --------------------------------------------------------------------------- lane verify (B lanes x R rows, one tile)
# B lanes each verify R = k + 1 positions in one lane-major 32-row tile (row u*R + j = lane u's row j). The dense stages
# are the chunk path's row-independent 32-row forms; the per-lane cache writes take lane u's rows out of the tile with
# exact 0/1 selects, at lane u's flat-cache rows (an inactive lane's writes go to the scratch rows past the last lane).
# The wide indexer scores the tile against the flat compressed cache once; row r's window is lane_of(r)'s.


def qsa_lane_verify_constant_rows(lanes: int, rows: int, allocated_context: int) -> dict[str, torch.Tensor]:
    """Host images of the lane verify constants (UINT32 rows as int64, the bf16 select tiles as float).

    Row maps ``lane_of_row`` (``r // R``), ``draft_of_row`` (``r % R``; pad rows take lane 0's last real row),
    ``block_lane_of_row`` / ``block_offset_row`` (pooled row ``2u + i`` -> lane u, ``4i``) and ``scratch_row``
    (``B*C``); index templates offset by ``C * lane_of(r)``; and the exact 0/1 tiles ``expand_select``,
    ``lane_indicator_rows``, ``pick_pooled`` and ``pick_users``.
    """

    lanes = require_lane_count(lanes, label="QSA lane verify lanes")
    if not 1 <= rows <= VERIFY_MAX_ROWS or lanes * rows > CHUNK_ROWS:
        raise ValueError(
            f"QSA lane verify admits 1..{VERIFY_MAX_ROWS} rows per lane and B x R <= {CHUNK_ROWS}, got {lanes} x {rows}"
        )
    capacity = validate_qsa_cache_capacity(allocated_context)
    real = lanes * rows
    lane_of = [row // rows if row < real else 0 for row in range(CHUNK_ROWS)]
    draft_of = [row % rows if row < real else rows - 1 for row in range(CHUNK_ROWS)]
    block_lane_of = [row // 2 if row < 2 * lanes else 0 for row in range(CHUNK_ROWS)]
    block_offset = [COMPRESS_RATIO * (row % 2) if row < 2 * lanes else 0 for row in range(CHUNK_ROWS)]
    offsets = torch.tensor([capacity * lane for lane in lane_of], dtype=torch.int64).reshape(1, 1, CHUNK_ROWS, 1)
    expand = torch.zeros(lanes * CHUNK_ROWS, CHUNK_ROWS)
    indicator = torch.zeros(lanes, CHUNK_ROWS, CHUNK_ROWS)
    pick_pooled = torch.zeros(CHUNK_ROWS, lanes * CHUNK_ROWS)
    pick_users = torch.zeros(VERIFY_COMPLETED_BLOCKS, lanes, CHUNK_ROWS, CHUNK_ROWS)
    for lane in range(lanes):
        for row in range(rows):
            expand[lane * CHUNK_ROWS + row, lane * rows + row] = 1.0
            indicator[lane, :, lane * rows + row] = 1.0
        for block in range(VERIFY_COMPLETED_BLOCKS):
            pick_pooled[2 * lane + block, lane * CHUNK_ROWS + block] = 1.0
            pick_users[block, lane, 0, 2 * lane + block] = 1.0
    row = lambda values: torch.tensor(values, dtype=torch.int64).reshape(1, 1, 1, CHUNK_ROWS)  # noqa: E731
    return {
        "lane_of_row": row(lane_of),
        "draft_of_row": row(draft_of),
        "block_lane_of_row": row(block_lane_of),
        "block_offset_row": row(block_offset),
        "scratch_row": torch.full((1, 1, 1, CHUNK_ROWS), lanes * capacity, dtype=torch.int64),
        "arange_per_lane": torch.arange(CACHE_WRITE_ROWS, dtype=torch.int64).repeat(lanes).reshape(1, 1, 1, -1),
        "block_offsets_lanes": qsa_row_constants()["block_offsets"].reshape(1, 1, 1, TOKEN_BUDGET) + offsets,
        "arange_slots_rows": torch.arange(SPARSE_INDEX_CAPACITY, dtype=torch.int64).reshape(1, 1, 1, -1) + offsets,
        "expand_select": expand,
        "lane_indicator_rows": indicator,
        "pick_pooled": pick_pooled,
        "pick_users": pick_users,
    }


@dataclass(frozen=True)
class Qwen38TTNNQSALaneVerifyConstants:
    """Replicated constants of the lane verify for one ``(lanes, rows, allocated_context)`` (see
    :func:`qsa_lane_verify_constant_rows`); ``lanes_of_rows`` is the host tuple the wide indexer's row windows take.
    UINT32 ROW_MAJOR rows and templates; BF16 TILE selects; ``block_offsets_lanes`` is named as the plain lanes'
    template so :meth:`Qwen38TTNNQSA._materialize_rows_lanes` reads it unchanged (per row here, per lane there)."""

    lanes: int
    rows: int
    allocated_context: int
    lanes_of_rows: tuple[int, ...]
    lane_of_row: Any
    draft_of_row: Any
    block_lane_of_row: Any
    block_offset_row: Any
    scratch_row: Any
    arange_per_lane: Any
    block_offsets_lanes: Any
    arange_slots_rows: Any
    expand_select: Any
    lane_indicator_rows: Any
    pick_pooled: Any
    pick_users: tuple[Any, Any]
    select_compute_config: Any

    @classmethod
    def build(
        cls, mesh_device, mesh_contract: Qwen38MeshContract, *, lanes: int, rows: int, allocated_context: int
    ) -> "Qwen38TTNNQSALaneVerifyConstants":
        mesh_contract.validate_mesh(mesh_device)
        host = qsa_lane_verify_constant_rows(lanes, rows, allocated_context)
        uploaded: list[Any] = []

        def upload_uint32(name: str):
            tensor = _upload_uint32(mesh_device, mesh_contract, host[name], layout=ttnn.ROW_MAJOR_LAYOUT)
            uploaded.append(tensor)
            return tensor

        def upload_bf16(values: torch.Tensor, label: str):
            tensor = ttnn.from_torch(
                values.to(torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
            )
            uploaded.append(tensor)
            _require_shape(tensor, tuple(values.shape), label)
            mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)
            return tensor

        try:
            return cls(
                lanes=lanes,
                rows=rows,
                allocated_context=validate_qsa_cache_capacity(allocated_context),
                lanes_of_rows=tuple(int(value) for value in host["lane_of_row"].reshape(-1).tolist()),
                lane_of_row=upload_uint32("lane_of_row"),
                draft_of_row=upload_uint32("draft_of_row"),
                block_lane_of_row=upload_uint32("block_lane_of_row"),
                block_offset_row=upload_uint32("block_offset_row"),
                scratch_row=upload_uint32("scratch_row"),
                arange_per_lane=upload_uint32("arange_per_lane"),
                block_offsets_lanes=upload_uint32("block_offsets_lanes"),
                arange_slots_rows=upload_uint32("arange_slots_rows"),
                expand_select=upload_bf16(
                    host["expand_select"].reshape(1, 1, lanes * CHUNK_ROWS, CHUNK_ROWS), "QSA lane verify expand"
                ),
                lane_indicator_rows=upload_bf16(
                    host["lane_indicator_rows"].reshape(1, lanes, CHUNK_ROWS, CHUNK_ROWS), "QSA lane row indicator"
                ),
                pick_pooled=upload_bf16(
                    host["pick_pooled"].reshape(1, 1, CHUNK_ROWS, lanes * CHUNK_ROWS), "QSA lane pooled pick"
                ),
                pick_users=tuple(
                    upload_bf16(
                        host["pick_users"][block].reshape(1, lanes, CHUNK_ROWS, CHUNK_ROWS),
                        f"QSA lane users pick {block}",
                    )
                    for block in range(VERIFY_COMPLETED_BLOCKS)
                ),
                select_compute_config=ttnn.WormholeComputeKernelConfig(
                    math_fidelity=ttnn.MathFidelity.HiFi4,
                    math_approx_mode=False,
                    fp32_dest_acc_en=True,
                    packer_l1_acc=False,
                ),
            )
        except BaseException:
            _deallocate(*uploaded)
            raise

    def deallocate(self) -> None:
        _deallocate(
            self.lane_of_row,
            self.draft_of_row,
            self.block_lane_of_row,
            self.block_offset_row,
            self.scratch_row,
            self.arange_per_lane,
            self.block_offsets_lanes,
            self.arange_slots_rows,
            self.expand_select,
            self.lane_indicator_rows,
            self.pick_pooled,
            *self.pick_users,
        )


@dataclass(frozen=True)
class Qwen38TTNNQSALaneVerifyInputs:
    """Per-pass device tensors of the lane verify, derived from the lane position row (lane u = P_u), the active
    mask and the lane-major row positions (row r = P_{lane_of(r)} + draft_of(r)); shared by every QSA layer.

    The per-row fields are the chunk derivation's forms (tail ids carrying lane_of(r)'s offset). The per-lane fields
    are the two block indices, the current / next block row starts (redirected to the scratch rows when inactive), the
    current block's read rows, and the staging keep / select and pool select tiles.
    """

    lanes: int
    indexer_neg_mask: Any
    row_keep_bits: Any
    row_fill: Any
    block_index_i32: tuple[Any, Any]
    kv_row_start_lanes: tuple[Any, ...]
    kv_row_start_next_lanes: tuple[Any, ...]  # () in the single-row form
    kv_read_indices: Any
    kv_read_row: Any
    stage_keep: Any
    stage_a_select: Any
    stage_b_select: Any  # None in the single-row form
    pool_select: Any
    single_row: bool = False
    # The block top-k's device search bound: topk_bound_value of the largest row position, one bound for
    # every row of the pass; None searches the whole row.
    topk_valid_length: Any = None

    def deallocate(self) -> None:
        _deallocate(
            self.topk_valid_length,
            self.indexer_neg_mask,
            self.row_keep_bits,
            self.row_fill,
            *self.block_index_i32,
            *self.kv_row_start_lanes,
            *self.kv_row_start_next_lanes,
            self.kv_read_row,
            self.stage_keep,
            self.stage_a_select,
            self.stage_b_select,
            self.pool_select,
        )  # ``_deallocate`` skips None (the single-row form's next-block select)


def derive_qsa_lane_verify_inputs(
    position_row,
    active_row,
    inactive_row,
    row_positions,
    constants: Qwen38TTNNQSAPositionConstants,
    chunk: Qwen38TTNNQSAChunkConstants,
    verify: Qwen38TTNNQSAVerifyConstants,
    lanes: Qwen38TTNNQSALaneConstants,
    lane_verify: Qwen38TTNNQSALaneVerifyConstants,
    *,
    single_row: bool = False,
) -> Qwen38TTNNQSALaneVerifyInputs:
    """The lane verify's per-pass inputs from the UINT32 ROW_MAJOR ``[1,1,1,32]`` rows ``position_row``,
    ``active_row`` / ``inactive_row`` and ``row_positions``: exact UINT32 ops and 0/1 selects, no host readback.
    ``single_row`` (the draft rows) leaves out the next KV block and the second compressed block, which a lane's one
    row never reaches."""

    for name, tensor in (
        ("position row", position_row),
        ("active row", active_row),
        ("inactive row", inactive_row),
        ("row positions", row_positions),
    ):
        _require_shape(tensor, POSITION_INDEX_ROW_SHAPE, f"QSA lane verify {name}")
        if tensor.dtype != ttnn.uint32 or tensor.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"QSA lane verify {name} must be UINT32 ROW_MAJOR, got {tensor_metadata(tensor)}")
    if verify.rows != lane_verify.rows or lanes.lanes != lane_verify.lanes:
        raise ValueError(
            f"QSA lane verify constants are {lane_verify.lanes} x {lane_verify.rows}, the verify constants have "
            f"{verify.rows} rows and the lane constants {lanes.lanes} lanes"
        )
    if chunk.rows != CHUNK_ROWS or chunk.allocated_compressed_blocks != constants.allocated_compressed_blocks:
        raise ValueError("QSA lane verify needs the 32-row chunk constants of the position constants' blocks")
    if lanes.allocated_context != lane_verify.allocated_context:
        raise ValueError("QSA lane and lane verify constants were built for different contexts")
    dram = ttnn.DRAM_MEMORY_CONFIG
    u32 = ttnn.uint32
    count, blocks = lanes.lanes, chunk.allocated_compressed_blocks
    allocated: list[Any] = []

    def keep(tensor):
        allocated.append(tensor)
        return tensor

    try:
        # Per lane: the flat-cache rows of the current block (redirected to the scratch rows when inactive), the
        # next block, the current block's row lookup and the two compressed block indices.
        kv_block_start = ttnn.bitwise_and(position_row, constants.high27_mask, memory_config=dram)
        own_rows = ttnn.add(kv_block_start, lanes.kv_offsets_row, memory_config=dram)
        active_rows = ttnn.multiply(own_rows, active_row, memory_config=dram)
        scratch_rows = ttnn.multiply(lane_verify.scratch_row, inactive_row, memory_config=dram)
        row_start = ttnn.add(active_rows, scratch_rows, memory_config=dram)
        row_start_next = ttnn.add(row_start, CACHE_WRITE_ROWS, memory_config=dram)
        kv_row_start_lanes = tuple(
            keep(ttnn.slice(row_start, (0, 0, 0, lane), (1, 1, 1, lane + 1), memory_config=dram))
            for lane in range(count)
        )
        kv_row_start_next_lanes = tuple(
            keep(ttnn.slice(row_start_next, (0, 0, 0, lane), (1, 1, 1, lane + 1), memory_config=dram))
            for lane in (() if single_row else range(count))
        )
        starts = ttnn.slice(row_start, (0, 0, 0, 0), (1, 1, 1, count), memory_config=dram)
        repeated = ttnn.repeat_interleave(starts, repeats=CACHE_WRITE_ROWS, dim=3, memory_config=dram)
        kv_read_row = keep(ttnn.add(repeated, lane_verify.arange_per_lane, memory_config=dram))
        kv_read_indices = ttnn.reshape(kv_read_row, (1, 1, count * CACHE_WRITE_ROWS))
        block_index = ttnn.bitwise_right_shift(position_row, 2, memory_config=dram)
        block_next = ttnn.add(block_index, 1, memory_config=dram)
        block_index_i32 = []
        for source in (block_index,) if single_row else (block_index, block_next):
            first = ttnn.slice(source, (0, 0, 0, 0), (1, 1, 1, count), memory_config=dram)
            block_index_i32.append(keep(ttnn.reshape(ttnn.typecast(first, ttnn.int32, memory_config=dram), (count,))))
            _deallocate(first)
        _deallocate(kv_block_start, own_rows, active_rows, scratch_rows, row_start_next, starts, repeated, block_next)

        # Per lane one-hots over the 32 rows (the lane derive's form): column u of ``arange32_tile op remainder`` kept
        # by the lane indicator, then the row sum; the pool one-hot goes on as the matmul row of the stack.
        def lane_columns(remainder_row, compare):
            remainder_tiled = ttnn.to_layout(remainder_row, ttnn.TILE_LAYOUT, memory_config=dram)
            bits = compare(lanes.arange32_tile, remainder_tiled, dtype=u32, memory_config=dram)
            hit = ttnn.typecast(bits, ttnn.bfloat16, memory_config=dram)
            per_lane = ttnn.multiply(lanes.lane_indicator, hit, memory_config=dram)
            column = ttnn.sum(per_lane, dim=3, keepdim=True, memory_config=dram)
            _deallocate(remainder_tiled, bits, hit, per_lane)
            return column

        remainder32 = ttnn.bitwise_and(position_row, KV_ROW_MASK, memory_config=dram)
        stage_keep = keep(lane_columns(remainder32, ttnn.lt))
        remainder4 = ttnn.bitwise_and(position_row, COMPRESS_RATIO - 1, memory_config=dram)
        pool_column = lane_columns(remainder4, ttnn.eq)
        pool_onehot = ttnn.transpose(pool_column, 2, 3, memory_config=dram)
        _require_shape(pool_onehot, (1, count, 1, CHUNK_ROWS), "QSA lane verify pool one-hot row")
        select_flat = ttnn.matmul(
            pool_onehot,
            verify.pool_select_stack,
            memory_config=dram,
            compute_kernel_config=verify.select_compute_config,
        )
        _require_shape(select_flat, (1, count, 1, CHUNK_ROWS * RAW_WINDOW_TILE_ROWS), "QSA lane verify pool select row")
        pool_select = keep(ttnn.reshape(select_flat, (1, count, CHUNK_ROWS, RAW_WINDOW_TILE_ROWS)))
        _deallocate(remainder32, remainder4, pool_column, pool_onehot, select_flat)

        # Per row: the staging row ``P_row[r] % 32`` in lane_of(r)'s current block (``P_row[r] & ~31 == P_u & ~31``)
        # or next block, kept on lane_of(r)'s batch by the row indicator.
        row_mod = ttnn.bitwise_and(row_positions, KV_ROW_MASK, memory_config=dram)
        row_mod_tiled = ttnn.to_layout(row_mod, ttnn.TILE_LAYOUT, memory_config=dram)
        hit_bits = ttnn.eq(lanes.arange32_tile, row_mod_tiled, dtype=u32, memory_config=dram)
        hit_rows = ttnn.typecast(hit_bits, ttnn.bfloat16, memory_config=dram)
        row_block = ttnn.bitwise_and(row_positions, constants.high27_mask, memory_config=dram)
        base_block_lanes = ttnn.bitwise_and(position_row, constants.high27_mask, memory_config=dram)
        base_block = ttnn.gather(base_block_lanes, 3, lane_verify.lane_of_row, memory_config=dram)
        current_bits = ttnn.eq(row_block, base_block, dtype=u32, memory_config=dram)
        current_tiled = ttnn.to_layout(current_bits, ttnn.TILE_LAYOUT, memory_config=dram)
        current = ttnn.typecast(current_tiled, ttnn.bfloat16, memory_config=dram)
        following = ttnn.rsub(current, 1.0, memory_config=dram)
        hit_current = ttnn.multiply(hit_rows, current, memory_config=dram)
        hit_next = ttnn.multiply(hit_rows, following, memory_config=dram)
        stage_a_select = keep(ttnn.multiply(hit_current, lane_verify.lane_indicator_rows, memory_config=dram))
        stage_b_select = (
            None if single_row else keep(ttnn.multiply(hit_next, lane_verify.lane_indicator_rows, memory_config=dram))
        )
        _deallocate(
            row_mod,
            row_mod_tiled,
            hit_bits,
            hit_rows,
            row_block,
            base_block_lanes,
            base_block,
            current_bits,
            current_tiled,
            current,
            following,
            hit_current,
            hit_next,
        )

        # Per row: the indexer mask and the sparse row at P_row[r], the tail ids from lane_of(r)'s offset arange (the
        # lane derive's column form on the row positions).
        lane_column = ttnn.reshape(row_positions, (1, 1, MAX_LANES, 1))
        context_blocks = ttnn.repeat(lane_column, (1, 1, 1, blocks), memory_config=dram)
        positions = ttnn.repeat(lane_column, (1, 1, 1, SPARSE_INDEX_CAPACITY), memory_config=dram)
        context_blocks_plus = ttnn.add(context_blocks, 1, memory_config=dram)
        complete_blocks_rows = ttnn.bitwise_right_shift(context_blocks_plus, 2, memory_config=dram)
        valid_bits = ttnn.lt(chunk.arange_blocks_rows, complete_blocks_rows, dtype=u32, memory_config=dram)
        valid = ttnn.typecast(valid_bits, ttnn.bfloat16, memory_config=dram)
        invalid = ttnn.rsub(valid, 1.0, memory_config=dram)
        indexer_neg_mask = keep(ttnn.multiply(invalid, INDEXER_MASK_VALUE, memory_config=dram))
        _deallocate(context_blocks, context_blocks_plus, complete_blocks_rows, valid_bits, valid, invalid)
        topk_valid_length = keep(topk_search_bound_row(row_positions, blocks=blocks))
        context_length = ttnn.add(positions, 1, memory_config=dram)
        complete_blocks = ttnn.bitwise_right_shift(context_length, 2, memory_config=dram)
        selected_blocks = ttnn.minimum(complete_blocks, BLOCK_TOPK, memory_config=dram)
        lo = ttnn.bitwise_left_shift(selected_blocks, 2, memory_config=dram)
        tail_count = ttnn.bitwise_and(context_length, COMPRESS_RATIO - 1, memory_config=dram)
        hi = ttnn.add(lo, tail_count, memory_config=dram)
        before_lo = ttnn.lt(chunk.arange_slots_rows, lo, dtype=u32, memory_config=dram)
        row_keep_bits = keep(ttnn.multiply(before_lo, chunk.all_ones_rows, memory_config=dram))
        skipped_blocks = ttnn.subtract(complete_blocks, selected_blocks, memory_config=dram)
        tail_shift = ttnn.bitwise_left_shift(skipped_blocks, 2, memory_config=dram)
        tail_ids = ttnn.add(lane_verify.arange_slots_rows, tail_shift, memory_config=dram)
        from_lo = ttnn.ge(chunk.arange_slots_rows, lo, dtype=u32, memory_config=dram)
        before_hi = ttnn.lt(chunk.arange_slots_rows, hi, dtype=u32, memory_config=dram)
        tail_bits = ttnn.multiply(from_lo, before_hi, memory_config=dram)
        row_tail_fill = ttnn.multiply(tail_ids, tail_bits, memory_config=dram)
        from_hi = ttnn.ge(chunk.arange_slots_rows, hi, dtype=u32, memory_config=dram)
        row_sentinel_bits = ttnn.multiply(from_hi, chunk.all_ones_rows, memory_config=dram)
        row_fill = keep(ttnn.bitwise_or(row_tail_fill, row_sentinel_bits, memory_config=dram))
        _deallocate(
            positions,
            context_length,
            complete_blocks,
            selected_blocks,
            lo,
            tail_count,
            hi,
            before_lo,
            skipped_blocks,
            tail_shift,
            tail_ids,
            from_lo,
            before_hi,
            tail_bits,
            row_tail_fill,
            from_hi,
            row_sentinel_bits,
        )
    except BaseException:
        _deallocate(*allocated)
        raise
    inputs = Qwen38TTNNQSALaneVerifyInputs(
        lanes=count,
        indexer_neg_mask=indexer_neg_mask,
        row_keep_bits=row_keep_bits,
        row_fill=row_fill,
        block_index_i32=tuple(block_index_i32),
        kv_row_start_lanes=kv_row_start_lanes,
        kv_row_start_next_lanes=kv_row_start_next_lanes,
        kv_read_indices=kv_read_indices,
        kv_read_row=kv_read_row,
        stage_keep=stage_keep,
        stage_a_select=stage_a_select,
        stage_b_select=stage_b_select,
        pool_select=pool_select,
        single_row=single_row,
        topk_valid_length=topk_valid_length,
    )
    for name, tensor, shape, dtype, layout in (
        ("topk_valid_length", topk_valid_length, (1, 1, 1, 1), u32, ttnn.ROW_MAJOR_LAYOUT),
        ("indexer_neg_mask", indexer_neg_mask, (1, 1, MAX_LANES, blocks), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
        ("row_keep_bits", row_keep_bits, (1, 1, MAX_LANES, SPARSE_INDEX_CAPACITY), u32, ttnn.ROW_MAJOR_LAYOUT),
        ("row_fill", row_fill, (1, 1, MAX_LANES, SPARSE_INDEX_CAPACITY), u32, ttnn.ROW_MAJOR_LAYOUT),
        *(
            (f"block_index_i32[{i}]", t, (count,), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
            for i, t in enumerate(block_index_i32)
        ),
        *(
            (f"kv_row_start_lanes[{i}]", t, (1, 1, 1, 1), u32, ttnn.ROW_MAJOR_LAYOUT)
            for i, t in enumerate(kv_row_start_lanes)
        ),
        ("kv_read_indices", kv_read_indices, (1, 1, count * CACHE_WRITE_ROWS), u32, ttnn.ROW_MAJOR_LAYOUT),
        ("stage_keep", stage_keep, (1, count, CACHE_WRITE_ROWS, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT),
        ("stage_a_select", stage_a_select, (1, count, CACHE_WRITE_ROWS, CHUNK_ROWS), ttnn.bfloat16, ttnn.TILE_LAYOUT),
        *(
            ()
            if single_row
            else (
                (
                    "stage_b_select",
                    stage_b_select,
                    (1, count, CACHE_WRITE_ROWS, CHUNK_ROWS),
                    ttnn.bfloat16,
                    ttnn.TILE_LAYOUT,
                ),
            )
        ),
        ("pool_select", pool_select, (1, count, CHUNK_ROWS, RAW_WINDOW_TILE_ROWS), ttnn.bfloat16, ttnn.TILE_LAYOUT),
    ):
        _require_shape(tensor, shape, f"QSA lane verify input {name}")
        if tensor.dtype != dtype or tensor.layout != layout:
            raise RuntimeError(
                f"QSA lane verify input {name} must be {dtype} {layout} {list(shape)}, got {tensor_metadata(tensor)}"
            )
    return inputs


def emulate_qsa_lane_verify_inputs(
    positions: Sequence[int],
    active: Sequence[int],
    *,
    lanes: int,
    rows: int,
    allocated_compressed_blocks: int,
    single_row: bool = False,
) -> dict[str, torch.Tensor]:
    """Torch reference of :func:`derive_qsa_lane_verify_inputs` (the tensor fields' names): row r's chunk fields
    are the 1-row derivation at ``P_{lane_of(r)} + draft_of(r)`` with lane_of(r)'s KV offset on its tail ids; the
    per-lane fields are the host constants at ``P_u``; an inactive lane's KV rows are the scratch rows."""

    if len(positions) != lanes or len(active) != lanes:
        raise ValueError(f"lane verify emulation needs {lanes} positions and active flags")
    capacity = allocated_compressed_blocks * COMPRESS_RATIO
    host = qsa_lane_verify_constant_rows(lanes, rows, capacity)
    verify_host = qsa_verify_constant_rows(rows, allocated_compressed_blocks)
    lane_of = host["lane_of_row"].reshape(-1).tolist()
    draft_of = host["draft_of_row"].reshape(-1).tolist()
    row_positions = [positions[lane_of[row]] + draft_of[row] for row in range(CHUNK_ROWS)]
    per_row = [
        emulate_qsa_position_inputs(position, allocated_compressed_blocks=allocated_compressed_blocks)
        for position in row_positions
    ]
    offsets = [capacity * lane for lane in lane_of]
    row_fill = torch.cat([row["row_fill"] for row in per_row], dim=2)
    row_keep_bits = torch.cat([row["row_keep_bits"] for row in per_row], dim=2)
    sentinel = row_fill == ALL_ONES_U32
    tail = (row_keep_bits == 0) & ~sentinel
    row_fill = torch.where(
        tail, row_fill + torch.tensor(offsets, dtype=torch.int64).reshape(1, 1, CHUNK_ROWS, 1), row_fill
    )
    lane_index = torch.arange(CHUNK_ROWS, dtype=torch.int64)
    stage_keep = torch.zeros(1, lanes, CHUNK_ROWS, 1)
    stage_a = torch.zeros(1, lanes, CHUNK_ROWS, CHUNK_ROWS)
    stage_b = torch.zeros(1, lanes, CHUNK_ROWS, CHUNK_ROWS)
    pool_select = torch.zeros(1, lanes, CHUNK_ROWS, RAW_WINDOW_TILE_ROWS)
    kv_row_start, kv_row_start_next = [], []
    for lane in range(lanes):
        position = positions[lane]
        stage_keep[0, lane, :, 0] = (lane_index < position % CACHE_WRITE_ROWS).float()
        for column in range(lanes * rows):
            if lane_of[column] != lane:
                continue
            row_position = row_positions[column]
            same_block = (row_position & KV_BLOCK_START_MASK) == (position & KV_BLOCK_START_MASK)
            target = stage_a if same_block else stage_b
            target[0, lane, row_position % CACHE_WRITE_ROWS, column] = 1.0
        pool_select[0, lane] = verify_host["pool_select_stack"][0, 0, position % COMPRESS_RATIO].reshape(
            CHUNK_ROWS, RAW_WINDOW_TILE_ROWS
        )
        start = lane * capacity + (position & KV_BLOCK_START_MASK) if active[lane] else lanes * capacity
        kv_row_start.append(start)
        kv_row_start_next.append(start + CACHE_WRITE_ROWS)
    return {
        "row_positions": torch.tensor(row_positions, dtype=torch.int64).reshape(1, 1, 1, CHUNK_ROWS),
        "indexer_neg_mask": torch.cat([row["indexer_neg_mask"] for row in per_row], dim=2),
        "row_keep_bits": row_keep_bits,
        "row_fill": row_fill,
        "block_index_i32": tuple(
            torch.tensor([position // COMPRESS_RATIO + block for position in positions], dtype=torch.int32)
            for block in range(1 if single_row else VERIFY_COMPLETED_BLOCKS)
        ),
        "kv_row_start_lanes": torch.tensor(kv_row_start, dtype=torch.int64),
        "kv_row_start_next_lanes": torch.tensor([] if single_row else kv_row_start_next, dtype=torch.int64),
        "kv_read_indices": torch.cat(
            [torch.arange(CACHE_WRITE_ROWS, dtype=torch.int64) + start for start in kv_row_start]
        ).reshape(1, 1, lanes * CACHE_WRITE_ROWS),
        "stage_keep": stage_keep.to(torch.bfloat16),
        "stage_a_select": stage_a.to(torch.bfloat16),
        "stage_b_select": None if single_row else stage_b.to(torch.bfloat16),
        "pool_select": pool_select.to(torch.bfloat16),
        "topk_valid_length": torch.full(
            (1, 1, 1, 1), topk_bound_value(max(row_positions), allocated_compressed_blocks), dtype=torch.int64
        ),
    }


def _lane_score_rows_of_composed(local_scores, lanes_of_rows, lanes: int, cache_rows: int, blocks: int):
    """Row r of the wide indexer's scores ``[1,1,32,B*cache_rows]`` windowed to lane ``lanes_of_rows[r]``'s columns:
    the chain form (one slice per row and their concat) that ttnn/fused/qsa_block.lane_score_rows_of replaces."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    windows = [
        ttnn.slice(
            local_scores,
            (0, 0, row, lane * cache_rows),
            (1, 1, row + 1, lane * cache_rows + blocks),
            memory_config=dram,
        )
        for row, lane in enumerate(lanes_of_rows)
    ]
    if len(windows) == 1:
        return windows[0]  # ttnn.concat of one tensor returns it: freeing the window would free the result
    stacked = ttnn.concat(windows, dim=2, memory_config=dram)
    _deallocate(*windows)
    return stacked


@dataclass(frozen=True)
class Qwen38TTNNQSALaneVerifyState:
    """Per-layer lane verify state beside the lane state: ``raw_history`` ``[1,B,32,128]`` BF16 TILE holds at rows
    0..2 of lane u the raw index keys of positions ``P_u - 3 .. P_u - 1`` (rows 3..31 exactly zero); ``raw_rows``
    ``[1,1,B*32,128]`` the last pass's raw keys per lane (the expand select's landing: lane u's row j at ``u*32 + j``),
    read as ``[1,B,32,128]`` by the commit's history select.  Fixed addresses."""

    layer_index: int
    epoch: int
    lanes: int
    raw_history: Any
    raw_rows: Any


class Qwen38TTNNQSA:
    """One exact global-B1 QSA decode layer on an admitted 1 x TP_SIZE mesh."""

    max_context = MAX_CONTEXT
    allocated_context = MAX_CONTEXT
    allocated_compressed_blocks = MAX_COMPRESSED_BLOCKS
    # The ttnn/fused/qsa_block programs (defaults; QWEN38_FUSED_OFF=<names> restores the chains), resolved at
    # construction and kept through trace capture (qsa_index_tail, qsa_main_tail (implies qsa_post_attention),
    # qsa_widen_partial, qsa_selection_row).
    _index_tail_fused = None
    _main_tail_fused = None
    _post_attention_fused = None
    _widen_partial_fused = None
    _selection_row_fused = None
    _score_merge_fused = None
    # the TP2 prefill slab's score blocks (ttnn/fused/qsa_slab.score_merge_slab, qsa_slab_score): both head pairs scored
    # on each device off the all-gathered index query, then one pair-add + mask program per score block (W39)
    _slab_score_fused = None
    _slab_score_block_fused = None
    _post_attention_rows = None  # qsa_rows program 5: the tile's post-attention glue as one 48-core program
    _index_tail_rows = None  # qsa_rows program 6 (D40 C): the verify tile's index tail as one program
    _prefill_gate = None  # T9 qsa_prefill.gate_rows: the slab's output gate from the qg rows (TP2)
    _prefill_qk_tail = None  # T9 qsa_prefill.qk_tail_rows: the slab's query / key tails (TP2)
    # its admission predicate, bound with the handle (the fused module is a local import of __init__)
    _post_attention_rows_admits = None
    _rows_fused = None  # ttnn/fused/qsa_rows: the verify-form glue on the 32-row tile (qsa_rows, a default)
    # the lanes' score-row windows: the chain here, ttnn/fused/qsa_block.lane_score_rows_of with qsa_score_merge
    _lane_score_rows_of = staticmethod(_lane_score_rows_of_composed)
    # The prefill slab's dense linears (ttnn/prefill_dense): the query-gate / K / V / output projections; the index
    # projections and every decode linear never read it.
    prefill_dense: Qwen38TTNNPrefillDense | None = None

    def __init__(
        self,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        weights: Qwen38TTNNQSAWeights,
        *,
        layer_index: int,
        rms_norm_eps: float = 1e-6,
        max_context: int = MAX_CONTEXT,
        allocated_context: int = MAX_CONTEXT,
        collective_topology=None,
        regime_split: bool | None = None,
        decode_dram_workers_per_bank: int = 1,
        prefill_dense: Qwen38TTNNPrefillDense | None = None,
    ) -> None:
        mesh_contract.validate_mesh(mesh_device)
        weights.validate(mesh_contract)
        self.prefill_dense = Qwen38TTNNPrefillDense.resolve(prefill_dense, mesh_device)
        if regime_split is not None and not isinstance(regime_split, bool):
            raise TypeError(f"regime_split must be a bool or None, got {regime_split!r}")
        self.regime_split = QSA_INDEXER_REGIME_SPLIT if regime_split is None else regime_split
        if max_context != MAX_CONTEXT:
            raise ValueError(f"exact checkpoint context is {MAX_CONTEXT}; refusing max_context={max_context}")
        allocated_context = validate_qsa_cache_capacity(allocated_context)
        if layer_index < 0:
            raise ValueError("QSA layer index must be nonnegative")
        if weights.layer_index != layer_index:
            raise ValueError(f"QSA weights belong to layer {weights.layer_index}, got module layer {layer_index}")
        if rms_norm_eps != 1e-6:
            raise ValueError(f"pinned QSA RMS epsilon is 1e-6, got {rms_norm_eps}")
        self.mesh_device = mesh_device
        self.mesh_contract = mesh_contract
        self.weights = weights
        self.layer_index = layer_index
        self.rms_norm_eps = rms_norm_eps
        self.max_context = MAX_CONTEXT
        self.allocated_context = allocated_context
        self.allocated_compressed_blocks = allocated_context // COMPRESS_RATIO
        self.collective_topology = collective_topology or ttnn.Topology.Linear
        self._next_epoch = 1
        self._live_epochs: set[int] = set()
        self._next_view_id = 1
        self._live_views: dict[int, int] = {}
        self._protected_views: set[int] = set()
        # A decode-trace chain captures one exact-position graph per token, each consuming the preceding QSA view, so
        # its staging, raw-tail and selection buffers must keep their capture-time addresses until the traces are
        # released. Eager decode leaves this off and reclaims immediately.
        self._trace_input_retention_active = False
        self._trace_retained_inputs: dict[tuple[str, int], Any] = {}
        self._trace_rollover_staging: list[Any] = []
        self._live_generic_epochs: set[int] = set()
        # Position-generic indexer window: the fixed 32-row query chunk is the
        # tile past the last resident block (the compressed cache of the generic
        # state carries that extra zero tile), so row 0 sees every resident column.
        self.indexer_chunk_start = self.allocated_compressed_blocks
        # paged_update_cache reads one height-sharded user per core.
        self.compressed_row_memory_config = ttnn.create_sharded_memory_config(
            (ttnn.TILE_SIZE, INDEX_HEAD_DIM),
            ttnn.CoreGrid(y=1, x=1),
            ttnn.ShardStrategy.HEIGHT,
            ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )

        self.compute_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        # The projection linears (qg, k, v, out, index_q, index_k) run the fidelity of their weight format
        # (decode_matmul: HiFi4 for bf16, HiFi2 for bf8, LoFi for bf4); every other program keeps compute_config.
        self.projection_compute_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=getattr(ttnn.MathFidelity, dense_math_fidelity_name(weights.weight_dtype)),
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        # The custom indexer LLK explicitly rejects FP32 DEST/full-sync.
        self.indexer_compute_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=False,
        )
        # DRAM-sharded decode matmul configs; every K=2560 projection shares
        # one eight-core activation shard of the gathered hidden state.
        workers = validate_decode_dram_workers(decode_dram_workers_per_bank)
        self.decode_dram_workers_per_bank = workers
        # Two readers per bank serve only the (K, N) the decode_matmul table qualified (the TP4 query-gate and output
        # projections); the TP2/TP1 widths run one reader.
        qg_workers = workers if (HIDDEN_SIZE, 2 * LOCAL_QUERY_WIDTH) in TWO_WORKER_PROJECTIONS else 1
        out_workers = workers if (LOCAL_QUERY_WIDTH, HIDDEN_SIZE) in TWO_WORKER_PROJECTIONS else 1
        if not weights.merged_only:
            validate_dram_sharded_weight(
                weights.qg, mesh_device, HIDDEN_SIZE, 2 * LOCAL_QUERY_WIDTH, num_workers_per_dram_bank=qg_workers
            )
        validate_dram_sharded_weight(
            weights.out, mesh_device, LOCAL_QUERY_WIDTH, HIDDEN_SIZE, num_workers_per_dram_bank=out_workers
        )
        self.hidden_act_memory_config, self.qg_program_config = dram_sharded_matmul_configs(
            mesh_device, HIDDEN_SIZE, 2 * LOCAL_QUERY_WIDTH, num_cores=8, num_workers_per_dram_bank=qg_workers
        )
        _, self.kv_program_config = dram_sharded_matmul_configs(mesh_device, HIDDEN_SIZE, LOCAL_KV_WIDTH, num_cores=8)
        # index_k is one 128-wide head everywhere; index_q is the device's INDEX_QUERY_HEADS_PER_DEVICE heads
        _, self.index_program_config = dram_sharded_matmul_configs(
            mesh_device, HIDDEN_SIZE, INDEX_HEAD_DIM, num_cores=8
        )
        _, self.index_q_program_config = dram_sharded_matmul_configs(
            mesh_device, HIDDEN_SIZE, INDEX_QUERY_HEADS_PER_DEVICE * INDEX_HEAD_DIM, num_cores=8
        )
        # the served fused path's merged projection (_project_merged): one reader per bank whatever the builder's
        # count (3840 columns are not in the two-reader table), 15 output tiles per storage core, no padding (TP4);
        # TP2: the program table's entry for its width (decode_matmul), the one-reader bank layout
        if weights.projections is not None:
            validate_dram_sharded_weight(
                weights.projections, mesh_device, HIDDEN_SIZE, PROJECTIONS_WIDTH, num_workers_per_dram_bank=1
            )
        _, self.proj_program_config = dram_sharded_matmul_configs(
            mesh_device, HIDDEN_SIZE, PROJECTIONS_WIDTH, num_cores=8
        )
        self.out_act_memory_config, self.out_program_config = dram_sharded_matmul_configs(
            mesh_device, LOCAL_QUERY_WIDTH, HIDDEN_SIZE, num_cores=16, num_workers_per_dram_bank=out_workers
        )

        # indexer_score_dsa's per-head weights [1, 1, Sq, Hi]: 1/sqrt(128) for every local index head (the kernel sums
        # its heads' ReLU scores; the TP sum follows)
        self.index_gate = ttnn.from_torch(
            torch.full(
                (1, 1, ttnn.TILE_SIZE, INDEX_QUERY_HEADS_PER_DEVICE), INDEX_HEAD_DIM**-0.5, dtype=torch.bfloat16
            ),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
        )
        mesh_contract.validate_tensor(self.index_gate, placement=TensorPlacement.REPLICATED)
        _require_shape(self.index_gate, (1, 1, ttnn.TILE_SIZE, INDEX_QUERY_HEADS_PER_DEVICE), "QSA index score gate")
        if self.index_gate.dtype != ttnn.bfloat16 or self.index_gate.layout != ttnn.TILE_LAYOUT:
            raise RuntimeError("QSA index score gate must be BF16 TILE")
        # One zero head-dim block of the sparse_sdpa query rows of one local K/V group (the V half at one local head).
        self.zero_value_half = self._allocate_replicated_tile_zeros((1, LOCAL_GROUP_QUERY_HEADS, 1, HEAD_DIM))
        self.uint32_rows = {
            name: _upload_uint32(mesh_device, mesh_contract, values, layout=ttnn.ROW_MAJOR_LAYOUT)
            for name, values in qsa_row_constants().items()
        }
        for name, value in self.uint32_rows.items():
            _require_shape(value, (1, 1, 1, QSA_ROW_WIDTHS[name]), f"QSA {name} row")
            if value.dtype != ttnn.uint32 or value.layout != ttnn.ROW_MAJOR_LAYOUT:
                raise RuntimeError(f"QSA {name} row must be UINT32 ROW_MAJOR")
        self.block_offsets = self.uint32_rows["block_offsets"]
        self.rep_index_lo = self.uint32_rows["rep_index_lo"]
        self.rep_index_hi = self.uint32_rows["rep_index_hi"]
        self.sentinel_pad = self.uint32_rows["sentinel_pad"]
        self.arange_row = self.uint32_rows["arange_row"]
        self.keep_step = self.uint32_rows["keep_step"]
        self.sentinel_step = self.uint32_rows["sentinel_step"]
        self.slot_zero = self.uint32_rows["slot_zero"]
        # The fused index tail stands in for the chain after the two index linears in forward_decode_generic; the
        # chain methods below stay the composed reference it is gated against.
        from models.demos.blackhole.qwen38_flash_next.ttnn import fused as fused_kernels

        # Each program serves where the registry admits it at the process's TP (fused/registry.py TP_ADMITTED, inside
        # fused.enabled); elsewhere its handle stays None and the composed chain serves, whatever QWEN38_FUSED says.
        if fused_kernels.enabled("qsa_index_tail"):
            self._index_tail_fused = fused_kernels.kernel("qsa_index_tail").fused
        if fused_kernels.enabled("qsa_main_tail"):
            # the main tail returns the qg shard to the fused post-attention, which it implies
            if not fused_kernels.qsa_block.tp_admitted("qsa_post_attention"):
                raise ValueError(f"qsa_main_tail implies qsa_post_attention, which is not admitted at TP{TP_SIZE}")
            self._main_tail_fused = fused_kernels.kernel("qsa_main_tail").fused
            self._post_attention_fused = fused_kernels.kernel("qsa_post_attention").fused
        elif fused_kernels.enabled("qsa_post_attention"):
            raise ValueError(
                "qsa_post_attention reads the gates from the fused main tail's qg shard: enable qsa_main_tail too"
            )
        # the widened fp32 partial feeds the output reduce-scatter: nothing to widen with no collective (TP1)
        if TP_COLLECTIVES and fused_kernels.enabled("qsa_widen_partial"):
            self._widen_partial_fused = fused_kernels.kernel("qsa_widen_partial").fused
        if fused_kernels.enabled("qsa_selection_row"):
            self._selection_row_fused = fused_kernels.kernel("qsa_selection_row").fused
        if TP_COLLECTIVES and TP_SIZE == 2 and fused_kernels.enabled("qsa_slab_score"):
            self._slab_score_fused = fused_kernels.qsa_slab.score_merge_slab
            if fused_kernels.enabled(fused_kernels.qsa_score_topk.SCORE_NAME):
                # T5 (P10a): the whole score block (both pairs' indexer calls + the merge) in one program, bitwise
                self._slab_score_block_fused = fused_kernels.qsa_score_topk.score_block
        if fused_kernels.enabled(fused_kernels.qsa_prefill.GATE_NAME):
            self._prefill_gate = fused_kernels.qsa_prefill
        if fused_kernels.enabled(fused_kernels.qsa_prefill.QK_NAME):
            self._prefill_qk_tail = fused_kernels.qsa_prefill
        if fused_kernels.enabled("qsa_score_merge"):
            self._score_merge_fused = fused_kernels.kernel("qsa_score_merge").fused
            self._lane_score_rows_of = fused_kernels.qsa_block.lane_score_rows_of
        if fused_kernels.enabled("qsa_rows"):
            # the verify-form rows family (forward_verify_generic's glue on the 32-row tile), program by program
            self._rows_fused = fused_kernels.qsa_rows
            self._post_attention_rows_admits = fused_kernels.qsa_rows.post_attention_rows_admits
            if fused_kernels.enabled(fused_kernels.qsa_rows.PA_NAME):
                # program 5: the post-attention glue of the tile as one 48-core program
                self._post_attention_rows = fused_kernels.kernel(fused_kernels.qsa_rows.PA_NAME).fused
            if fused_kernels.enabled(fused_kernels.qsa_rows.IT_NAME):
                # program 6: the verify tile's index query tail and compressed-index write as one program
                self._index_tail_rows = fused_kernels.kernel(fused_kernels.qsa_rows.IT_NAME).fused
        # The served path's one linear for the five projections (_project_merged): both fused tails read their column
        # windows of its shard, so it needs both on and the merged weight resident (a container built without it, the
        # dev microtests' random weights, runs the separate linears).  The lanes run the separate linears.
        # TP2 from the checkpoint (MERGED_ONLY_TP): the merged weight is the only one, so every path reads it
        self.merged_projections = weights.projections is not None and (
            weights.merged_only or (self._index_tail_fused is not None and self._main_tail_fused is not None)
        )
        switches = (
            self._index_tail_fused,
            self._main_tail_fused,
            self._widen_partial_fused,
            self._selection_row_fused,
            self._score_merge_fused,
        )
        if any(switch is not None for switch in switches):
            self.forward_decode_generic = functools.partial(type(self)._forward_decode_generic_fused, self)
        # The lane body runs the six programs as one piece (B-row forms throughout); with any of them off it stays
        # the lane chain.
        if all(switch is not None for switch in switches):
            self.forward_decode_lanes = functools.partial(type(self)._forward_decode_lanes_fused, self)

    def deallocate(self) -> None:
        """Release module-owned constants after every state epoch is gone.

        Static checkpoint weights have independent ownership and are released
        with :meth:`Qwen38TTNNQSAWeights.deallocate`.
        """

        if (
            self._live_epochs
            or self._live_views
            or self._trace_retained_inputs
            or self._trace_rollover_staging
            or self._live_generic_epochs
        ):
            raise RuntimeError(
                "cannot deallocate QSA module constants while state is live: "
                f"epochs={sorted(self._live_epochs)} views={sorted(self._live_views)} "
                f"trace_inputs={len(self._trace_retained_inputs)} "
                f"trace_rollover_staging={len(self._trace_rollover_staging)} "
                f"generic_epochs={sorted(self._live_generic_epochs)}"
            )
        _deallocate(self.index_gate, self.zero_value_half, *self.uint32_rows.values())
        self._release_shared_rows(keep=0)

    # Per-token rows shared by every layer of one mesh: the natural-order
    # sparse row and the template masks depend only on host ints, so the first
    # layer at a position builds them and the other eleven reuse the tensor.
    # Keyed by ``(id(mesh), *key)``; each entry holds its mesh (``_SharedRow.mesh_device``), so the id is not reused
    # while the entry lives, and an entry is used only by the mesh object that stored it (``is``, as fused/'s
    # ``MeshCache``).
    _shared_rows: dict[tuple, _SharedRow] = {}

    def _shared_row(self, key: tuple, build):
        """Return the row for ``key`` (built once); a trace that reads it retains it with this module."""

        full_key = (id(self.mesh_device), *key)
        entry = self._shared_rows.get(full_key)
        if entry is None or entry.mesh_device is not self.mesh_device:
            entry = self._shared_rows[full_key] = _SharedRow(self.mesh_device, build(), retained=False)
        if self._trace_input_retention_active and not entry.retained:
            entry.retained = True
            self._trace_retained_inputs.setdefault(_tensor_key(entry.tensor), entry.tensor)
        if not entry.retained:
            self._release_shared_rows(keep=SHARED_ROW_CACHE)
        return entry.tensor

    def _release_shared_rows(self, *, keep: int) -> None:
        """Release this mesh's eager rows beyond the ``keep`` most recent; retained rows stay."""

        eager = [
            key
            for key, entry in self._shared_rows.items()
            if key[0] == id(self.mesh_device) and entry.mesh_device is self.mesh_device and not entry.retained
        ]
        for key in eager[: max(0, len(eager) - keep)]:
            ttnn.deallocate(self._shared_rows.pop(key).tensor)

    def _step_window(self, step, count: int):
        # count leading entries of the step's first half, then its second half.
        # The window is half the row, so slice.cpp never hands back the module
        # row itself (its full-width no-op) and every window can be released.
        if not 0 <= count <= SPARSE_INDEX_CAPACITY:
            raise ValueError(f"step window count must be in [0, {SPARSE_INDEX_CAPACITY}], got {count}")
        return ttnn.slice(
            step,
            (0, 0, 0, SPARSE_INDEX_CAPACITY - count),
            (1, 1, 1, 2 * SPARSE_INDEX_CAPACITY - count),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def _natural_row(self, context_length: int):
        """``[0 .. P | sentinels]``: every causal token in natural order (two device ops per token)."""

        def build():
            sentinel_bits = self._step_window(self.sentinel_step, context_length)
            row = ttnn.bitwise_or(self.arange_row, sentinel_bits, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(sentinel_bits)
            return row

        return self._shared_row(("natural", context_length), build)

    def _template_masks(self, complete_token_count: int, tail_start: int, valid_count: int):
        """Keep window over the expanded slots and the tail-ids-then-sentinels row (five or six ops per token)."""

        keep = self._shared_row(
            ("keep", complete_token_count), lambda: self._step_window(self.keep_step, complete_token_count)
        )

        def build_tail():
            # Slots [lo, valid) hold tail_start + (slot - lo); slots >= valid hold the sentinel.
            past_complete = self._step_window(self.sentinel_step, complete_token_count)
            sentinel_bits = self._step_window(self.sentinel_step, valid_count)
            shift = tail_start - complete_token_count
            ids = (
                self.arange_row
                if shift == 0
                else ttnn.add(self.arange_row, shift, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            )
            tail = ttnn.bitwise_and(ids, past_complete, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            row = ttnn.bitwise_or(tail, sentinel_bits, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(past_complete, sentinel_bits, tail, None if ids is self.arange_row else ids)
            return row

        tail_sentinel = self._shared_row(("tail", complete_token_count, tail_start, valid_count), build_tail)
        return keep, tail_sentinel

    @property
    def trace_retained_input_count(self) -> int:
        return len(self._trace_retained_inputs)

    @property
    def trace_rollover_staging_count(self) -> int:
        return len(self._trace_rollover_staging)

    def begin_trace_input_retention(self) -> None:
        """Keep consumed view inputs alive while an exact-position trace chain is captured."""

        if self._trace_input_retention_active:
            raise RuntimeError("QSA trace-input retention is already active")
        if self._trace_retained_inputs:
            raise RuntimeError("QSA retained trace inputs were not released")
        if self._trace_rollover_staging:
            raise RuntimeError("QSA trace rollover staging was not released")
        self._trace_input_retention_active = True

    def preallocate_trace_rollover_staging(self, count: int) -> None:
        """Prepare exact-address QSA rollover buffers before trace capture starts."""

        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("QSA trace rollover staging count must be a positive integer")
        if not self._trace_input_retention_active:
            raise RuntimeError("QSA trace-input retention must be active before rollover staging is prepared")
        if self._trace_rollover_staging:
            raise RuntimeError("QSA trace rollover staging is already prepared")
        for _ in range(count):
            self._trace_rollover_staging.append(
                self._allocate_pair_grouped(
                    (1, 1, CACHE_WRITE_ROWS, KV_ROW_WIDTH),
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                )
            )

    def end_trace_input_retention(self) -> int:
        """Stop retaining new inputs and return the number owned by this module."""

        if not self._trace_input_retention_active:
            raise RuntimeError("QSA trace-input retention is not active")
        self._trace_input_retention_active = False
        return len(self._trace_retained_inputs)

    def release_trace_retained_inputs(self) -> None:
        """Release trace-chain inputs after every trace using them has been released."""

        if self._trace_input_retention_active:
            raise RuntimeError("cannot release QSA trace inputs while retention is active")
        released = set(self._trace_retained_inputs)
        for key, tensor in tuple(self._trace_retained_inputs.items()):
            ttnn.deallocate(tensor)
            del self._trace_retained_inputs[key]
        for key in [key for key, entry in self._shared_rows.items() if _tensor_key(entry.tensor) in released]:
            del self._shared_rows[key]
        while self._trace_rollover_staging:
            ttnn.deallocate(self._trace_rollover_staging.pop())

    def _allocate_pair_grouped(self, shape: tuple[int, ...], *, layout) -> Any:
        value = ttnn.zeros(
            shape,
            dtype=ttnn.bfloat16,
            layout=layout,
            device=self.mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _canonicalize_zero_allocation_topology(value, self.mesh_contract)
        _retag_tensor(value, reference=value, shard_dim=1)
        self.mesh_contract.validate_tensor(value, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=1)
        return value

    def _take_next_kv_staging(self) -> Any:
        if not self._trace_input_retention_active:
            return self._allocate_pair_grouped(
                (1, 1, CACHE_WRITE_ROWS, KV_ROW_WIDTH),
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
        if not self._trace_rollover_staging:
            raise RuntimeError("QSA trace capture reached an unprepared KV-staging rollover")
        return self._trace_rollover_staging.pop(0)

    def _allocate_replicated_tile_zeros(self, shape: tuple[int, ...]) -> Any:
        value = ttnn.zeros(
            shape,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _canonicalize_zero_allocation_topology(value, self.mesh_contract)
        return value

    def allocate_state(self) -> Qwen38TTNNQSAState:
        """Allocate this layer's persistent caches and empty decode staging."""

        packed_kv = self._allocate_pair_grouped(
            (1, 1, self.allocated_context, KV_ROW_WIDTH),
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        compressed = self._allocate_replicated_tile_zeros((1, 1, self.allocated_compressed_blocks, INDEX_HEAD_DIM))
        staging = self._allocate_pair_grouped((1, 1, CACHE_WRITE_ROWS, KV_ROW_WIDTH), layout=ttnn.ROW_MAJOR_LAYOUT)
        epoch = self._next_epoch
        self._next_epoch += 1
        self._live_epochs.add(epoch)
        view_id = self._allocate_view_id(epoch)
        return Qwen38TTNNQSAState(
            layer_index=self.layer_index,
            epoch=epoch,
            view_id=view_id,
            next_position=0,
            compressed_blocks=0,
            raw_tail_count=0,
            raw_index_tail=None,
            packed_kv_cache=packed_kv,
            compressed_index_cache=compressed,
            kv_staging=staging,
            kv_staging_owned=True,
        )

    def release_state(self, state: Qwen38TTNNQSAState) -> None:
        """Release one cache epoch after every snapshot/view is dead."""

        self._validate_state(state)
        sibling_views = {
            view_id for view_id, epoch in self._live_views.items() if epoch == state.epoch and view_id != state.view_id
        }
        if sibling_views:
            raise RuntimeError(
                f"cannot release QSA cache epoch {state.epoch}; live sibling views remain {sorted(sibling_views)}"
            )
        self._release_view_transients(state)
        _deallocate(state.packed_kv_cache, state.compressed_index_cache)
        self._live_views.pop(state.view_id)
        self._protected_views.discard(state.view_id)
        self._live_epochs.remove(state.epoch)

    def reset_state(self, state: Qwen38TTNNQSAState) -> Qwen38TTNNQSAState:
        """Release an unbranched epoch and allocate a fresh empty state."""

        self.release_state(state)
        return self.allocate_state()

    def allocate_paged_pools(self, paging: Qwen38QSAPaging) -> Qwen38QSAPagedPools:
        """This layer's KV and index pools for ``paging`` (zeros; M4 W16b).  The caller owns them (the chain session or
        the vLLM adapter): a paged generic state only borrows them."""

        self._validate_paging(paging)
        kv = self._allocate_pair_grouped((1, 1, paging.pool_rows, KV_ROW_WIDTH), layout=ttnn.ROW_MAJOR_LAYOUT)
        try:
            index = self._allocate_replicated_tile_zeros(
                (paging.num_pages, 1, paging.index_block_rows, INDEX_HEAD_DIM)
            )
        except BaseException:
            _deallocate(kv)
            raise
        return Qwen38QSAPagedPools(kv=kv, index=index)

    def _validate_paging(self, paging: Qwen38QSAPaging) -> None:
        if paging.allocated_context != self.allocated_context:
            raise ValueError(
                f"QSA paging is for a {paging.allocated_context}-token context, the layer's is {self.allocated_context}"
            )

    def allocate_generic_state(self, paged: Qwen38QSAPagedBinding | None = None) -> Qwen38TTNNQSAGenericState:
        """Allocate the fixed-address caches, staging tile and raw-key ring of the generic body.

        With ``paged`` (M4 W16b) the caches are the binding's pools, through its page table (not owned)."""

        if paged is None:
            packed_kv = self._allocate_pair_grouped(
                (1, 1, self.allocated_context, KV_ROW_WIDTH),
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            compressed = self._allocate_replicated_tile_zeros(
                (1, 1, self.allocated_compressed_blocks + ttnn.TILE_SIZE, INDEX_HEAD_DIM)
            )
        else:
            self._validate_paging(paged.paging)
            packed_kv, compressed = paged.pools.kv, paged.pools.index
        epoch = self._next_epoch
        self._next_epoch += 1
        self._live_generic_epochs.add(epoch)
        return Qwen38TTNNQSAGenericState(
            layer_index=self.layer_index,
            epoch=epoch,
            packed_kv_cache=packed_kv,
            compressed_index_cache=compressed,
            kv_staging=self._allocate_pair_grouped((1, 1, CACHE_WRITE_ROWS, KV_ROW_WIDTH), layout=ttnn.TILE_LAYOUT),
            raw_key_ring=self._allocate_replicated_tile_zeros((1, 1, CACHE_WRITE_ROWS, INDEX_HEAD_DIM)),
            paged=paged,
        )

    def release_generic_state(self, state: Qwen38TTNNQSAGenericState) -> None:
        self._validate_generic_state(state)
        if state.paged is None:
            _deallocate(state.packed_kv_cache, state.compressed_index_cache)
        _deallocate(state.kv_staging, state.raw_key_ring)
        self._live_generic_epochs.remove(state.epoch)

    def reset_generic_state_inplace(self, state: Qwen38TTNNQSAGenericState) -> None:
        """Zero the staging tile and raw-key ring without changing any address (trace safe).

        The two caches need no reset: sparse_sdpa gathers only rows <= P and
        the indexer masks blocks >= complete_blocks, so stale finite values are
        never observable.
        """

        self._validate_generic_state(state)
        for label, tensor in (("QSA KV staging", state.kv_staging), ("QSA raw-key ring", state.raw_key_ring)):
            zeroed = ttnn.fill(tensor, 0.0, output_tensor=tensor)
            if _tensor_key(zeroed) != _tensor_key(tensor):
                raise RuntimeError(f"{label} reset was not in place")

    def _validate_generic_state(self, state: Qwen38TTNNQSAGenericState) -> None:
        if state.layer_index != self.layer_index:
            raise ValueError(f"QSA generic state belongs to layer {state.layer_index}, expected {self.layer_index}")
        if state.epoch not in self._live_generic_epochs:
            raise ValueError(f"QSA generic state epoch {state.epoch} was not allocated by this module")
        if state.paged is None:
            kv_shape = (1, 1, self.allocated_context, KV_ROW_WIDTH)
            index_shape = (1, 1, self.allocated_compressed_blocks + ttnn.TILE_SIZE, INDEX_HEAD_DIM)
        else:
            paging = state.paged.paging
            self._validate_paging(paging)
            kv_shape = (1, 1, paging.pool_rows, KV_ROW_WIDTH)
            index_shape = (paging.num_pages, 1, paging.index_block_rows, INDEX_HEAD_DIM)
            table = state.paged.page_table.tensor
            _require_shape(table, (1, 1, MAX_LANES, paging.max_blocks), "QSA page table")
            if table.dtype != ttnn.int32 or table.layout != ttnn.ROW_MAJOR_LAYOUT:
                raise RuntimeError(f"QSA page table must be int32 ROW_MAJOR, got {tensor_metadata(table)}")
        expected = (
            ("packed QSA cache", state.packed_kv_cache, kv_shape),
            ("compressed index cache", state.compressed_index_cache, index_shape),
            ("QSA KV staging", state.kv_staging, (1, 1, CACHE_WRITE_ROWS, KV_ROW_WIDTH)),
            ("QSA raw-key ring", state.raw_key_ring, (1, 1, CACHE_WRITE_ROWS, INDEX_HEAD_DIM)),
        )
        for label, tensor, shape in expected:
            _require_shape(tensor, shape, label)
            if tensor.dtype != ttnn.bfloat16:
                raise RuntimeError(f"{label} must be BF16, got {tensor_metadata(tensor)}")
        if state.packed_kv_cache.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"packed QSA cache must be ROW_MAJOR, got {tensor_metadata(state.packed_kv_cache)}")
        for label, tensor, _ in expected[1:]:
            if tensor.layout != ttnn.TILE_LAYOUT:
                raise RuntimeError(f"{label} must be TILE, got {tensor_metadata(tensor)}")
        for tensor in (state.packed_kv_cache, state.kv_staging):
            self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=1)
        for tensor in (state.compressed_index_cache, state.raw_key_ring):
            self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)

    def _validate_position_inputs(self, position: Qwen38TTNNQSAPositionInputs) -> None:
        expected = (
            ("kv_block_start", position.kv_block_start, (1, 1, 1, 1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            ("kv_row_hit", position.kv_row_hit, (1, 1, CACHE_WRITE_ROWS, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            ("kv_row_keep", position.kv_row_keep, (1, 1, CACHE_WRITE_ROWS, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            ("ring_hit", position.ring_hit, (1, 1, CACHE_WRITE_ROWS, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            ("ring_keep", position.ring_keep, (1, 1, CACHE_WRITE_ROWS, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            ("block_index_i32", position.block_index_i32, (1,), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
            (
                "indexer_neg_mask",
                position.indexer_neg_mask,
                (1, 1, 1, self.allocated_compressed_blocks),
                ttnn.bfloat16,
                ttnn.ROW_MAJOR_LAYOUT,
            ),
            (
                "row_keep_bits",
                position.row_keep_bits,
                (1, 1, 1, SPARSE_INDEX_CAPACITY),
                ttnn.uint32,
                ttnn.ROW_MAJOR_LAYOUT,
            ),
            (
                "row_fill",
                position.row_fill,
                (1, 1, 1, SPARSE_INDEX_CAPACITY),
                ttnn.uint32,
                ttnn.ROW_MAJOR_LAYOUT,
            ),
        )
        for name, tensor, shape, dtype, layout in expected:
            _require_shape(tensor, shape, f"QSA position input {name}")
            if tensor.dtype != dtype or tensor.layout != layout:
                raise RuntimeError(
                    f"QSA position input {name} must be {dtype} {layout} {list(shape)}, got {tensor_metadata(tensor)}"
                )

    def _allocate_view_id(self, epoch: int) -> int:
        view_id = self._next_view_id
        self._next_view_id += 1
        self._live_views[view_id] = epoch
        return view_id

    def checkpoint_state(self, state: Qwen38TTNNQSAState) -> Qwen38TTNNQSAState:
        """Protect and return an immutable rollback view.

        The first branch step must pass ``retain_input_state=True``.  The guard
        in :meth:`forward_decode` rejects accidental consumption of this view.
        """

        self._validate_state(state)
        epoch_views = {view_id for view_id, epoch in self._live_views.items() if epoch == state.epoch}
        if epoch_views != {state.view_id}:
            raise RuntimeError(f"QSA checkpoint requires one unbranched live view, got {sorted(epoch_views)}")
        if self._protected_views:
            raise RuntimeError(f"another QSA checkpoint is already protected: {sorted(self._protected_views)}")
        self._protected_views.add(state.view_id)
        return state

    def _validate_transaction_pair(
        self,
        checkpoint: Qwen38TTNNQSAState,
        current: Qwen38TTNNQSAState,
    ) -> None:
        if checkpoint.view_id not in self._protected_views:
            raise RuntimeError(f"QSA checkpoint view {checkpoint.view_id} is not protected")
        expected = {checkpoint.view_id, current.view_id}
        actual = {view_id for view_id, epoch in self._live_views.items() if epoch == checkpoint.epoch}
        if actual != expected:
            raise RuntimeError(
                "QSA transaction must have exactly its checkpoint and current branch live; "
                f"expected {sorted(expected)}, got {sorted(actual)}"
            )

    @staticmethod
    def _same_tensor(left, right) -> bool:
        return left is not None and right is not None and _tensor_key(left) == _tensor_key(right)

    def _release_view_transients(self, state: Qwen38TTNNQSAState, *, preserve_complete=None) -> None:
        owned = [state.raw_index_tail, state.kv_staging if state.kv_staging_owned else None]
        selection = state.last_selection
        if selection is not None:
            if (
                selection.owns_complete_indices
                and selection.complete_indices is not None
                and not self._same_tensor(selection.complete_indices, preserve_complete)
            ):
                owned.append(selection.complete_indices)
            if selection.owns_sparse_indices:
                owned.append(selection.sparse_indices)
        if self._trace_input_retention_active:
            for tensor in owned:
                if tensor is None:
                    continue
                self._trace_retained_inputs.setdefault(_tensor_key(tensor), tensor)
        else:
            _deallocate(*owned)

    def _consume_view(self, state: Qwen38TTNNQSAState, *, preserve_complete=None) -> None:
        self._release_view_transients(state, preserve_complete=preserve_complete)
        self._live_views.pop(state.view_id)
        self._protected_views.discard(state.view_id)

    def _transfer_complete_selection(
        self,
        source: Qwen38TTNNQSAState,
        target: Qwen38TTNNQSAState,
    ) -> tuple[Qwen38TTNNQSAState, Any | None]:
        """Transfer ownership when ``target`` borrows ``source`` block IDs."""

        old = source.last_selection
        new = target.last_selection
        same_complete = (
            old is not None
            and new is not None
            and (
                (old.complete_indices is None and new.complete_indices is None)
                or self._same_tensor(old.complete_indices, new.complete_indices)
            )
        )
        if old is None or new is None or new.source_view_id != source.view_id or not same_complete:
            return target, None
        transferred = replace(
            new,
            source_view_id=target.view_id,
            owns_complete_indices=old.owns_complete_indices,
        )
        preserve = old.complete_indices if old.owns_complete_indices else None
        return replace(target, last_selection=transferred), preserve

    def restore_state(
        self,
        current: Qwen38TTNNQSAState,
        checkpoint: Qwen38TTNNQSAState,
    ) -> Qwen38TTNNQSAState:
        """Discard one speculative branch and return its live checkpoint."""

        self._validate_state(current)
        self._validate_state(checkpoint)
        if current.epoch != checkpoint.epoch:
            raise ValueError("cannot restore QSA state across cache epochs")
        self._validate_transaction_pair(checkpoint, current)
        if current.view_id == checkpoint.view_id:
            self._protected_views.discard(checkpoint.view_id)
            return checkpoint
        self._consume_view(current)
        self._protected_views.discard(checkpoint.view_id)
        return checkpoint

    def commit_state(
        self,
        checkpoint: Qwen38TTNNQSAState,
        current: Qwen38TTNNQSAState,
    ) -> Qwen38TTNNQSAState:
        """Commit a branch and release only superseded checkpoint transients."""

        self._validate_state(checkpoint)
        self._validate_state(current)
        if current.epoch != checkpoint.epoch:
            raise ValueError("cannot commit QSA state across cache epochs")
        self._validate_transaction_pair(checkpoint, current)
        if current.view_id == checkpoint.view_id:
            self._protected_views.discard(checkpoint.view_id)
            return current
        current, preserve_complete = self._transfer_complete_selection(checkpoint, current)
        self._consume_view(checkpoint, preserve_complete=preserve_complete)
        self._protected_views.discard(current.view_id)
        return current

    def _validate_state(self, state: Qwen38TTNNQSAState) -> None:
        if state.layer_index != self.layer_index:
            raise ValueError(f"QSA state belongs to layer {state.layer_index}, expected {self.layer_index}")
        if state.epoch not in self._live_epochs:
            raise ValueError(f"QSA state cache epoch {state.epoch} was not allocated by this module")
        if self._live_views.get(state.view_id) != state.epoch:
            raise ValueError(f"QSA state view {state.view_id} is no longer live in epoch {state.epoch}")
        if not 0 <= state.next_position <= self.allocated_context:
            raise ValueError(
                f"QSA next position is outside allocated cache [0, {self.allocated_context}]: "
                f"{state.next_position}; semantic model limit remains {MAX_CONTEXT}"
            )
        expected_blocks, expected_tail = divmod(state.next_position, COMPRESS_RATIO)
        if state.compressed_blocks != expected_blocks or state.raw_tail_count != expected_tail:
            raise RuntimeError(
                "QSA compression metadata is inconsistent with position: "
                f"position={state.next_position} blocks={state.compressed_blocks} tail={state.raw_tail_count}"
            )
        if (state.raw_index_tail is None) != (state.raw_tail_count == 0):
            raise RuntimeError("QSA raw-tail tensor/count disagree")
        if state.raw_index_tail is not None:
            _require_shape(state.raw_index_tail, (1, 1, state.raw_tail_count, INDEX_HEAD_DIM), "raw index tail")
            if state.raw_index_tail.dtype != ttnn.bfloat16 or state.raw_index_tail.layout != ttnn.TILE_LAYOUT:
                raise RuntimeError("raw QSA index tail must be BF16 TILE")
            self.mesh_contract.validate_tensor(state.raw_index_tail, placement=TensorPlacement.REPLICATED)
        _require_shape(
            state.packed_kv_cache,
            (1, 1, self.allocated_context, KV_ROW_WIDTH),
            "packed QSA cache",
        )
        _require_shape(
            state.compressed_index_cache,
            (1, 1, self.allocated_compressed_blocks, INDEX_HEAD_DIM),
            "compressed index cache",
        )
        _require_shape(state.kv_staging, (1, 1, CACHE_WRITE_ROWS, KV_ROW_WIDTH), "QSA KV staging")
        self.mesh_contract.validate_tensor(
            state.packed_kv_cache, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=1
        )
        self.mesh_contract.validate_tensor(state.compressed_index_cache, placement=TensorPlacement.REPLICATED)
        self.mesh_contract.validate_tensor(state.kv_staging, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=1)
        if state.packed_kv_cache.dtype != ttnn.bfloat16 or state.packed_kv_cache.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError("packed QSA cache must be BF16 ROW_MAJOR")
        if (
            state.compressed_index_cache.dtype != ttnn.bfloat16
            or state.compressed_index_cache.layout != ttnn.TILE_LAYOUT
        ):
            raise RuntimeError("compressed QSA index cache must be BF16 TILE")
        if state.kv_staging.dtype != ttnn.bfloat16 or state.kv_staging.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError("QSA KV staging must be BF16 ROW_MAJOR")
        if state.last_selection is not None:
            selection = state.last_selection
            if selection.layer_index != state.layer_index or selection.epoch != state.epoch:
                raise RuntimeError("QSA state selection belongs to another layer/cache epoch")
            if self._live_views.get(selection.source_view_id) != state.epoch:
                raise RuntimeError("QSA state selection source view is no longer live")

    def _validate_rope(self, cos, sin, label: str) -> None:
        for value in (cos, sin):
            _require_shape(value, (1, 1, 1, ROPE_DIM), label)
            if value.dtype != ttnn.bfloat16 or value.layout != ttnn.TILE_LAYOUT:
                raise RuntimeError(f"{label} must be BF16 TILE [1,1,1,{ROPE_DIM}], got {tensor_metadata(value)}")
            self.mesh_contract.validate_tensor(value, placement=TensorPlacement.REPLICATED)

    def _validate_reuse_selection(
        self,
        selection: Qwen38TTNNQSASelection,
        state: Qwen38TTNNQSAState,
    ) -> None:
        if selection.layer_index != self.layer_index or selection.epoch != state.epoch:
            raise ValueError("reused QSA selection belongs to another layer/cache epoch")
        if self._live_views.get(selection.source_view_id) != state.epoch:
            raise ValueError(f"reused QSA selection source view {selection.source_view_id} is no longer live")
        draft_distance = state.next_position - selection.source_position
        if not 0 <= draft_distance <= MAX_SPECULATIVE_STEPS:
            raise ValueError(
                f"QSA selection reuse distance must be in [0,{MAX_SPECULATIVE_STEPS}], got {draft_distance}"
            )
        if selection.complete_token_count % COMPRESS_RATIO or not (0 <= selection.complete_token_count <= TOKEN_BUDGET):
            raise ValueError("reused QSA selection has an invalid complete-token count")
        if (selection.complete_indices is None) != (selection.complete_token_count == 0):
            raise ValueError("reused QSA complete index tensor/count disagree")
        if selection.complete_indices is not None:
            _require_shape(
                selection.complete_indices,
                (1, 1, 1, TOKEN_BUDGET),
                "reused complete QSA indices",
            )
            if (
                selection.complete_indices.dtype != ttnn.uint32
                or selection.complete_indices.layout != ttnn.ROW_MAJOR_LAYOUT
            ):
                raise RuntimeError("reused complete QSA indices must be UINT32 ROW_MAJOR")
            self.mesh_contract.validate_tensor(
                selection.complete_indices,
                placement=TensorPlacement.REPLICATED,
            )
        elif selection.tail_start:
            raise ValueError("a reused QSA selection without scored blocks must start its tail at token 0")
        _require_shape(
            selection.sparse_indices,
            (1, 1, 1, SPARSE_INDEX_CAPACITY),
            "source sparse QSA indices",
        )
        if selection.sparse_indices.dtype != ttnn.uint32 or selection.sparse_indices.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError("source sparse QSA indices must be UINT32 ROW_MAJOR")
        self.mesh_contract.validate_tensor(selection.sparse_indices, placement=TensorPlacement.REPLICATED)

    def _scatter_output(self, local_partial, full_hidden, rows: int):
        """The out-projection's BF16 DRAM partial ``[1, 1, rows, 2560]`` -> the hidden-sharded BF16 output
        ``[1, 1, rows, 2560 / TP]``; consumes ``local_partial``.

        ttnn.reduce_scatter accumulates in its operand dtype at every hop of the line, so BF16 partials would round at
        every hop: the partials are widened to FP32 (exact), summed in FP32 and the shard rounded to BF16 once, an FP32
        host sum of the same partials up to that one rounding. At TP1 the partial is the output (the FP32 round trip
        of one partial is the identity)."""

        self.mesh_contract.mark_local_partial(
            local_partial, replicated_reference=full_hidden, expected_shape=(1, 1, rows, HIDDEN_SIZE)
        )
        if not TP_COLLECTIVES:
            _retag_tensor(local_partial, reference=full_hidden, shard_dim=3)
            self.mesh_contract.validate_tensor(local_partial, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
            return local_partial
        local_partial_fp32 = ttnn.typecast(local_partial, ttnn.float32, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(local_partial)
        return self._scatter_fp32_partial(local_partial_fp32, full_hidden, rows)

    def _scatter_fp32_partial(self, local_partial_fp32, full_hidden, rows: int):
        """:meth:`_scatter_output` from the FP32 partial on (the fused widen's output); TP > 1 only."""

        self.mesh_contract.mark_local_partial(
            local_partial_fp32, replicated_reference=full_hidden, expected_shape=(1, 1, rows, HIDDEN_SIZE)
        )
        output_fp32 = ttnn.reduce_scatter(
            local_partial_fp32,
            dim=3,
            cluster_axis=TP_AXIS,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=self.collective_topology,
            **REDUCE_SCATTER_KWARGS,
        )
        _deallocate(local_partial_fp32)
        self.mesh_contract.mark_collective_shard(
            output_fp32,
            replicated_reference=full_hidden,
            shard_dim=3,
            expected_local_shape=(1, 1, rows, LOCAL_HIDDEN_SIZE),
        )
        if output_fp32.dtype != ttnn.float32:
            raise RuntimeError(f"QSA output reduce_scatter must sum FP32 partials, got {tensor_metadata(output_fp32)}")
        output = ttnn.typecast(output_fp32, ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _retag_tensor(output, reference=output_fp32, shard_dim=3)
        _deallocate(output_fp32)
        return output

    @staticmethod
    def _split_heads(flat, heads: int, width: int, rows: int):
        """``[1, 1, rows, heads * width]`` TILE -> ``[1, heads, rows, width]``: whole-tile column slices stacked on dim
        1 (literal bounds, no padded intermediate); consumes ``flat``. One head: ``flat`` itself."""

        if heads == 1:
            return flat
        parts = [
            ttnn.slice(flat, (0, 0, 0, h * width), (1, 1, rows, (h + 1) * width), memory_config=ttnn.DRAM_MEMORY_CONFIG)
            for h in range(heads)
        ]
        _deallocate(flat)
        stacked = ttnn.concat(parts, dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(*parts)
        return stacked

    @staticmethod
    def _merge_heads(stacked, heads: int, width: int, rows: int):
        """The inverse of :meth:`_split_heads`; consumes ``stacked``."""

        if heads == 1:
            return stacked
        parts = [
            ttnn.slice(stacked, (0, h, 0, 0), (1, h + 1, rows, width), memory_config=ttnn.DRAM_MEMORY_CONFIG)
            for h in range(heads)
        ]
        _deallocate(stacked)
        flat = ttnn.concat(parts, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(*parts)
        return flat

    def _normed_rotated_keys(self, key, cos, sin, rows: int, reference):
        """The local keys ``[1, 1, rows, LOCAL_KV_WIDTH]`` -> per-head RMS norm and partial RoPE, back in the same
        flat layout (the K half of the packed cache row); consumes ``key``."""

        heads = self._split_heads(key, LOCAL_KV_HEADS, HEAD_DIM, rows)
        _retag_tensor(heads, reference=reference, shard_dim=1)
        normed = ttnn.rms_norm(
            heads,
            epsilon=self.rms_norm_eps,
            weight=self.weights.k_norm,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(heads)
        rotated = apply_partial_rope_prefill(normed, cos, sin, LOCAL_KV_HEADS, ROPE_DIM)
        _deallocate(normed)
        flat = self._merge_heads(rotated, LOCAL_KV_HEADS, HEAD_DIM, rows)
        _retag_tensor(flat, reference=reference, shard_dim=1)
        self.mesh_contract.validate_tensor(flat, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=1)
        _require_shape(flat, (1, 1, rows, LOCAL_KV_WIDTH), "rotated local QSA keys")
        return flat

    def _sparse_query(self, query, zero_block, rows: int, reference, *, heads: int = SPARSE_QUERY_HEADS):
        """The rotated local queries ``[1, Hq, rows, 256]`` (TILE) -> sparse_sdpa's ROW_MAJOR ``[1, 32, rows,
        KV_ROW_WIDTH]`` query (``heads`` rows of heads: 32, or 16 for a half-tile call): a head of local K/V group ``g``
        is zero except for ``Q`` at the ``K_g`` columns of the packed row ``[V_0 .. V_{n-1} | K_0 .. K_{n-1}]``; the
        heads past Hq are zero. ``zero_block`` is one group's zero
        ``[1, LOCAL_GROUP_QUERY_HEADS, rows, 256]``. Consumes ``query``."""

        if LOCAL_KV_HEADS == 1:
            sparse_query_tiled = ttnn.concat([zero_block, query], dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(query)
        else:
            groups = []
            for group in range(LOCAL_KV_HEADS):
                group_query = ttnn.slice(
                    query,
                    (0, group * LOCAL_GROUP_QUERY_HEADS, 0, 0),
                    (1, (group + 1) * LOCAL_GROUP_QUERY_HEADS, rows, HEAD_DIM),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                pieces = (
                    [zero_block] * (LOCAL_KV_HEADS + group)
                    + [group_query]
                    + [zero_block] * (LOCAL_KV_HEADS - 1 - group)
                )
                groups.append(ttnn.concat(pieces, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG))
                _deallocate(group_query)
            _deallocate(query)
            sparse_query_tiled = ttnn.concat(groups, dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(*groups)
        _retag_tensor(sparse_query_tiled, reference=reference, shard_dim=1)
        _require_shape(
            sparse_query_tiled, (1, QUERY_HEADS_PER_DEVICE, rows, KV_ROW_WIDTH), "local sparse QSA query rows"
        )
        sparse_query_row_major = ttnn.to_layout(
            sparse_query_tiled, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        _deallocate(sparse_query_tiled)
        # the zero heads appended in ROW_MAJOR, whose device pad is one program on any dim: +0.0 bf16 everywhere Q is not
        sparse_query = ttnn.pad(
            sparse_query_row_major,
            [(0, 0), (0, heads - QUERY_HEADS_PER_DEVICE), (0, 0), (0, 0)],
            0.0,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _deallocate(sparse_query_row_major)
        _retag_tensor(sparse_query, reference=reference, shard_dim=1)
        _require_shape(sparse_query, (1, heads, rows, KV_ROW_WIDTH), "padded sparse QSA query rows")
        if sparse_query.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"padded sparse QSA query rows must be ROW_MAJOR, got {tensor_metadata(sparse_query)}")
        return sparse_query

    def _sdpa_role(self, rows: int, *, lanes: bool = False) -> str:
        """The key-split policy role of this layer's sparse_sdpa call on ``rows`` rows (see ``SDPA_SPLIT_ROLES``):
        the MTP layer's calls are ``draft``; a backbone row-tile call is ``verify`` unless it is one row or the
        batched lanes' decode (``lanes``: one row per conversation)."""

        if self.weights.source_kind == "mtp":
            return "draft"
        return "decode" if rows == 1 or lanes else "verify"

    def _sdpa_one_core_per_row(self, rows: int, live_rows: int | None = None) -> bool:
        """Whether :meth:`_sparse_sdpa` on ``rows`` query rows (``live_rows`` as there) runs the one-core-per-row
        program (no key split), which takes the 16-head query and ``qk_start_dim``."""

        role = self._sdpa_role(rows if live_rows is None else live_rows)
        if live_rows is not None and live_rows < rows and sdpa_key_splits(live_rows, role) is not None:
            return False
        return sdpa_key_splits(rows, role) is None

    def _topk_row_splits(self, rows: int, *, verify: bool = False, lanes: bool = False) -> int | None:
        """The block top-k's ``num_row_splits`` for this layer: a 1-row decode / draft step, or (``verify``) the MTP
        verify's live rows. Multi-row calls that are not a verify (prefill chunks) stay unsplit. The batched lanes
        (``lanes``: one row per conversation) take the 1-row step's splits per row, so each lane's row is dealt as its
        1-row step deals it (W14a: lane rows bitwise the 1-row steps; the op caps the splits at grid / rows)."""

        if lanes and not verify and LANES_AS_DECODE:
            rows = 1

        if self.weights.source_kind == "mtp":
            role = "draft"
        elif verify:
            role = "verify"
        else:
            role = "decode"
        if not verify and rows != 1:
            return None
        return topk_row_splits(rows, role)

    def _sparse_sdpa(
        self,
        sparse_query,
        packed_kv_cache,
        sparse_indices,
        *,
        live_rows: int | None = None,
        role: str | None = None,
        kv_end: int | None = None,
        state=None,
        pad_to: int | None = 0,
        split_rows: int | None = None,
    ):
        """sparse_sdpa of the padded query over the packed cache rows the indices name; its ``[1, heads, rows,
        LOCAL_KV_WIDTH]`` ROW_MAJOR output holds every local group's V columns. Consumes ``sparse_query``.

        ``live_rows`` (the MTP verify's R): with the key split on, only the first R query rows go through sparse_sdpa
        (R rows x 8 cores instead of 32 rows x 3) and the output rows past R are zero. Those rows are
        padding: their KV / compressed writes are masked off and no real row reads them.

        ``kv_end`` (a prefill chunk's host P + rows, None when unknown) and ``state`` (its page table when paged) place
        the L1 KV staging window of a one-core-per-row call (:func:`sdpa_l1_stage_window`).

        D40 D: ``sparse_query`` may hold only the R live rows already (the fused main tail's: no slice). ``pad_to``: the
        rows the live output is padded back to with zero rows (0: the query's rows; None: the R live rows, unpadded)."""

        rows = sparse_query.shape[2]
        if pad_to == 0:
            pad_to = rows
        if role is None:
            role = self._sdpa_role(rows if live_rows is None else live_rows)
        if live_rows is not None and live_rows < rows and sdpa_key_splits(live_rows, role) is not None:
            dram = ttnn.DRAM_MEMORY_CONFIG
            query_live = ttnn.slice(
                sparse_query, (0, 0, 0, 0), (1, _shape(sparse_query)[1], live_rows, KV_ROW_WIDTH), memory_config=dram
            )
            live_indices_in = _shape(sparse_indices)[2] == live_rows  # QSA_LIVE_ROWS: the selection made live rows
            indices_live = (
                sparse_indices
                if live_indices_in
                else ttnn.slice(
                    sparse_indices, (0, 0, 0, 0), (1, 1, live_rows, SPARSE_INDEX_CAPACITY), memory_config=dram
                )
            )
            _deallocate(sparse_query)
            live_output = self._sparse_sdpa(query_live, packed_kv_cache, indices_live, role=role)
            if not live_indices_in:
                _deallocate(indices_live)
            return self._pad_live_output(live_output, pad_to)
        # DQ2 (``split_rows``): the lanes' merged call keeps each lane's own R-row key-split count, so every row's
        # reduction is its B=1 call's
        key_splits = sdpa_key_splits(rows if split_rows is None else split_rows, role)
        if split_rows is not None and key_splits is None:
            raise ValueError(f"the lanes' merged sparse_sdpa needs the key split of {split_rows} rows")
        stage_kwargs = {}
        if key_splits is None:
            stage_kb = SDPA_L1_STAGE_KB_H16 if _shape(sparse_query)[1] == SPARSE_HALF_TILE_HEADS else None
            stage_kwargs = self._sdpa_l1_stage_kwargs(rows, packed_kv_cache, kv_end, state, stage_kb=stage_kb)
            stage_kwargs["qk_start_dim"] = LOCAL_KV_WIDTH
        sparse_output = ttnn.transformer.sparse_sdpa(
            sparse_query,
            packed_kv_cache,
            sparse_indices,
            LOCAL_KV_WIDTH,
            kv_format=ttnn.transformer.SparseKVFormat.BF16,
            scale=HEAD_DIM**-0.5,
            k_chunk_size=ttnn.TILE_SIZE,
            compute_kernel_config=self.compute_config,
            num_key_splits=key_splits,
            **stage_kwargs,
        )
        _deallocate(sparse_query)
        return self._pad_live_output(sparse_output, pad_to)

    @staticmethod
    def _pad_live_output(live_output, pad_to: int | None):
        """sparse_sdpa's output padded with zero rows to ``pad_to`` rows (None, or already that many: as it is)."""

        live = _shape(live_output)[2]
        if pad_to is None or pad_to == live:
            return live_output
        padded = ttnn.pad(
            live_output, [(0, 0), (0, 0), (0, pad_to - live), (0, 0)], 0.0, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        _deallocate(live_output)
        return padded

    def _sdpa_l1_stage_kwargs(
        self, rows: int, packed_kv_cache, kv_end: int | None, state, *, stage_kb: int | None = None
    ) -> dict:
        """sparse_sdpa's ``kv_l1_stage_rows`` / ``kv_valid_rows`` keywords of a one-core-per-row call (empty: unstaged;
        ``stage_kb``: the per-core window, default ``SDPA_L1_STAGE_KB``)."""

        grid = self.mesh_device.compute_with_storage_grid_size()
        paged = state is not None and _qsa_state_paged(state)
        stage_rows, valid_rows = sdpa_l1_stage_window(
            rows,
            _shape(packed_kv_cache)[2],
            KV_ROW_WIDTH * 2,
            grid.x * grid.y,
            valid_end=kv_end,
            page_row=state.paged.page_table.page_row if paged else None,
            page_size=state.paged.paging.page_size if paged else None,
            stage_kb=stage_kb,
        )
        if stage_rows is None:
            return {}
        return {"kv_l1_stage_rows": stage_rows, "kv_valid_rows": valid_rows}

    @staticmethod
    def _local_attention_heads(sparse_output, rows: int):
        """sparse_sdpa's output -> the local heads' attention ``[1, Hq, rows, 256]`` ROW_MAJOR: group ``g``'s heads
        take the ``V_g`` columns; consumes ``sparse_output``."""

        if LOCAL_KV_HEADS == 1:
            local = ttnn.slice(
                sparse_output,
                (0, 0, 0, 0),
                (1, QUERY_HEADS_PER_DEVICE, rows, HEAD_DIM),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            _deallocate(sparse_output)
            return local
        groups = [
            ttnn.slice(
                sparse_output,
                (0, group * LOCAL_GROUP_QUERY_HEADS, 0, group * HEAD_DIM),
                (1, (group + 1) * LOCAL_GROUP_QUERY_HEADS, rows, (group + 1) * HEAD_DIM),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for group in range(LOCAL_KV_HEADS)
        ]
        _deallocate(sparse_output)
        local = ttnn.concat(groups, dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(*groups)
        return local

    def fused_gather_memory_config(self, rows: int):
        """Where this module's decode / verify / lanes gather of ``rows`` block rows (one tile) lands: the fused GR
        read's ``gather_into`` fills it there (``_gather_hidden`` takes it)."""

        return self.hidden_act_memory_config if TP_COLLECTIVES and 1 <= rows <= CHUNK_ROWS else None

    def _all_gather_hidden(self, hidden_sharded):
        _require_shape(hidden_sharded, (1, 1, 1, LOCAL_HIDDEN_SIZE), "QSA hidden input")
        self.mesh_contract.validate_tensor(hidden_sharded, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        # The gather writes the eight-core activation shard the index and main
        # projections read; the tensor stays allocated through the layer (20 KB
        # per core), as the GDN and MoE gathers do.
        full_hidden = _gather_hidden(hidden_sharded, self.hidden_act_memory_config)
        _require_shape(full_hidden, (1, 1, 1, HIDDEN_SIZE), "QSA hidden all-gather")
        self.mesh_contract.validate_tensor(full_hidden, placement=TensorPlacement.REPLICATED)
        return full_hidden

    def _index_projection(self, full_hidden, cos, sin):
        if self.weights.merged_only:
            index_q, raw_key = self._decode_projections(full_hidden, ("index_q", "index_k"))
        else:
            index_q_ws = ttnn.linear(
                full_hidden,
                self.weights.index_q,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.index_q_program_config,
                compute_kernel_config=self.projection_compute_config,
            )
            raw_key_ws = ttnn.linear(
                full_hidden,
                self.weights.index_k,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.index_program_config,
                compute_kernel_config=self.projection_compute_config,
            )
            index_q = ttnn.to_memory_config(index_q_ws, ttnn.DRAM_MEMORY_CONFIG)
            raw_key = ttnn.to_memory_config(raw_key_ws, ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(index_q_ws, raw_key_ws)
        self.mesh_contract.validate_tensor(index_q, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        self.mesh_contract.validate_tensor(raw_key, placement=TensorPlacement.REPLICATED)
        _require_shape(index_q, (1, 1, 1, INDEX_QUERY_HEADS_PER_DEVICE * INDEX_HEAD_DIM), "local index query")
        _require_shape(raw_key, (1, 1, 1, INDEX_HEAD_DIM), "raw index key")
        index_q = self._split_heads(index_q, INDEX_QUERY_HEADS_PER_DEVICE, INDEX_HEAD_DIM, 1)
        _retag_tensor(index_q, reference=full_hidden, shard_dim=1)

        normalized = ttnn.rms_norm(
            index_q,
            epsilon=self.rms_norm_eps,
            weight=self.weights.index_q_norm,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(index_q)
        rotated = apply_partial_rope_prefill(normalized, cos, sin, INDEX_QUERY_HEADS_PER_DEVICE, ROPE_DIM)
        _deallocate(normalized)
        _retag_tensor(rotated, reference=full_hidden, shard_dim=1)
        self.mesh_contract.validate_tensor(rotated, placement=TensorPlacement.HEAD_SHARDED, shard_dim=1)
        return rotated, raw_key

    def _append_raw_index_key(
        self,
        state: Qwen38TTNNQSAState,
        raw_key,
        *,
        block_start_cos,
        block_start_sin,
    ) -> tuple[Any | None, int, int]:
        count = state.raw_tail_count + 1
        if count == COMPRESS_RATIO:
            if block_start_cos is None or block_start_sin is None:
                raise ValueError("closing a four-token QSA index block requires RoPE cos/sin for its first token")
            self._validate_rope(block_start_cos, block_start_sin, "QSA block-start RoPE")
        if state.raw_index_tail is None:
            combined = raw_key
        else:
            combined = ttnn.concat([state.raw_index_tail, raw_key], dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(raw_key)
        _require_shape(combined, (1, 1, count, INDEX_HEAD_DIM), "appended raw index tail")
        self.mesh_contract.validate_tensor(combined, placement=TensorPlacement.REPLICATED)
        if count < COMPRESS_RATIO:
            return combined, count, state.compressed_blocks

        pooled = ttnn.mean(
            combined,
            dim=2,
            keepdim=True,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        normalized = ttnn.rms_norm(
            pooled,
            epsilon=self.rms_norm_eps,
            weight=self.weights.index_k_norm,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(pooled)
        rotated = apply_partial_rope_prefill(normalized, block_start_cos, block_start_sin, 1, ROPE_DIM)
        _deallocate(normalized)
        self.mesh_contract.validate_tensor(rotated, placement=TensorPlacement.REPLICATED)
        result = ttnn.update_cache(state.compressed_index_cache, rotated, state.compressed_blocks)
        if _tensor_key(result) != _tensor_key(state.compressed_index_cache):
            raise RuntimeError("compressed QSA index update was not in place")
        _deallocate(rotated, combined)
        return None, 0, state.compressed_blocks + 1

    def _main_projection(self, full_hidden, cos, sin):
        if self.weights.merged_only:
            qg, k, v = self._decode_projections(full_hidden, ("qg", "k", "v"))
        else:
            qg_ws = ttnn.linear(
                full_hidden,
                self.weights.qg,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.qg_program_config,
                compute_kernel_config=self.projection_compute_config,
            )
            k_ws = ttnn.linear(
                full_hidden,
                self.weights.k_pair_grouped,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.kv_program_config,
                compute_kernel_config=self.projection_compute_config,
            )
            v_ws = ttnn.linear(
                full_hidden,
                self.weights.v_pair_grouped,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.kv_program_config,
                compute_kernel_config=self.projection_compute_config,
            )
            qg = ttnn.to_memory_config(qg_ws, ttnn.DRAM_MEMORY_CONFIG)
            k = ttnn.to_memory_config(k_ws, ttnn.DRAM_MEMORY_CONFIG)
            v = ttnn.to_memory_config(v_ws, ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(qg_ws, k_ws, v_ws)
        self.mesh_contract.validate_tensor(qg, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        self.mesh_contract.validate_tensor(k, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=3)
        self.mesh_contract.validate_tensor(v, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=3)
        _require_shape(qg, (1, 1, 1, 2 * LOCAL_QUERY_WIDTH), "local QSA query/gate")
        _require_shape(k, (1, 1, 1, LOCAL_KV_WIDTH), "local pair-grouped K")
        _require_shape(v, (1, 1, 1, LOCAL_KV_WIDTH), "local pair-grouped V")

        # One head per tile row: the [q_h | gate_h] pairs land as [1, heads, 1,
        # 512] (one tiled-reshape program) and the two tile-aligned last-dim
        # slices are q and gate in the [1, heads, 1, 256] shape the norm, RoPE
        # and gate multiply take; no transposes.
        qg_heads = ttnn.reshape(qg, (1, QUERY_HEADS_PER_DEVICE, 1, 2 * HEAD_DIM))
        _deallocate(qg)
        _retag_tensor(qg_heads, reference=full_hidden, shard_dim=1)
        q = ttnn.slice(
            qg_heads,
            (0, 0, 0, 0),
            (1, QUERY_HEADS_PER_DEVICE, 1, HEAD_DIM),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        gate = ttnn.slice(
            qg_heads,
            (0, 0, 0, HEAD_DIM),
            (1, QUERY_HEADS_PER_DEVICE, 1, 2 * HEAD_DIM),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        if _tensor_key(qg_heads) in (_tensor_key(q), _tensor_key(gate)):
            raise RuntimeError("QSA query/gate half slice returned its input; expected two copies")
        _deallocate(qg_heads)
        _retag_tensor(q, reference=full_hidden, shard_dim=1)
        _retag_tensor(gate, reference=full_hidden, shard_dim=1)

        _retag_tensor(k, reference=full_hidden, shard_dim=1)
        _retag_tensor(v, reference=full_hidden, shard_dim=1)

        q_norm = ttnn.rms_norm(
            q,
            epsilon=self.rms_norm_eps,
            weight=self.weights.q_norm,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(q)
        k_rotated = self._normed_rotated_keys(k, cos, sin, 1, full_hidden)
        q_rotated = apply_partial_rope_prefill(q_norm, cos, sin, QUERY_HEADS_PER_DEVICE, ROPE_DIM)
        _deallocate(q_norm)
        _retag_tensor(q_rotated, reference=full_hidden, shard_dim=1)
        for value in (k_rotated, v):
            self.mesh_contract.validate_tensor(value, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=1)
        return q_rotated, gate, k_rotated, v

    def _append_packed_kv(
        self,
        state: Qwen38TTNNQSAState,
        key,
        value,
    ) -> tuple[Any, bool]:
        packed_tiled = ttnn.concat([value, key], dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(value, key)
        _retag_tensor(packed_tiled, reference=state.packed_kv_cache, shard_dim=1)
        packed = ttnn.to_layout(packed_tiled, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(packed_tiled)
        _retag_tensor(packed, reference=state.packed_kv_cache, shard_dim=1)
        _require_shape(packed, (1, 1, 1, KV_ROW_WIDTH), "current packed QSA KV")

        row = state.next_position % CACHE_WRITE_ROWS
        pieces = []
        temporaries = []
        if row:
            prefix = ttnn.slice(
                state.kv_staging,
                (0, 0, 0, 0),
                (1, 1, row, KV_ROW_WIDTH),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            pieces.append(prefix)
            temporaries.append(prefix)
        pieces.append(packed)
        if row + 1 < CACHE_WRITE_ROWS:
            suffix = ttnn.slice(
                state.kv_staging,
                (0, 0, row + 1, 0),
                (1, 1, CACHE_WRITE_ROWS, KV_ROW_WIDTH),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            pieces.append(suffix)
            temporaries.append(suffix)
        stage = pieces[0] if len(pieces) == 1 else ttnn.concat(pieces, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(*temporaries)
        if _tensor_key(stage) != _tensor_key(packed):
            _deallocate(packed)
        _retag_tensor(stage, reference=state.packed_kv_cache, shard_dim=1)
        _require_shape(stage, (1, 1, CACHE_WRITE_ROWS, KV_ROW_WIDTH), "filled QSA KV staging")
        self.mesh_contract.validate_tensor(stage, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=1)

        block_start = state.next_position - row
        result = ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            state.packed_kv_cache,
            stage,
            0,  # slot_idx
            0,  # layer_idx inside this one-layer cache
            1,  # num_layers
            block_start,
            STAGING_AXIS,
        )
        if _tensor_key(result) != _tensor_key(state.packed_kv_cache):
            raise RuntimeError("row-major QSA KV update was not in place")

        if row + 1 == CACHE_WRITE_ROWS:
            _deallocate(stage)
            next_stage = self._take_next_kv_staging()
            return next_stage, True
        return stage, True

    def _front_padded_query(self, index_query, query_row: int):
        # Device TILE padding only permits trailing padding.  Stage through
        # ROW_MAJOR, whose device pad path supports the exact front placement,
        # then restore TILE for indexer_score_dsa.  One pad program per row.
        query_row_major = ttnn.to_layout(
            index_query,
            ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _retag_tensor(query_row_major, reference=index_query, shard_dim=1)
        query_padded_row_major = ttnn.pad(
            query_row_major,
            [(0, 0), (0, 0), (query_row, ttnn.TILE_SIZE - query_row - 1), (0, 0)],
            0.0,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _deallocate(query_row_major)
        query_padded = ttnn.to_layout(
            query_padded_row_major,
            ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _deallocate(query_padded_row_major)
        _retag_tensor(query_padded, reference=index_query, shard_dim=1)
        return query_padded

    def _score_complete_blocks(self, index_query, state: Qwen38TTNNQSAState, complete_blocks: int):
        if not 1 <= complete_blocks <= self.allocated_compressed_blocks:
            raise ValueError(f"complete QSA block count is invalid: {complete_blocks}")
        valid_padded = math.ceil(complete_blocks / ttnn.TILE_SIZE) * ttnn.TILE_SIZE
        query_view = valid_padded + ttnn.TILE_SIZE <= self.allocated_compressed_blocks
        if query_view:
            # The query's own tile as the 32-row logical shape the kernel validates (a buffer view). With the query in
            # row 0 its causal diagonal tile is the one past every complete block, so the window ends one tile later;
            # every kernel stage is per element or per row, so rows 1-31 do not affect row 0's scores.
            query_row = 0
            chunk_start = valid_padded
            kv_len = valid_padded + ttnn.TILE_SIZE
            tile_shape = ttnn.Shape((1, INDEX_QUERY_HEADS_PER_DEVICE, ttnn.TILE_SIZE, INDEX_HEAD_DIM))
            query_tile = ttnn.reshape(index_query, tile_shape, tile_shape)
            _retag_tensor(query_tile, reference=index_query, shard_dim=1)
        else:
            # No tile past the last cache row: front-pad the query into its
            # causal row of the final chunk instead.
            chunk_start = valid_padded - ttnn.TILE_SIZE
            kv_len = valid_padded
            query_row = complete_blocks - 1 - chunk_start
            query_tile = self._front_padded_query(index_query, query_row)
        _require_shape(
            query_tile,
            (1, INDEX_QUERY_HEADS_PER_DEVICE, ttnn.TILE_SIZE, INDEX_HEAD_DIM),
            "tile-padded index query",
        )
        local_scores = ttnn.experimental.indexer_score_dsa(
            query_tile,
            state.compressed_index_cache,
            self.index_gate,
            chunk_start_idx=chunk_start,
            compute_kernel_config=self.indexer_compute_config,
            kv_len=kv_len,
            # Q is sharded in heads, not sequence.  Naming the size-one mesh
            # axis gives every TP coordinate the same causal query position;
            # [] would incorrectly add the flat TP rank to that position.
            seq_shard_axes=[STAGING_AXIS],
        )
        if not query_view:
            _deallocate(query_tile)
        score_row = ttnn.slice(
            local_scores,
            (0, 0, query_row, 0),
            (1, 1, query_row + 1, self.allocated_compressed_blocks),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _deallocate(local_scores)
        self.mesh_contract.mark_local_partial(
            score_row,
            replicated_reference=state.compressed_index_cache,
            expected_shape=(1, 1, 1, self.allocated_compressed_blocks),
        )
        scores = _sum_over_tp(score_row, self.collective_topology)
        self.mesh_contract.validate_tensor(scores, placement=TensorPlacement.REPLICATED)
        # All BLOCK_TOPK slots are expanded at fixed width; slots past the
        # selected count (top-k sentinels below the valid length) are masked
        # out of every row built from the result, so no per-position slice.
        block_ids_rm = ttnn.experimental.topk_large_indices(
            scores,
            k=BLOCK_TOPK,
            valid_length=complete_blocks,
        )
        _deallocate(scores)
        if block_ids_rm.dtype != ttnn.uint32:
            raise RuntimeError("topk_large_indices must return UINT32 block IDs")
        if block_ids_rm.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError("topk_large_indices must return ROW_MAJOR block IDs")
        _require_shape(block_ids_rm, (1, 1, 1, BLOCK_TOPK), "top-k QSA block IDs")

        starts = ttnn.bitwise_left_shift(block_ids_rm, 2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(block_ids_rm)
        # Four copies of every start: two half-budget ROW_MAJOR gathers (see
        # EXPANSION_GATHER_WIDTH) and one aligned concat; a UINT32 last-dim
        # repeat_interleave is not codegen-eligible and lowers to eight ops.
        halves = [
            ttnn.gather(starts, 3, rep_index, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            for rep_index in (self.rep_index_lo, self.rep_index_hi)
        ]
        _deallocate(starts)
        repeated = ttnn.concat(halves, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(*halves)
        expanded = ttnn.add(repeated, self.block_offsets, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(repeated)
        _require_shape(expanded, (1, 1, 1, TOKEN_BUDGET), "expanded QSA complete-block indices")
        if expanded.dtype != ttnn.uint32 or expanded.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError("expanded QSA indices must remain UINT32 ROW_MAJOR")
        self.mesh_contract.validate_tensor(expanded, placement=TensorPlacement.REPLICATED)
        return expanded, min(BLOCK_TOPK, complete_blocks) * COMPRESS_RATIO

    def _materialize_selection(
        self,
        *,
        state: Qwen38TTNNQSAState,
        source_view_id: int,
        source_position: int,
        tail_start: int,
        complete_indices,
        complete_token_count: int,
        owns_complete_indices: bool,
    ) -> Qwen38TTNNQSASelection:
        context_length = state.next_position + 1
        if not 0 <= tail_start <= context_length:
            raise ValueError(f"QSA tail start {tail_start} is outside context length {context_length}")
        if complete_token_count % COMPRESS_RATIO or not 0 <= complete_token_count <= TOKEN_BUDGET:
            raise ValueError(f"invalid complete-token selection count {complete_token_count}")
        if (complete_indices is None) != (complete_token_count == 0):
            raise ValueError("complete QSA index tensor/count disagree")
        if owns_complete_indices and complete_indices is None:
            raise ValueError("an empty QSA complete-block selection cannot own an index tensor")
        if complete_indices is None:
            if tail_start:
                raise ValueError("a QSA selection without scored blocks must start its tail at token 0")
            valid_count = context_length
        else:
            _require_shape(complete_indices, (1, 1, 1, TOKEN_BUDGET), "reused complete QSA indices")
            if complete_indices.dtype != ttnn.uint32 or complete_indices.layout != ttnn.ROW_MAJOR_LAYOUT:
                raise RuntimeError("reused complete QSA indices must be UINT32 ROW_MAJOR")
            self.mesh_contract.validate_tensor(complete_indices, placement=TensorPlacement.REPLICATED)
            tail_count = context_length - tail_start
            if tail_count > MAX_REUSE_TAIL:
                raise ValueError(f"reused QSA tail has {tail_count} tokens; at most {MAX_REUSE_TAIL} are admitted")
            valid_count = complete_token_count + tail_count
        if valid_count <= 0 or valid_count > MAX_SELECTED_TOKENS:
            raise RuntimeError(f"materialized QSA selection has invalid length {valid_count}")

        if complete_indices is None:
            # Every causal token, natural order: the per-token shared row.
            sparse_indices = self._natural_row(context_length)
        else:
            # [expanded | sentinel_pad] masked to the selected slots, then the tail ids and sentinels OR'd in: three ops
            # per layer, the two mask rows built once per token, with no unaligned concat pieces.
            keep, tail_sentinel = self._template_masks(complete_token_count, tail_start, valid_count)
            template = ttnn.concat([complete_indices, self.sentinel_pad], dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            kept = ttnn.bitwise_and(template, keep, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(template)
            sparse_indices = ttnn.bitwise_or(kept, tail_sentinel, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(kept)
        _require_shape(
            sparse_indices,
            (1, 1, 1, SPARSE_INDEX_CAPACITY),
            "padded QSA sparse indices",
        )
        if sparse_indices.dtype != ttnn.uint32 or sparse_indices.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError("sparse QSA indices must be UINT32 ROW_MAJOR")
        self.mesh_contract.validate_tensor(sparse_indices, placement=TensorPlacement.REPLICATED)
        return Qwen38TTNNQSASelection(
            layer_index=self.layer_index,
            epoch=state.epoch,
            source_view_id=source_view_id,
            source_position=source_position,
            tail_start=tail_start,
            complete_indices=complete_indices,
            complete_token_count=complete_token_count,
            owns_complete_indices=owns_complete_indices,
            sparse_indices=sparse_indices,
            valid_token_count=valid_count,
            owns_sparse_indices=complete_indices is not None,
        )

    def _select(
        self,
        index_query,
        state: Qwen38TTNNQSAState,
        complete_blocks: int,
        reuse_selection: Qwen38TTNNQSASelection | None,
    ) -> Qwen38TTNNQSASelection:
        if reuse_selection is not None:
            self._validate_reuse_selection(reuse_selection, state)
            return self._materialize_selection(
                state=state,
                source_view_id=reuse_selection.source_view_id,
                source_position=reuse_selection.source_position,
                tail_start=reuse_selection.tail_start,
                complete_indices=reuse_selection.complete_indices,
                complete_token_count=reuse_selection.complete_token_count,
                owns_complete_indices=False,
            )

        if qsa_natural_row_regime(complete_blocks, regime_split=self.regime_split):
            complete_indices, complete_token_count, tail_start = None, 0, 0
        else:
            complete_indices, complete_token_count = self._score_complete_blocks(index_query, state, complete_blocks)
            tail_start = complete_blocks * COMPRESS_RATIO
        return self._materialize_selection(
            state=state,
            source_view_id=state.view_id,
            source_position=state.next_position,
            tail_start=tail_start,
            complete_indices=complete_indices,
            complete_token_count=complete_token_count,
            owns_complete_indices=complete_indices is not None,
        )

    def _sparse_value_attention(self, query, gate, sparse_indices, state):
        # q = [zeros | Q at its group's K columns] per local head (tile-aligned concats), untilized, then the zero heads
        # appended in ROW_MAJOR (_sparse_query); every local head's output from its group's V columns.
        sparse_query = self._sparse_query(query, self.zero_value_half, 1, state.packed_kv_cache)
        sparse_output = self._sparse_sdpa(sparse_query, state.packed_kv_cache, sparse_indices)
        local = self._local_attention_heads(sparse_output, 1)
        local_tiled = ttnn.to_layout(local, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(local)
        _retag_tensor(local_tiled, reference=gate, shard_dim=1)
        activated_gate = ttnn.sigmoid(gate, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        gated = ttnn.mul(local_tiled, activated_gate, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(local_tiled, activated_gate, gate)
        # Head-major flatten: the [1, heads, 1, 256] row-major order is the [1, 1, 1, 1536] row, so one tiled-reshape
        # program does it.
        local_flat = ttnn.reshape(gated, (1, 1, 1, LOCAL_QUERY_WIDTH))
        if not same_buffer(local_flat, gated):  # never free a view's source
            _deallocate(gated)
        _retag_tensor(local_flat, reference=state.packed_kv_cache, shard_dim=3)
        self.mesh_contract.validate_tensor(local_flat, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        return local_flat

    def forward_decode(
        self,
        hidden_sharded,
        state: Qwen38TTNNQSAState,
        *,
        cos,
        sin,
        block_start_cos=None,
        block_start_sin=None,
        position: int | None = None,
        reuse_selection: Qwen38TTNNQSASelection | None = None,
        retain_input_state: bool = False,
    ) -> Qwen38TTNNQSAResult:
        """Decode one global token and return a rollback-capable next state.

        ``reuse_selection`` freezes the selected complete blocks.  The module
        appends every causal token from that selection's ``tail_start`` through
        this call's position, which is the required four-step MTP reuse rule.
        """

        self._validate_state(state)
        if state.next_position == self.allocated_context:
            raise ValueError(
                f"QSA cache is full at allocated context {self.allocated_context}; "
                f"semantic model limit remains {MAX_CONTEXT}"
            )
        if state.view_id in self._protected_views and not retain_input_state:
            raise RuntimeError(
                "protected QSA checkpoint cannot be consumed; pass retain_input_state=True for the first branch step"
            )
        if retain_input_state:
            if state.view_id not in self._protected_views:
                raise RuntimeError("retaining QSA input state requires checkpoint_state(state) first")
            epoch_views = {view_id for view_id, epoch in self._live_views.items() if epoch == state.epoch}
            if epoch_views != {state.view_id}:
                raise RuntimeError(
                    "a QSA checkpoint can start only one live branch; "
                    f"epoch {state.epoch} already has views {sorted(epoch_views)}"
                )
        if reuse_selection is not None:
            # Validate provenance/topology before mutating either append-only
            # cache, so a malformed external selection fails without changing
            # the recoverable state.
            self._validate_reuse_selection(reuse_selection, state)
        actual_position = state.next_position if position is None else position
        if actual_position != state.next_position:
            raise ValueError(
                f"QSA decode position {actual_position} does not match state position {state.next_position}"
            )
        self._validate_rope(cos, sin, "QSA current RoPE")

        full_hidden = self._all_gather_hidden(hidden_sharded)
        index_query, raw_key = self._index_projection(full_hidden, cos, sin)
        next_raw_tail, next_raw_count, next_compressed_blocks = self._append_raw_index_key(
            state,
            raw_key,
            block_start_cos=block_start_cos,
            block_start_sin=block_start_sin,
        )

        # Selection observes the just-appended key.  A temporary metadata view
        # exposes that new logical length while retaining the same caches/stage.
        selection_state = Qwen38TTNNQSAState(
            layer_index=state.layer_index,
            epoch=state.epoch,
            view_id=state.view_id,
            next_position=state.next_position,
            compressed_blocks=next_compressed_blocks,
            raw_tail_count=next_raw_count,
            raw_index_tail=next_raw_tail,
            packed_kv_cache=state.packed_kv_cache,
            compressed_index_cache=state.compressed_index_cache,
            kv_staging=state.kv_staging,
            kv_staging_owned=state.kv_staging_owned,
        )
        selection = self._select(index_query, selection_state, next_compressed_blocks, reuse_selection)
        _deallocate(index_query)

        query, gate, key, value = self._main_projection(full_hidden, cos, sin)
        next_staging, next_staging_owned = self._append_packed_kv(state, key, value)
        local_attention = self._sparse_value_attention(query, gate, selection.sparse_indices, state)
        attention_ws = ttnn.to_memory_config(local_attention, self.out_act_memory_config)
        _deallocate(local_attention)
        local_partial_ws = ttnn.linear(
            attention_ws,
            self.weights.out,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.out_program_config,
            compute_kernel_config=self.projection_compute_config,
        )
        _deallocate(attention_ws)
        local_partial = ttnn.to_memory_config(local_partial_ws, ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(local_partial_ws)
        # FP32 reduce-scatter of the BF16 partials, one BF16 rounding (the identity at TP1)
        output = self._scatter_output(local_partial, full_hidden, 1)
        _require_shape(output, (1, 1, 1, LOCAL_HIDDEN_SIZE), "QSA output projection")
        if output.dtype != ttnn.bfloat16:
            raise RuntimeError(f"QSA output projection must return BF16, got {tensor_metadata(output)}")
        self.mesh_contract.validate_tensor(output, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        _deallocate(full_hidden)

        next_view_id = self._allocate_view_id(state.epoch)
        if reuse_selection is None:
            selection = replace(selection, source_view_id=next_view_id)
        next_state = Qwen38TTNNQSAState(
            layer_index=self.layer_index,
            epoch=state.epoch,
            view_id=next_view_id,
            next_position=state.next_position + 1,
            compressed_blocks=next_compressed_blocks,
            raw_tail_count=next_raw_count,
            raw_index_tail=next_raw_tail,
            packed_kv_cache=state.packed_kv_cache,
            compressed_index_cache=state.compressed_index_cache,
            kv_staging=next_staging,
            kv_staging_owned=next_staging_owned,
            last_selection=selection,
        )
        if not retain_input_state:
            next_state, preserve_complete = self._transfer_complete_selection(state, next_state)
            self._consume_view(state, preserve_complete=preserve_complete)
            selection = next_state.last_selection
        return Qwen38TTNNQSAResult(output, next_state, selection)

    # ------------------------------------------------------------------ paged generic state (M4 W16b, qsa_paged)
    # A paged generic state's caches are the layer's pools; every logical row the flat body would touch goes through the
    # chain's page table (row 0 = the request: the B=1 chain fills all 32 rows).  The fused programs take the table
    # (their PAGED forms), the composed chains a translation step; the lanes' states are never paged here (W14b).

    def _generic_paged(self, state) -> bool:
        """A paged generic state (M4 W16b); False for the flat generic state and every lane state."""

        return _qsa_state_paged(state)

    def _scatter_kv_rows_paged(self, state, rows_rm, block_start, *, rows: int = CACHE_WRITE_ROWS) -> None:
        """The paged form of the flat cache's ``update_padded_kv_cache``: ``rows`` ROW_MAJOR KV rows into the pool from
        the logical row on device in ``block_start`` (uint32 [1, 1, 1, 1], a multiple of 32) by ``kv_page_scatter``
        (32-row groups through table row 0; a write that crosses a page end is split there)."""

        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_pages

        qsa_pages.kv_page_scatter(
            rows_rm,
            state.packed_kv_cache,
            state.paged.page_table.tensor,
            rows=rows,
            page_size=state.paged.paging.page_size,
            position=block_start,
        )

    def _write_compressed_index_generic(
        self,
        state: Qwen38TTNNQSAGenericState,
        raw_key,
        position: Qwen38TTNNQSAPositionInputs,
        block_start_cos,
        block_start_sin,
    ) -> None:
        # Ring slot P % 4 <- raw key (exact one-hot select, in place).
        kept = ttnn.multiply(state.raw_key_ring, position.ring_keep, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        placed = ttnn.multiply(raw_key, position.ring_hit, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(raw_key)
        _require_shape(placed, (1, 1, CACHE_WRITE_ROWS, INDEX_HEAD_DIM), "placed raw index key")
        ring = ttnn.add(kept, placed, output_tensor=state.raw_key_ring, fast_and_approximate_mode=False)
        if _tensor_key(ring) != _tensor_key(state.raw_key_ring):
            raise RuntimeError("raw QSA index key ring update was not in place")
        _deallocate(kept, placed)

        # Rows 4-31 are exactly zero, so the 1/4-scaled sum over 32 rows is the four-row block mean. The entry is only
        # complete (and unmasked) at P % 4 == 3; earlier writes of the same block are finite garbage hidden by
        # indexer_neg_mask.
        pooled = ttnn.sum(
            state.raw_key_ring,
            dim=2,
            keepdim=True,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
            scalar=1.0 / COMPRESS_RATIO,
        )
        _require_shape(pooled, (1, 1, 1, INDEX_HEAD_DIM), "pooled raw index key")
        normalized = ttnn.rms_norm(
            pooled,
            epsilon=self.rms_norm_eps,
            weight=self.weights.index_k_norm,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(pooled)
        rotated = apply_partial_rope_prefill(normalized, block_start_cos, block_start_sin, 1, ROPE_DIM)
        _deallocate(normalized)
        self.mesh_contract.validate_tensor(rotated, placement=TensorPlacement.REPLICATED)
        rotated_sharded = ttnn.to_memory_config(rotated, self.compressed_row_memory_config)
        _deallocate(rotated)
        result = ttnn.experimental.paged_update_cache(
            state.compressed_index_cache,
            rotated_sharded,
            update_idxs_tensor=position.block_index_i32,
            **_paged_table_kwargs(state),
        )
        if _tensor_key(result) != _tensor_key(state.compressed_index_cache):
            raise RuntimeError("compressed QSA index update was not in place")
        _deallocate(rotated_sharded)

    def _project_merged(self, full_hidden):
        """The served fused path's five K = 2560 projections of one token as one DRAM-sharded linear against
        ``weights.projections``: the [1, 1, 1, PROJECTIONS_WIDTH] L1 width shard whose column windows
        (PROJECTION_FIRST_TILE) the fused tails read by first tile; :meth:`_sparse_value_attention_fused` releases it.
        The separate linears' program (in0_block_w 5, the same K accumulation per column), one reader per bank."""

        return ttnn.linear(
            full_hidden,
            self.weights.projections,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.proj_program_config,
            compute_kernel_config=self.projection_compute_config,
        )

    def _index_tail_step(
        self,
        full_hidden,
        cos,
        sin,
        block_start_cos,
        block_start_sin,
        state,
        position,
        projections=None,
        *,
        rows: int = 1,
    ):
        """The index linears, then the fused index tail (ttnn/fused/qsa_block.index_tail) in place of the chain.

        With ``projections`` (the merged shard of :meth:`_project_merged`) the linears do not run and the tail reads its
        windows of that shard. ``rows`` is the row tile's valid rows: 1 for the decode step, B for the lanes.
        """

        owned_merged = None
        if projections is None and self.weights.merged_only:
            projections = owned_merged = self._project_merged(full_hidden)
        if projections is None:
            index_q_ws = ttnn.linear(
                full_hidden,
                self.weights.index_q,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.index_q_program_config,  # TP4: index_program_config's values (one head)
                compute_kernel_config=self.projection_compute_config,
            )
            raw_key_ws = ttnn.linear(
                full_hidden,
                self.weights.index_k,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.index_program_config,
                compute_kernel_config=self.projection_compute_config,
            )
            index_q_first = index_k_first = 0
        else:
            index_q_ws = raw_key_ws = projections
            index_q_first, index_k_first = PROJECTION_FIRST_TILE["index_q"], PROJECTION_FIRST_TILE["index_k"]
        rotated = self._index_tail_fused(
            index_q_ws,
            raw_key_ws,
            position,
            self.weights.index_q_norm,
            self.weights.index_k_norm,
            cos,
            sin,
            block_start_cos,
            block_start_sin,
            state.raw_key_ring,
            state.compressed_index_cache,
            index_q_first=index_q_first,
            index_k_first=index_k_first,
            **_paged_kwargs(state),
        )
        _deallocate(owned_merged)
        if projections is None:
            _deallocate(index_q_ws, raw_key_ws)
        _require_shape(rotated, (1, INDEX_QUERY_HEADS_PER_DEVICE, rows, INDEX_HEAD_DIM), "fused local index query")
        _retag_tensor(rotated, reference=full_hidden, shard_dim=1)
        self.mesh_contract.validate_tensor(rotated, placement=TensorPlacement.HEAD_SHARDED, shard_dim=1)
        return rotated

    def _score_blocks_fused(self, index_query, state: Qwen38TTNNQSAGenericState, position: Qwen38TTNNQSAPositionInputs):
        """:meth:`_score_blocks_generic` with the all-reduce split into its all-gather (the collective stays) and the
        fused merge (ttnn/fused/qsa_block.score_merge: the composite's moreh_sum order, then the mask add)."""

        tile_shape = ttnn.Shape((1, INDEX_QUERY_HEADS_PER_DEVICE, ttnn.TILE_SIZE, INDEX_HEAD_DIM))
        query_tile = ttnn.reshape(index_query, tile_shape, tile_shape)
        _retag_tensor(query_tile, reference=index_query, shard_dim=1)
        local_scores = ttnn.experimental.indexer_score_dsa(
            query_tile,
            state.compressed_index_cache,
            self.index_gate,
            chunk_start_idx=self.indexer_chunk_start,
            compute_kernel_config=self.indexer_compute_config,
            seq_shard_axes=[STAGING_AXIS],
            **_indexer_bound(position.topk_valid_length),
            **_paged_indexer_kwargs(state, self.allocated_compressed_blocks),
        )
        score_row = ttnn.slice(
            local_scores,
            (0, 0, 0, 0),
            (1, 1, 1, self.allocated_compressed_blocks),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _deallocate(local_scores)
        self.mesh_contract.mark_local_partial(
            score_row,
            replicated_reference=state.compressed_index_cache,
            expected_shape=(1, 1, 1, self.allocated_compressed_blocks),
        )
        # the row as 2 KB pages: ttnn.all_gather's kernels refuse a page of 65,536 bytes or more (the whole row at a
        # 131072-token context); device d's page c lands at gathered page d * pages + c, which the fused merge reads
        pages = self.allocated_compressed_blocks // SCORE_GATHER_PAGE
        paged = ttnn.reshape(score_row, (1, 1, pages, SCORE_GATHER_PAGE))
        _deallocate(score_row)
        gathered = ttnn.all_gather(
            paged,
            dim=2,
            cluster_axis=TP_AXIS,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _deallocate(paged)
        _require_shape(gathered, (1, 1, TP_SIZE * pages, SCORE_GATHER_PAGE), "gathered QSA block score pages")
        masked = self._score_merge_fused(gathered, position.indexer_neg_mask)
        _deallocate(gathered)
        # generic_op leaves the allocation's topology: stamp the placement the chain's add would have given it
        _retag_tensor(masked, reference=state.compressed_index_cache, shard_dim=None)
        self.mesh_contract.validate_tensor(masked, placement=TensorPlacement.REPLICATED)
        _require_shape(masked, (1, 1, 1, self.allocated_compressed_blocks), "masked QSA block scores")
        return masked

    def _materialize_row_fused(
        self, masked_scores, position, *, rows: int = 1, block_offsets=None, lanes: bool = False, state=None
    ):
        """The top-k, then the fused selection row (ttnn/fused/qsa_block.selection_row) in place of the integer chain
        of :meth:`_materialize_row_generic`.  ``rows`` valid rows; ``block_offsets`` the offsets row(s) the expanded
        ids take (the module's one row by default; the lanes pass their per-lane rows, row u = offsets + u * C)."""

        if lanes and getattr(position, "topk_valid_lengths", ()):
            # LANES_AS_DECODE: lane u's row is searched as its own 1-row step searches it (its bound, 1-row splits)
            row_ids = []
            for lane in range(rows):
                row = ttnn.slice(
                    masked_scores,
                    (0, 0, lane, 0),
                    (1, 1, lane + 1, self.allocated_compressed_blocks),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                row_ids.append(
                    ttnn.experimental.topk_large_indices(
                        row,
                        k=BLOCK_TOPK,
                        num_row_splits=self._topk_row_splits(1),
                        **_topk_bound(position.topk_valid_lengths[lane]),
                    )
                )
                _deallocate(row)
            block_ids = (
                row_ids[0] if rows == 1 else ttnn.concat(row_ids, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            )
            if rows > 1:
                _deallocate(*row_ids)
        else:
            block_ids = ttnn.experimental.topk_large_indices(
                masked_scores,
                k=BLOCK_TOPK,
                num_row_splits=self._topk_row_splits(rows, lanes=lanes),
                **_topk_bound(position.topk_valid_length),
            )
        _deallocate(masked_scores)
        _require_shape(block_ids, (1, 1, rows, BLOCK_TOPK), "top-k QSA block IDs")
        sparse_indices = self._selection_row_fused(
            block_ids,
            self.sentinel_pad,
            self.block_offsets if block_offsets is None else block_offsets,
            position.row_keep_bits,
            position.row_fill,
            **_paged_kwargs(state),
            # M4 W14b: a paged lane state's row r is lane r's table row
            **({"table_step": 1} if lanes and _qsa_state_paged(state) else {}),
        )
        _deallocate(block_ids)
        _require_shape(sparse_indices, (1, 1, rows, SPARSE_INDEX_CAPACITY), "fused QSA sparse indices")
        _retag_tensor(sparse_indices, reference=self.sentinel_pad, shard_dim=None)
        self.mesh_contract.validate_tensor(sparse_indices, placement=TensorPlacement.REPLICATED)
        return sparse_indices

    def _main_tail_step(
        self, full_hidden, cos, sin, state, position, projections=None, *, rows: int = 1, lane_rows: int = 0
    ):
        """The three main linears, then the fused main tail (ttnn/fused/qsa_block.main_tail) in place of the chain.

        Returns the sparse query and the qg shard (released by the post-attention program). With ``projections`` the
        linears do not run and the merged shard is returned as the qg shard. ``lane_rows`` is the KV rows per lane of a
        lane state's flat cache (lane u's block lands at ``u * lane_rows + (P_u & ~31)``; 0 for the 1-row cache).
        """

        if projections is None and self.weights.merged_only:
            # the returned qg shard would be the merged one, whose qg window only the caller can pass on
            raise ValueError("a merged-only QSA container's fused main tail needs the caller's merged shard")
        if projections is None:
            qg_ws = ttnn.linear(
                full_hidden,
                self.weights.qg,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.qg_program_config,
                compute_kernel_config=self.projection_compute_config,
            )
            k_ws = ttnn.linear(
                full_hidden,
                self.weights.k_pair_grouped,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.kv_program_config,
                compute_kernel_config=self.projection_compute_config,
            )
            v_ws = ttnn.linear(
                full_hidden,
                self.weights.v_pair_grouped,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.kv_program_config,
                compute_kernel_config=self.projection_compute_config,
            )
            qg_first = k_first = v_first = 0
        else:
            qg_ws = k_ws = v_ws = projections
            qg_first, k_first, v_first = (PROJECTION_FIRST_TILE[name] for name in ("qg", "k", "v"))
        sparse_query = self._main_tail_fused(
            qg_ws,
            k_ws,
            v_ws,
            position,
            self.weights.q_norm,
            self.weights.k_norm,
            cos,
            sin,
            state.kv_staging,
            state.packed_kv_cache,
            lane_rows=lane_rows,
            qg_first=qg_first,
            k_first=k_first,
            v_first=v_first,
            **_paged_kwargs(state),
        )
        if projections is None:
            _deallocate(k_ws, v_ws)
        _require_shape(sparse_query, (1, SPARSE_QUERY_HEADS, rows, KV_ROW_WIDTH), "fused padded sparse QSA query")
        _retag_tensor(sparse_query, reference=state.packed_kv_cache, shard_dim=1)
        return sparse_query, qg_ws

    def _sparse_value_attention_fused(
        self, sparse_query, qg_ws, sparse_indices, state, *, qg_first: int = 0, rows: int = 1, lanes: bool = False
    ):
        """sparse_sdpa on the fused query, then the fused post-attention (ttnn/fused/qsa_block.post_attention) straight
        into the out-projection's activation shard; the chain's tail of :meth:`_sparse_value_attention`.  ``qg_first``
        is the first tile of the qg projection in ``qg_ws`` (its window of the merged shard, which this releases as the
        last consumer)."""

        sparse_output = ttnn.transformer.sparse_sdpa(
            sparse_query,
            state.packed_kv_cache,
            sparse_indices,
            LOCAL_KV_WIDTH,  # every local group's V columns (HEAD_DIM at one K/V head)
            kv_format=ttnn.transformer.SparseKVFormat.BF16,
            scale=HEAD_DIM**-0.5,
            k_chunk_size=ttnn.TILE_SIZE,
            compute_kernel_config=self.compute_config,
            # the lanes deal each row's keys as its 1-row step does (W14a: rows bitwise the 1-row steps)
            num_key_splits=sdpa_key_splits(1 if lanes and LANES_AS_DECODE else rows, self._sdpa_role(rows, lanes=lanes)),
        )
        _deallocate(sparse_query)
        attention_ws = self._post_attention_fused(
            sparse_output, qg_ws, memory_config=self.out_act_memory_config, qg_first=qg_first
        )
        _deallocate(sparse_output, qg_ws)
        _require_shape(attention_ws, (1, 1, rows, LOCAL_QUERY_WIDTH), "fused gated QSA attention")
        _retag_tensor(attention_ws, reference=state.packed_kv_cache, shard_dim=3)
        return attention_ws

    def _project_output_fused(self, local_attention, full_hidden, *, rows: int = 1):
        """:meth:`_project_output` with the fused widen (ttnn/fused/qsa_block.widen_partial) for the reduce_scatter's
        fp32 input when it is on, and no activation move when the input already sits in the out-projection's shard.
        ``rows`` valid rows of the tile (1 for the decode step, B for the lanes)."""

        if local_attention.memory_config() == self.out_act_memory_config:
            attention_ws = local_attention
        else:
            attention_ws = ttnn.to_memory_config(local_attention, self.out_act_memory_config)
            _deallocate(local_attention)
        local_partial_ws = ttnn.linear(
            attention_ws,
            self.weights.out,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.out_program_config,
            compute_kernel_config=self.projection_compute_config,
        )
        _deallocate(attention_ws)
        if self._widen_partial_fused is not None:
            local_partial_fp32 = self._widen_partial_fused(local_partial_ws)
            _deallocate(local_partial_ws)
            output = self._scatter_fp32_partial(local_partial_fp32, full_hidden, rows)
        else:
            local_partial = ttnn.to_memory_config(local_partial_ws, ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(local_partial_ws)
            output = self._scatter_output(local_partial, full_hidden, rows)
        _require_shape(output, (1, 1, rows, LOCAL_HIDDEN_SIZE), "QSA output projection")
        self.mesh_contract.validate_tensor(output, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        return output

    def _score_blocks_generic(
        self, index_query, state: Qwen38TTNNQSAGenericState, position: Qwen38TTNNQSAPositionInputs
    ):
        # The query's own tile as the 32-row shape the kernel validates (a buffer view, as in _score_complete_blocks):
        # row 0's causal diagonal is the fixed window past the last resident block, so every resident column is
        # visible; rows 1-31 are sliced away. The additive mask hides incomplete blocks.
        tile_shape = ttnn.Shape((1, INDEX_QUERY_HEADS_PER_DEVICE, ttnn.TILE_SIZE, INDEX_HEAD_DIM))
        query_tile = ttnn.reshape(index_query, tile_shape, tile_shape)
        _retag_tensor(query_tile, reference=index_query, shard_dim=1)
        _require_shape(
            query_tile,
            (1, INDEX_QUERY_HEADS_PER_DEVICE, ttnn.TILE_SIZE, INDEX_HEAD_DIM),
            "tile view of the index query",
        )
        # The window [chunk_start, chunk_start + 32) ends at the cache's last
        # row, so the kernel's deduced kv_len (T) is the window's end.
        local_scores = ttnn.experimental.indexer_score_dsa(
            query_tile,
            state.compressed_index_cache,
            self.index_gate,
            chunk_start_idx=self.indexer_chunk_start,
            compute_kernel_config=self.indexer_compute_config,
            seq_shard_axes=[STAGING_AXIS],
            **_indexer_bound(position.topk_valid_length),
            **_paged_indexer_kwargs(state, self.allocated_compressed_blocks),
        )
        # query_tile shares index_query's buffer; the caller releases index_query.
        score_row = ttnn.slice(
            local_scores,
            (0, 0, 0, 0),
            (1, 1, 1, self.allocated_compressed_blocks),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _deallocate(local_scores)
        self.mesh_contract.mark_local_partial(
            score_row,
            replicated_reference=state.compressed_index_cache,
            expected_shape=(1, 1, 1, self.allocated_compressed_blocks),
        )
        scores = _sum_over_tp(score_row, self.collective_topology)
        self.mesh_contract.validate_tensor(scores, placement=TensorPlacement.REPLICATED)
        masked = ttnn.add(
            scores,
            position.indexer_neg_mask,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            fast_and_approximate_mode=False,
        )
        _deallocate(scores)
        _require_shape(masked, (1, 1, 1, self.allocated_compressed_blocks), "masked QSA block scores")
        if masked.dtype != ttnn.bfloat16 or masked.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"masked QSA block scores must be BF16 ROW_MAJOR, got {tensor_metadata(masked)}")
        return masked

    def _materialize_row_generic(self, masked_scores, position: Qwen38TTNNQSAPositionInputs, state=None):
        # Fixed k; the valid blocks form the sorted prefix because every masked
        # score is below any ReLU score.  Slots >= lo are then overwritten by
        # the position-derived row of tail ids and sentinels.
        block_ids = ttnn.experimental.topk_large_indices(
            masked_scores,
            k=BLOCK_TOPK,
            num_row_splits=self._topk_row_splits(1),
            **_topk_bound(position.topk_valid_length),
        )
        _deallocate(masked_scores)
        _require_shape(block_ids, (1, 1, 1, BLOCK_TOPK), "top-k QSA block IDs")
        if block_ids.dtype != ttnn.uint32 or block_ids.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(
                f"topk_large_indices must return UINT32 ROW_MAJOR block IDs, got {tensor_metadata(block_ids)}"
            )
        starts = ttnn.bitwise_left_shift(block_ids, 2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(block_ids)
        repeated = ttnn.repeat_interleave(starts, repeats=COMPRESS_RATIO, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(starts)
        expanded = ttnn.add(repeated, self.block_offsets, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(repeated)
        _require_shape(expanded, (1, 1, 1, TOKEN_BUDGET), "expanded QSA block indices")
        template = ttnn.concat([expanded, self.sentinel_pad], dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(expanded)
        kept = ttnn.bitwise_and(template, position.row_keep_bits, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(template)
        sparse_indices = ttnn.bitwise_or(kept, position.row_fill, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(kept)
        _require_shape(sparse_indices, (1, 1, 1, SPARSE_INDEX_CAPACITY), "generic QSA sparse indices")
        if sparse_indices.dtype != ttnn.uint32 or sparse_indices.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"sparse QSA indices must be UINT32 ROW_MAJOR, got {tensor_metadata(sparse_indices)}")
        sparse_indices = _paged_selection_ids(self, sparse_indices, state)
        self.mesh_contract.validate_tensor(sparse_indices, placement=TensorPlacement.REPLICATED)
        return sparse_indices

    def _write_packed_kv_generic(
        self,
        state: Qwen38TTNNQSAGenericState,
        key,
        value,
        position: Qwen38TTNNQSAPositionInputs,
    ) -> None:
        packed_tiled = ttnn.concat([value, key], dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(value, key)
        _require_shape(packed_tiled, (1, 1, 1, KV_ROW_WIDTH), "current packed QSA KV")
        # Staging row P % 32 <- packed row (exact one-hot select, in place on
        # the TILE staging), then one untilize feeds the ROW_MAJOR cache write
        # at row P & ~31, read on device from the metadata tensors.
        kept = ttnn.multiply(state.kv_staging, position.kv_row_keep, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        placed = ttnn.multiply(packed_tiled, position.kv_row_hit, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(packed_tiled)
        _require_shape(placed, (1, 1, CACHE_WRITE_ROWS, KV_ROW_WIDTH), "placed packed QSA KV")
        staged = ttnn.add(kept, placed, output_tensor=state.kv_staging, fast_and_approximate_mode=False)
        if _tensor_key(staged) != _tensor_key(state.kv_staging):
            raise RuntimeError("QSA KV staging update was not in place")
        _deallocate(kept, placed)
        stage_row_major = ttnn.to_layout(state.kv_staging, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _retag_tensor(stage_row_major, reference=state.packed_kv_cache, shard_dim=1)
        _require_shape(stage_row_major, (1, 1, CACHE_WRITE_ROWS, KV_ROW_WIDTH), "filled QSA KV staging")
        self.mesh_contract.validate_tensor(stage_row_major, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=1)
        if self._generic_paged(state):
            self._scatter_kv_rows_paged(state, stage_row_major, position.kv_block_start)
            _deallocate(stage_row_major)
            return
        result = ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            state.packed_kv_cache,
            stage_row_major,
            self.slot_zero,
            position.kv_block_start,
            0,  # layer_idx inside this one-layer cache
            1,  # num_layers
            STAGING_AXIS,
        )
        if _tensor_key(result) != _tensor_key(state.packed_kv_cache):
            raise RuntimeError("row-major QSA KV update was not in place")
        _deallocate(stage_row_major)

    def _project_output(self, local_attention, full_hidden):
        # Same o_proj boundary as forward_decode (FP32 reduce_scatter, one BF16 rounding).
        attention_ws = ttnn.to_memory_config(local_attention, self.out_act_memory_config)
        _deallocate(local_attention)
        local_partial_ws = ttnn.linear(
            attention_ws,
            self.weights.out,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.out_program_config,
            compute_kernel_config=self.projection_compute_config,
        )
        _deallocate(attention_ws)
        local_partial = ttnn.to_memory_config(local_partial_ws, ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(local_partial_ws)
        output = self._scatter_output(local_partial, full_hidden, 1)
        _require_shape(output, (1, 1, 1, LOCAL_HIDDEN_SIZE), "QSA output projection")
        if output.dtype != ttnn.bfloat16:
            raise RuntimeError(f"QSA output projection must return BF16, got {tensor_metadata(output)}")
        self.mesh_contract.validate_tensor(output, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        return output

    def forward_decode_generic(
        self,
        hidden_sharded,
        state: Qwen38TTNNQSAGenericState,
        *,
        cos,
        sin,
        block_start_cos,
        block_start_sin,
        position: Qwen38TTNNQSAPositionInputs,
    ):
        """Decode one token at the device-resident position; same op sequence for every position.

        ``state`` is mutated in place and keeps its addresses; ``position`` holds the per-token tensors of
        :func:`derive_qsa_position_inputs`. Returns the ``[1,1,1,640]`` BF16 TILE hidden-sharded output; the input is
        left for the caller to release.
        """

        self._validate_generic_state(state)
        self._validate_rope(cos, sin, "QSA current RoPE")
        self._validate_rope(block_start_cos, block_start_sin, "QSA block-start RoPE")
        self._validate_position_inputs(position)

        full_hidden = self._all_gather_hidden(hidden_sharded)
        index_query, raw_key = self._index_projection(full_hidden, cos, sin)
        self._write_compressed_index_generic(state, raw_key, position, block_start_cos, block_start_sin)
        masked_scores = self._score_blocks_generic(index_query, state, position)
        _deallocate(index_query)
        sparse_indices = self._materialize_row_generic(masked_scores, position, state)

        query, gate, key, value = self._main_projection(full_hidden, cos, sin)
        self._write_packed_kv_generic(state, key, value, position)
        local_attention = self._sparse_value_attention(query, gate, sparse_indices, state)
        _deallocate(sparse_indices)
        output = self._project_output(local_attention, full_hidden)
        _deallocate(full_hidden)
        return output

    def _forward_decode_generic_fused(
        self,
        hidden_sharded,
        state: Qwen38TTNNQSAGenericState,
        *,
        cos,
        sin,
        block_start_cos,
        block_start_sin,
        position: Qwen38TTNNQSAPositionInputs,
    ):
        """:meth:`forward_decode_generic` with the enabled ttnn/fused/qsa_block programs in place of their chains;
        bound to ``forward_decode_generic`` at construction when any of them is on (the class body stays the chain
        the programs are gated against).  Every switch is a construction-time constant."""

        self._validate_generic_state(state)
        self._validate_rope(cos, sin, "QSA current RoPE")
        self._validate_rope(block_start_cos, block_start_sin, "QSA block-start RoPE")
        self._validate_position_inputs(position)

        full_hidden = self._all_gather_hidden(hidden_sharded)
        merged = self._project_merged(full_hidden) if self.merged_projections else None
        if self._index_tail_fused is not None:
            index_query = self._index_tail_step(
                full_hidden, cos, sin, block_start_cos, block_start_sin, state, position, projections=merged
            )
        else:
            index_query, raw_key = self._index_projection(full_hidden, cos, sin)
            self._write_compressed_index_generic(state, raw_key, position, block_start_cos, block_start_sin)
        if self._score_merge_fused is not None:
            masked_scores = self._score_blocks_fused(index_query, state, position)
        else:
            masked_scores = self._score_blocks_generic(index_query, state, position)
        _deallocate(index_query)
        if self._selection_row_fused is not None:
            sparse_indices = self._materialize_row_fused(masked_scores, position, state=state)
        else:
            sparse_indices = self._materialize_row_generic(masked_scores, position, state)

        if self._main_tail_fused is None:
            _deallocate(merged)  # the index tail's only (the chain below runs its own projections)
        if self._main_tail_fused is not None:
            sparse_query, qg_ws = self._main_tail_step(full_hidden, cos, sin, state, position, projections=merged)
            local_attention = self._sparse_value_attention_fused(
                sparse_query,
                qg_ws,
                sparse_indices,
                state,
                qg_first=0 if merged is None else PROJECTION_FIRST_TILE["qg"],
            )
            _deallocate(sparse_indices)
            output = self._project_output_fused(local_attention, full_hidden)
        else:
            query, gate, key, value = self._main_projection(full_hidden, cos, sin)
            self._write_packed_kv_generic(state, key, value, position)
            local_attention = self._sparse_value_attention(query, gate, sparse_indices, state)
            _deallocate(sparse_indices)
            if self._widen_partial_fused is not None:
                output = self._project_output_fused(local_attention, full_hidden)
            else:
                output = self._project_output(local_attention, full_hidden)
        _deallocate(full_hidden)
        return output

    # ------------------------------------------------------------------ prefill chunk (32 or 128 rows, or a slab)
    # forward_chunk_generic is forward_decode_generic over the rows P .. P + rows - 1 of one chunk or slab
    # (P % 32 == 0), with the per-token staging / ring one-hots replaced by whole-slab writes and the per-row selection
    # built from the chunk inputs.

    def allocate_chunk_state(self, rows: int = CHUNK_ROWS) -> Qwen38TTNNQSAChunkState:
        chunk_row_tiles(rows)
        epoch = self._next_epoch
        self._next_epoch += 1
        self._live_generic_epochs.add(epoch)
        return Qwen38TTNNQSAChunkState(
            layer_index=self.layer_index,
            epoch=epoch,
            rows=rows,
            kept_kv=self._allocate_pair_grouped((1, 1, rows, KV_ROW_WIDTH), layout=ttnn.TILE_LAYOUT),
            kept_raw=self._allocate_replicated_tile_zeros((1, 1, rows, INDEX_HEAD_DIM)),
        )

    def release_chunk_state(self, state: Qwen38TTNNQSAChunkState) -> None:
        self._validate_chunk_state(state)
        _deallocate(state.kept_kv, state.kept_raw)
        self._live_generic_epochs.remove(state.epoch)

    def _validate_chunk_state(self, state: Qwen38TTNNQSAChunkState) -> None:
        if state.layer_index != self.layer_index:
            raise ValueError(f"QSA chunk state belongs to layer {state.layer_index}, expected {self.layer_index}")
        if state.epoch not in self._live_generic_epochs:
            raise ValueError(f"QSA chunk state epoch {state.epoch} was not allocated by this module")
        _require_shape(state.kept_kv, (1, 1, state.rows, KV_ROW_WIDTH), "QSA chunk kept KV slab")
        _require_shape(state.kept_raw, (1, 1, state.rows, INDEX_HEAD_DIM), "QSA chunk kept raw keys")
        for label, tensor in (("QSA chunk kept KV slab", state.kept_kv), ("QSA chunk kept raw keys", state.kept_raw)):
            if tensor.dtype != ttnn.bfloat16 or tensor.layout != ttnn.TILE_LAYOUT:
                raise RuntimeError(f"{label} must be BF16 TILE, got {tensor_metadata(tensor)}")
        self.mesh_contract.validate_tensor(state.kept_kv, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=1)
        self.mesh_contract.validate_tensor(state.kept_raw, placement=TensorPlacement.REPLICATED)

    def _validate_chunk_inputs(self, chunk: Qwen38TTNNQSAChunkInputs, *, completed_blocks: int | None = None) -> None:
        blocks = self.allocated_compressed_blocks
        rows = chunk.rows
        # The 128-row chunk and the slab carry their page table (tile writes) instead of per-block indices.
        slab = is_slab_rows(rows)
        long = rows == LONG_CHUNK_ROWS or slab
        if completed_blocks is None:
            completed_blocks = 0 if long else (chunk_blocks(rows) if rows in CHUNK_ROW_COUNTS else CHUNK_BLOCKS)
        if long and chunk.compressed_tile_i32 is None:
            raise ValueError(f"the {rows}-row QSA chunk inputs carry no compressed tile index")
        if slab != (chunk.indexer_neg_mask is None) or slab != (chunk.complete_blocks_col is not None):
            raise ValueError("the slab's QSA chunk inputs carry the complete-block column, the chunks' the block mask")
        if chunk.block_masks and (not slab or len(chunk.block_masks) != rows // SLAB_SCORE_BLOCK_ROWS):
            raise ValueError(
                f"hoisted QSA block masks are a slab form, one per {SLAB_SCORE_BLOCK_ROWS}-row score block; "
                f"got {len(chunk.block_masks)} for {rows} rows"
            )
        score_width = blocks if chunk.score_blocks is None else chunk.score_blocks
        if chunk.score_blocks is not None and (not slab or not 0 < chunk.score_blocks < blocks):
            raise ValueError(f"a score width is a slab input below the allocated {blocks} blocks, got {chunk.score_blocks}")
        expected = (
            ("kv_block_start", chunk.kv_block_start, (1, 1, 1, 1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            *(
                (
                    f"block_masks[{i}]",
                    mask,
                    (1, 1, SLAB_SCORE_BLOCK_ROWS, score_width),
                    ttnn.bfloat16,
                    ttnn.ROW_MAJOR_LAYOUT,
                )
                for i, mask in enumerate(chunk.block_masks)
            ),
            *(
                (("score_arange_row", chunk.score_arange_row, (1, 1, 1, score_width), ttnn.uint32, ttnn.TILE_LAYOUT),)
                if chunk.score_blocks is not None
                else ()
            ),
            *(
                (
                    (
                        "compressed_tile_i32",
                        chunk.compressed_tile_i32,
                        (1, -(-chunk_blocks(rows) // CHUNK_ROWS) if slab else 1),
                        ttnn.int32,
                        ttnn.ROW_MAJOR_LAYOUT,
                    ),
                )
                if long
                else ()
            ),
            *(
                (("complete_blocks_col", chunk.complete_blocks_col, (1, 1, rows, 1), ttnn.uint32, ttnn.TILE_LAYOUT),)
                if slab
                else (
                    (
                        "indexer_neg_mask",
                        chunk.indexer_neg_mask,
                        (1, 1, rows, blocks),
                        ttnn.bfloat16,
                        ttnn.ROW_MAJOR_LAYOUT,
                    ),
                )
            ),
            *(
                (
                    (
                        "row_keep_bits",
                        chunk.row_keep_bits,
                        (1, 1, rows, SPARSE_INDEX_CAPACITY),
                        ttnn.uint32,
                        ttnn.ROW_MAJOR_LAYOUT,
                    ),
                    (
                        "row_fill",
                        chunk.row_fill,
                        (1, 1, rows, SPARSE_INDEX_CAPACITY),
                        ttnn.uint32,
                        ttnn.ROW_MAJOR_LAYOUT,
                    ),
                )
                # a slab on the qsa_slab programs carries neither (derive_qsa_chunk_inputs, slab_select_fused)
                if not (slab and chunk.row_keep_bits is None and chunk.row_fill is None)
                else ()
            ),
            *(
                (f"block_index_i32[{i}]", tensor, (1,), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
                for i, tensor in enumerate(chunk.block_index_i32)
            ),
        )
        if len(chunk.block_index_i32) != completed_blocks:
            raise ValueError(
                f"QSA chunk inputs carry {len(chunk.block_index_i32)} block indices, expected {completed_blocks}"
            )
        for name, tensor, shape, dtype, layout in expected:
            _require_shape(tensor, shape, f"QSA chunk input {name}")
            if tensor.dtype != dtype or tensor.layout != layout:
                raise RuntimeError(
                    f"QSA chunk input {name} must be {dtype} {layout} {list(shape)}, got {tensor_metadata(tensor)}"
                )

    def _validate_rope_rows(self, cos, sin, rows, label: str) -> None:
        for name, tensor in (("cos", cos), ("sin", sin)):
            _require_shape(tensor, (1, 1, rows, ROPE_DIM), f"{label} {name}")
            if tensor.dtype != ttnn.bfloat16 or tensor.layout != ttnn.TILE_LAYOUT:
                raise RuntimeError(f"{label} {name} must be BF16 TILE, got {tensor_metadata(tensor)}")
            self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)

    def _all_gather_hidden_rows(self, hidden_rows, constants: Qwen38TTNNQSAChunkConstants):
        rows = constants.rows
        # One tile lands in the decode linears' activation shard; the long chunk's four tiles are gathered
        # interleaved and moved into that shard one tile at a time by every DRAM-sharded linear.
        _require_shape(hidden_rows, (1, 1, rows, LOCAL_HIDDEN_SIZE), "QSA hidden rows")
        self.mesh_contract.validate_tensor(hidden_rows, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        full_hidden = _gather_hidden(
            hidden_rows, self.hidden_act_memory_config if rows == CHUNK_ROWS else ttnn.DRAM_MEMORY_CONFIG
        )
        _require_shape(full_hidden, (1, 1, rows, HIDDEN_SIZE), "QSA hidden rows all-gather")
        self.mesh_contract.validate_tensor(full_hidden, placement=TensorPlacement.REPLICATED)
        return full_hidden

    def _hidden_row_tiles(self, full_hidden, constants: Qwen38TTNNQSAChunkConstants):
        """The long chunk's four hidden row tiles in the decode linears' activation shard, moved once per layer
        for its five DRAM-sharded linears (``None`` at 32 rows: the gathered shard is the input; ``None`` for a slab:
        its linears run 2D-multicast on the interleaved rows)."""

        if constants.rows == CHUNK_ROWS or is_slab_rows(constants.rows):
            return None
        return dram_sharded_row_tiles(full_hidden, self.hidden_act_memory_config)

    def _slab_program_config(self, rows: int, k: int, n: int, *, exact: bool = False):
        """The slab's 2D-multicast matmul config for one linear, built once per (rows, k, n): decode_matmul's config for
        the exact set (``exact=True``: the index projections), else the prefill dense wide grid."""

        configs = self.__dict__.setdefault("_slab_program_configs", {})
        key = (rows, k, n, exact)
        if key not in configs:
            if exact:
                configs[key] = prefill_matmul_program_config(self.mesh_device, rows, k, n)
            else:
                configs[key] = self.prefill_dense.program_config(rows, k, n)
        return configs[key]

    def _slab_block_rows(self, rows: int, k: int, n: int, *, exact: bool) -> int:
        """The rows one slab linear call takes: ``rows``, halved until the 2D-multicast program's per-core output block
        is at most SLAB_OUTPUT_TILES_PER_CORE tiles (its static circular buffers grow with that block and with the
        weight block per_core_N x in0_block_w; at TP1 the 12288-column query-gate projection over 1024 rows needs
        1.88 MB of a core's 1.5 MB). A config without the per-core fields (a host stand-in) keeps every row."""

        block_rows = rows
        while block_rows > CHUNK_ROWS:
            config = self._slab_program_config(block_rows, k, n, exact=exact)
            per_core_m, per_core_n = getattr(config, "per_core_M", None), getattr(config, "per_core_N", None)
            if per_core_m is None or per_core_n is None or per_core_m * per_core_n <= SLAB_OUTPUT_TILES_PER_CORE:
                break
            block_rows //= 2
        return block_rows

    def _linear_rows_one_call(self, full_hidden, weight, *, exact: bool):
        """:meth:`_linear_rows` on a slab as one 2D-multicast call however wide the weight (T9): where the slab runs as
        row blocks (:meth:`_slab_block_rows`), the block's config with its per-core M kept as the output block
        (``out_block_h``) and the per-core M a whole number of such blocks, so a core loops over M blocks with the
        block's static circular buffers. Every K-dependent field, the subblock and the columns are the block's: each
        output tile is the same tile products accumulated over the same K blocks in the same order (bitwise the row
        blocks' concat, as prefill_dense.row_group_program_config), without the hidden slices and the concat. A row
        group's config takes the tuned K / M blocks (T13, :meth:`_one_call_config`)."""

        rows, k = _shape(full_hidden)[2], _shape(full_hidden)[3]
        n = _shape(weight)[3]
        config = self._one_call_config(rows, k, n, exact=exact)
        if config is None:
            if not is_slab_rows(rows):
                raise ValueError(f"a one-call linear over {rows} rows needs a 2D-multicast slab config")
            return self._linear_rows(full_hidden, weight, None, None, exact=exact)
        return prefill_linear(full_hidden, weight, config, compute_kernel_config=self.projection_compute_config)

    def _one_call_config(self, rows: int, k: int, n: int, *, exact: bool):
        """The one-call config of :meth:`_linear_rows_one_call` (None: the slab's own path, ``_linear_rows``), built
        once per shape. A row group's (``prefill_dense.is_row_group_rows``) takes
        ``prefill_dense.tuned_row_group_config``'s K and M blocks (``ROW_GROUP_K_CAP``; bitwise: the projection
        compute config has fp32 DEST and no packer L1 accumulation)."""

        configs = self.__dict__.setdefault("_one_call_configs", {})
        key = (rows, k, n, exact, prefill_dense_module.ROW_GROUP_TUNED)
        if key in configs:
            return configs[key]
        # a row group's rows (T9: the QSA row-group body) take the slab's blocks: the per-pass slab programs' fields
        block_rows = self._slab_block_rows(min(rows, MAX_SLAB_ROWS), k, n, exact=exact)
        reference = self._slab_program_config(block_rows, k, n, exact=exact)
        if block_rows == rows or getattr(reference, "per_core_M", None) is None:
            configs[key] = None
            return None
        grid = self.mesh_device.compute_with_storage_grid_size()
        m_tiles = rows // ttnn.TILE_SIZE
        block_h = int(reference.per_core_M)
        per_core_m = math.ceil(math.ceil(m_tiles / int(grid.y)) / block_h) * block_h
        config = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=(int(reference.compute_with_storage_grid_size.x), math.ceil(m_tiles / per_core_m)),
            in0_block_w=int(reference.in0_block_w),
            out_subblock_h=int(reference.out_subblock_h),
            out_subblock_w=int(reference.out_subblock_w),
            out_block_h=block_h,
            out_block_w=int(reference.per_core_N),
            per_core_M=per_core_m,
            per_core_N=int(reference.per_core_N),
            transpose_mcast=bool(reference.transpose_mcast),
            fused_activation=reference.fused_activation,
            fuse_batch=bool(reference.fuse_batch),
        )
        configs[key] = prefill_dense_module.tuned_row_group_config(
            self.mesh_device, config, rows, k, k_cap=ROW_GROUP_K_CAP, weight_dtype=self.weights.weight_dtype
        )
        return configs[key]

    def _linear_row_blocks(self, full_hidden, weight, block_rows: int, *, exact: bool):
        """:func:`prefill_linear` over ``block_rows``-row blocks of the slab rows against one interleaved copy of the
        weight, the outputs concatenated on the rows (the same per-row products)."""

        rows, k = _shape(full_hidden)[2], _shape(full_hidden)[3]
        n = _shape(weight)[3]
        config = self._slab_program_config(block_rows, k, n, exact=exact)
        weight_interleaved = ttnn.to_memory_config(weight, ttnn.DRAM_MEMORY_CONFIG)
        parts = []
        try:
            for start in range(0, rows, block_rows):
                block = ttnn.slice(
                    full_hidden, (0, 0, start, 0), (1, 1, start + block_rows, k), memory_config=ttnn.DRAM_MEMORY_CONFIG
                )
                parts.append(
                    ttnn.linear(
                        block,
                        weight_interleaved,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        program_config=config,
                        compute_kernel_config=self.projection_compute_config,
                    )
                )
                _deallocate(block)
        finally:
            _deallocate(weight_interleaved)
        projected = ttnn.concat(parts, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(*parts)
        return projected

    # name -> (separate weight attribute, its decode program config attribute, the slab's exact grid)
    _PROJECTION_LINEARS = {
        "index_q": ("index_q", "index_q_program_config", True),
        "index_k": ("index_k", "index_program_config", True),
        "qg": ("qg", "qg_program_config", False),
        "k": ("k_pair_grouped", "kv_program_config", False),
        "v": ("v_pair_grouped", "kv_program_config", False),
    }
    # the windows' mesh placement: index_k is replicated, the others shard dim 3 (k / v pair-grouped)
    _PROJECTION_SHARD_DIM = {"index_q": 3, "index_k": None, "qg": 3, "k": 3, "v": 3}

    def _merged_windows(self, merged, names, rows: int, reference):
        """Whole-tile column windows ``names`` of a merged projection output (any memory) as DRAM interleaved
        ``[1, 1, rows, width]`` tensors: tile copies, the same bits as the separate linears' outputs (MERGED_ONLY_TP).
        The caller keeps ``merged``."""

        dram = ttnn.DRAM_MEMORY_CONFIG
        source = merged if is_dram_interleaved(merged) else ttnn.to_memory_config(merged, dram)
        windows = []
        for name in names:
            first = PROJECTION_FIRST_TILE[name] * ttnn.TILE_SIZE
            end = first + PROJECTION_WIDTH[name]
            window = ttnn.slice(source, (0, 0, 0, first), (1, 1, rows, end), memory_config=dram)
            _retag_tensor(window, reference=reference, shard_dim=self._PROJECTION_SHARD_DIM[name])
            windows.append(window)
        if source is not merged:
            _deallocate(source)
        return windows

    def _decode_projections(self, full_hidden, names):
        """The named projections of the decode chain's gathered rows as DRAM interleaved tensors from the merged weight
        (MERGED_ONLY_TP): one linear (:meth:`_project_merged`), then its windows."""

        merged = self._project_merged(full_hidden)
        windows = self._merged_windows(merged, names, _shape(full_hidden)[2], full_hidden)
        _deallocate(merged)
        return windows

    def _projection_rows(self, full_hidden, names, hidden_tiles=None, *, one_call: bool = False, keep=()):
        """The named projections over the chunk / slab rows (DRAM interleaved, in order).  Separate weights: their own
        linears (:meth:`_linear_rows`, or :meth:`_linear_rows_one_call` for a row group).  Merged only
        (MERGED_ONLY_TP): one linear on the merged weight, then whole-tile column windows (the same bits: each output
        tile sums its K tiles in the same order whatever the columns); ``keep`` names further windows of that linear
        held for the pass's next projection call on the same rows (:meth:`_take_projection_rows`), so a pass runs the
        merged linear once."""

        if not self.weights.merged_only:
            outputs = []
            for name in names:
                attribute, config, exact = self._PROJECTION_LINEARS[name]
                weight = getattr(self.weights, attribute)
                if one_call:
                    outputs.append(self._linear_rows_one_call(full_hidden, weight, exact=exact))
                else:
                    program_config = getattr(self, config)
                    outputs.append(self._linear_rows(full_hidden, weight, program_config, hidden_tiles, exact=exact))
            return outputs
        held = self._take_projection_rows(full_hidden, names)
        if held is not None:
            return held
        weight = self.weights.projections
        if one_call:
            merged = self._linear_rows_one_call(full_hidden, weight, exact=False)
        else:
            merged = self._linear_rows(full_hidden, weight, self.proj_program_config, hidden_tiles, exact=False)
        windows = self._merged_windows(merged, (*names, *keep), _shape(full_hidden)[2], full_hidden)
        _deallocate(merged)
        if keep:
            self._held_projection_rows = (_tensor_key(full_hidden), dict(zip(keep, windows[len(names) :])))
        return windows[: len(names)]

    def _take_projection_rows(self, full_hidden, names):
        """The windows ``names`` a previous :meth:`_projection_rows` call on these rows held (None: none held); the
        held windows not asked for are released."""

        held = self.__dict__.pop("_held_projection_rows", None)
        if held is None:
            return None
        key, windows = held
        if key != _tensor_key(full_hidden) or not all(name in windows for name in names):
            _deallocate(*windows.values())
            return None
        taken = [windows.pop(name) for name in names]
        _deallocate(*windows.values())
        return taken

    def _main_rows_keep(self, rows: int) -> tuple[str, ...]:
        """The windows the pass's main projections take after its index projections: qg, and K / V unless the slab's
        resident [k | v] linear serves them."""

        resident_kv = is_slab_rows(rows) and LOCAL_KV_HEADS == 1 and self.prefill_dense.resident("kv") is not None
        return ("qg",) if resident_kv else ("qg", "k", "v")

    def _linear_rows(self, full_hidden, weight, program_config, hidden_tiles, *, exact: bool):
        """A DRAM-sharded decode linear over the chunk rows: one call on the gathered shard at 32 rows, one
        call per row tile (``hidden_tiles``, from :meth:`_hidden_row_tiles`) at 128 rows, the outputs
        concatenated interleaved.  On a slab ``exact`` runs the linear on decode_matmul's grid (the index
        projections), else on the prefill dense wide grid (the query-gate, K, V projections)."""

        rows = _shape(full_hidden)[2]
        if is_slab_rows(rows):
            # The slab: one 2D-multicast matmul over every row on an interleaved copy of the weight, or over row blocks
            # of it when the per-core output block would outgrow L1 (TP2/TP1's wider query-gate projection).
            k, n = _shape(weight)[2], _shape(weight)[3]
            block_rows = self._slab_block_rows(rows, k, n, exact=exact)
            if block_rows == rows:
                return prefill_linear(
                    full_hidden,
                    weight,
                    self._slab_program_config(rows, k, n, exact=exact),
                    compute_kernel_config=self.projection_compute_config,
                )
            return self._linear_row_blocks(full_hidden, weight, block_rows, exact=exact)
        if hidden_tiles is None:
            projected_ws = ttnn.linear(
                full_hidden,
                weight,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=program_config,
                compute_kernel_config=self.projection_compute_config,
            )
            projected = ttnn.to_memory_config(projected_ws, ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(projected_ws)
            return projected
        projected_tiles = []
        for tile in hidden_tiles:
            projected_ws = ttnn.linear(
                tile,
                weight,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=program_config,
                compute_kernel_config=self.projection_compute_config,
            )
            projected_tiles.append(ttnn.to_memory_config(projected_ws, ttnn.DRAM_MEMORY_CONFIG))
            _deallocate(projected_ws)
        projected = ttnn.concat(projected_tiles, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(*projected_tiles)
        return projected

    def _index_projection_rows(
        self, full_hidden, hidden_tiles, cos, sin, constants: Qwen38TTNNQSAChunkConstants, *, then_main: bool = False
    ):
        """``then_main``: the pass's main projections follow on these rows (merged only: their windows are held)."""

        rows = constants.rows
        index_q, raw_key = self._projection_rows(
            full_hidden, ("index_q", "index_k"), hidden_tiles, keep=self._main_rows_keep(rows) if then_main else ()
        )
        self.mesh_contract.validate_tensor(index_q, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        self.mesh_contract.validate_tensor(raw_key, placement=TensorPlacement.REPLICATED)
        _require_shape(index_q, (1, 1, rows, INDEX_QUERY_HEADS_PER_DEVICE * INDEX_HEAD_DIM), "local index query rows")
        _require_shape(raw_key, (1, 1, rows, INDEX_HEAD_DIM), "raw index key rows")
        return self._index_query_tail(index_q, cos, sin, rows, full_hidden), raw_key

    def _index_query_tail(self, index_q, cos, sin, rows: int, reference):
        """The local index query rows ``[1, 1, rows, 2 * 128]`` -> per-head RMS norm and partial RoPE ``[1, 2, rows,
        128]``; consumes ``index_q``."""

        index_q = self._split_heads(index_q, INDEX_QUERY_HEADS_PER_DEVICE, INDEX_HEAD_DIM, rows)
        _retag_tensor(index_q, reference=reference, shard_dim=1)
        normalized = ttnn.rms_norm(
            index_q,
            epsilon=self.rms_norm_eps,
            weight=self.weights.index_q_norm,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(index_q)
        rotated = apply_partial_rope_prefill(normalized, cos, sin, INDEX_QUERY_HEADS_PER_DEVICE, ROPE_DIM)
        _deallocate(normalized)
        _retag_tensor(rotated, reference=reference, shard_dim=1)
        self.mesh_contract.validate_tensor(rotated, placement=TensorPlacement.HEAD_SHARDED, shard_dim=1)
        _require_shape(rotated, (1, INDEX_QUERY_HEADS_PER_DEVICE, rows, INDEX_HEAD_DIM), "rotated index query rows")
        return rotated

    def _write_compressed_index_chunk(
        self,
        state: Qwen38TTNNQSAGenericState,
        chunk_state: Qwen38TTNNQSAChunkState,
        raw_key,
        block_start_cos,
        block_start_sin,
        chunk: Qwen38TTNNQSAChunkInputs,
        constants: Qwen38TTNNQSAChunkConstants,
    ) -> None:
        kept = ttnn.copy(raw_key, chunk_state.kept_raw)
        if kept is not None and _tensor_key(kept) != _tensor_key(chunk_state.kept_raw):
            raise RuntimeError("QSA chunk raw keys were not kept in place")
        # Block means as one exact selection matmul (rows 0..blocks-1; the other rows exact zeros), then the
        # decode's norm and block-start RoPE on the whole tile; the block rows are written one per
        # paged_update_cache call, each picked into row 0 of its own tile by a 0/1 select and viewed as the
        # one-row input.
        pooled = ttnn.matmul(
            constants.pool_select,
            raw_key,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(raw_key)
        _retag_tensor(pooled, reference=state.compressed_index_cache, shard_dim=None)
        pooled_rows = constants.block_tiles * CHUNK_ROWS  # one tile for the chunk forms, the slab's block tiles
        _require_shape(pooled, (1, 1, pooled_rows, INDEX_HEAD_DIM), "pooled chunk index keys")
        normalized = ttnn.rms_norm(
            pooled,
            epsilon=self.rms_norm_eps,
            weight=self.weights.index_k_norm,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(pooled)
        rotated = apply_partial_rope_prefill(normalized, block_start_cos, block_start_sin, 1, ROPE_DIM)
        _deallocate(normalized)
        _retag_tensor(rotated, reference=state.compressed_index_cache, shard_dim=None)
        self.mesh_contract.validate_tensor(rotated, placement=TensorPlacement.REPLICATED)
        _require_shape(rotated, (1, 1, pooled_rows, INDEX_HEAD_DIM), "rotated chunk index keys")
        if (constants.rows == LONG_CHUNK_ROWS or is_slab_rows(constants.rows)) and self._generic_paged(state):
            # the paged form of the tile copy below: the tiles from compressed row P / 4 through the table (an index
            # block holds page_size / 128 >= 1 whole tiles, so no tile straddles a block)
            from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_pages

            qsa_pages.index_page_fill(
                rotated,
                state.compressed_index_cache,
                state.paged.page_table.tensor,
                chunk.kv_block_start,
                page_size=state.paged.paging.page_size,
            )
            _deallocate(rotated)
            return
        if constants.rows == LONG_CHUNK_ROWS or is_slab_rows(constants.rows):
            # All rows are compressed blocks and P % 128 == 0 makes them the cache's tiles from P / 128: one
            # paged_fill_cache of the tiles into the cache viewed as tile-sized blocks (a raw tile copy of the same
            # rows the per-block loop writes; the view shares the cache's buffer, so the op returns its own tensor id
            # over the same address).
            cache = state.compressed_index_cache
            blocks_view = ttnn.experimental.view(
                cache, (_shape(cache)[2] // ttnn.TILE_SIZE, 1, ttnn.TILE_SIZE, INDEX_HEAD_DIM)
            )
            result = ttnn.experimental.paged_fill_cache(blocks_view, rotated, chunk.compressed_tile_i32, batch_idx=0)
            if result.buffer_address() != cache.buffer_address():
                raise RuntimeError(
                    f"compressed QSA chunk tile write landed at {result.buffer_address()}, "
                    f"the cache is at {cache.buffer_address()}"
                )
            _deallocate(rotated)
            return
        one_row = ttnn.Shape((1, 1, 1, INDEX_HEAD_DIM))
        tile = ttnn.Shape((1, 1, CHUNK_ROWS, INDEX_HEAD_DIM))
        for block in range(len(constants.row_selects)):
            picked = ttnn.matmul(
                constants.row_selects[block],
                rotated,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                compute_kernel_config=self.compute_config,
            )
            _retag_tensor(picked, reference=rotated, shard_dim=None)
            _require_shape(picked, (1, 1, CHUNK_ROWS, INDEX_HEAD_DIM), f"picked compressed row {block}")
            row = ttnn.reshape(picked, one_row, tile)  # a view of picked's tile: row 0 logical
            _retag_tensor(row, reference=rotated, shard_dim=None)
            row_sharded = ttnn.to_memory_config(row, self.compressed_row_memory_config)
            _deallocate(picked)
            result = ttnn.experimental.paged_update_cache(
                state.compressed_index_cache,
                row_sharded,
                update_idxs_tensor=chunk.block_index_i32[block],
                **_paged_table_kwargs(state),
            )
            if _tensor_key(result) != _tensor_key(state.compressed_index_cache):
                raise RuntimeError("compressed QSA chunk index update was not in place")
            _deallocate(row_sharded)
        _deallocate(rotated)

    def _score_blocks_chunk(
        self, index_query, state: Qwen38TTNNQSAGenericState, chunk: Qwen38TTNNQSAChunkInputs, *, live_mask=None
    ):
        if live_mask is not None:
            return self._score_blocks_live(index_query, state, chunk, live_mask)
        # The query rows are scored one 32-row tile at a time (the indexer's query window is the cache's one
        # extra tile); the window past the last resident block ends at the cache's last row, so every
        # resident column is visible to every row and the per-row additive mask hides the blocks at or past
        # that row's complete-block count.  The long chunk concatenates its four score tiles.
        rows = chunk.rows
        score_tiles = []
        for start in range(0, rows, CHUNK_ROWS):
            query_tile = (
                index_query
                if rows == CHUNK_ROWS
                else ttnn.slice(
                    index_query,
                    (0, 0, start, 0),
                    (1, INDEX_QUERY_HEADS_PER_DEVICE, start + CHUNK_ROWS, INDEX_HEAD_DIM),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            )
            local_scores = ttnn.experimental.indexer_score_dsa(
                query_tile,
                state.compressed_index_cache,
                self.index_gate,
                chunk_start_idx=self.indexer_chunk_start,
                compute_kernel_config=self.indexer_compute_config,
                seq_shard_axes=[STAGING_AXIS],
                **_indexer_bound(chunk.topk_valid_length),
                **_paged_indexer_kwargs(state, self.allocated_compressed_blocks),
            )
            if rows != CHUNK_ROWS:
                _deallocate(query_tile)
            score_tiles.append(
                ttnn.slice(
                    local_scores,
                    (0, 0, 0, 0),
                    (1, 1, CHUNK_ROWS, self.allocated_compressed_blocks),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            )
            _deallocate(local_scores)
        if rows == CHUNK_ROWS:
            score_rows = score_tiles[0]
        else:
            score_rows = ttnn.concat(score_tiles, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(*score_tiles)
        self.mesh_contract.mark_local_partial(
            score_rows,
            replicated_reference=state.compressed_index_cache,
            expected_shape=(1, 1, rows, self.allocated_compressed_blocks),
        )
        if (
            self._rows_fused is not None
            and TP_COLLECTIVES
            and rows in ROWS_SCORE_FUSED_ROWS
            and chunk.indexer_neg_mask is not None
        ):
            # qsa_rows program 1: the TP sum composite + mask add as one all-gather + the fused merge over the chunk's
            # rows at once (the rows past R take the chunk's mask as the chain gives it to them); one device (TP1)
            # has nothing to merge: the chain's mask add serves
            masked = self._rows_fused.score_blocks_rows(score_rows, chunk.indexer_neg_mask, cluster_axis=TP_AXIS)
            _deallocate(score_rows)
            _retag_tensor(masked, reference=state.compressed_index_cache, shard_dim=None)
            self.mesh_contract.validate_tensor(masked, placement=TensorPlacement.REPLICATED)
            _require_shape(masked, (1, 1, rows, self.allocated_compressed_blocks), "masked QSA chunk block scores")
            return masked
        scores = _sum_over_tp(score_rows, self.collective_topology)
        self.mesh_contract.validate_tensor(scores, placement=TensorPlacement.REPLICATED)
        masked = ttnn.add(
            scores,
            chunk.indexer_neg_mask,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            fast_and_approximate_mode=False,
        )
        _deallocate(scores)
        _require_shape(masked, (1, 1, rows, self.allocated_compressed_blocks), "masked QSA chunk block scores")
        if masked.dtype != ttnn.bfloat16 or masked.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"masked QSA chunk block scores must be BF16 ROW_MAJOR, got {tensor_metadata(masked)}")
        return masked

    def _live_score_width(self, chunk) -> bool:
        """QW1's live-width score chain (qsa_rows.score_blocks_rows_live): TP2, the switch on with a build whose
        all_gather takes a device-side length, and a bounded top-k (its bound is the only reader's limit)."""

        return (
            TP_SIZE == 2
            and chunk.topk_valid_length is not None
            and hasattr(self._rows_fused, "score_blocks_rows_live")
            and self._rows_fused.live_score_width_enabled()
        )

    def _local_scores_live(self, index_query, state, chunk):
        """The indexer call of the live-row score: this device's halves of the 32-row tile's block scores."""

        return ttnn.experimental.indexer_score_dsa(
            index_query,
            state.compressed_index_cache,
            self.index_gate,
            chunk_start_idx=self.indexer_chunk_start,
            compute_kernel_config=self.indexer_compute_config,
            seq_shard_axes=[STAGING_AXIS],
            **_indexer_bound(chunk.topk_valid_length),
            **_paged_indexer_kwargs(state, self.allocated_compressed_blocks),
        )

    def _select_one_plan(self, state, verify, live_mask):
        """The shape of ``qsa_select``'s program for this call, or None: the three programs (score merge, top-k,
        selection) serve. It takes the calls whose three programs all run in their live form (``live_mask``, the live
        score width, the multi-core top-k) on a paged state with the position on device; ``qsa_select.plan`` has the
        limits of the program itself. Host constants only, so a trace keeps the form it was captured with."""

        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_select

        if (
            not qsa_select.enabled()
            or live_mask is None
            or verify.position is None
            or not self._live_score_width(verify.chunk)
            or not _qsa_state_paged(state)
        ):
            return None
        paged = _paged_kwargs(state)
        return qsa_select.plan(
            rows=_shape(live_mask)[2],
            blocks=self.allocated_compressed_blocks,
            requested=self._topk_row_splits(verify.rows, verify=True),
            page_size=paged["page_size"],
            entries=_shape(paged["page_table"])[3],
            grid=state.compressed_index_cache.device().compute_with_storage_grid_size(),
        )

    def _sparse_indices_one(self, index_query, state, verify, live_mask):
        """QWEN38_QSA_SELECT_ONE: the verify rows' sparse indices ``[1, 1, R, 2080]`` from one program after the score
        gather, bitwise :meth:`_score_blocks_live` and :meth:`_materialize_rows_chunk`; None where those serve."""

        plan = self._select_one_plan(state, verify, live_mask)
        if plan is None:
            return None
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_select

        local_scores = self._local_scores_live(index_query, state, verify.chunk)
        gathered = self._rows_fused.gather_score_pages_live(
            local_scores, plan.rows, plan.blocks, verify.chunk.topk_valid_length, cluster_axis=TP_AXIS
        )
        _deallocate(local_scores)
        sparse_indices = qsa_select.select_one(gathered, verify.position, _paged_kwargs(state)["page_table"], plan)
        _deallocate(gathered)
        _require_shape(sparse_indices, (1, 1, plan.rows, SPARSE_INDEX_CAPACITY), "one-program QSA sparse indices")
        _retag_tensor(sparse_indices, reference=self.sentinel_pad, shard_dim=None)
        self.mesh_contract.validate_tensor(sparse_indices, placement=TensorPlacement.REPLICATED)
        return sparse_indices

    def _score_blocks_live(self, index_query, state, chunk, live_mask):
        """:meth:`_score_blocks_chunk` on the 32-row verify tile with only its first R score rows gathered and merged
        (qsa_rows program 1 at R rows, ``live_mask`` the pass's R-row block mask): ``[1, 1, R, blocks]``."""

        dram = ttnn.DRAM_MEMORY_CONFIG
        blocks = self.allocated_compressed_blocks
        live_rows = _shape(live_mask)[2]
        _require_shape(live_mask, (1, 1, live_rows, blocks), "live QSA block mask")
        local_scores = self._local_scores_live(index_query, state, chunk)
        if self._live_score_width(chunk):
            # QW1: only the live pages below the top-k's device bound are copied, gathered and merged
            masked = self._rows_fused.score_blocks_rows_live(
                local_scores, live_mask, chunk.topk_valid_length, cluster_axis=TP_AXIS
            )
            _deallocate(local_scores)
            _retag_tensor(masked, reference=state.compressed_index_cache, shard_dim=None)
            self.mesh_contract.validate_tensor(masked, placement=TensorPlacement.REPLICATED)
            _require_shape(masked, (1, 1, live_rows, blocks), "masked QSA live block scores")
            return masked
        score_rows = ttnn.slice(local_scores, (0, 0, 0, 0), (1, 1, live_rows, blocks), memory_config=dram)
        _deallocate(local_scores)
        self.mesh_contract.mark_local_partial(
            score_rows, replicated_reference=state.compressed_index_cache, expected_shape=(1, 1, live_rows, blocks)
        )
        masked = self._rows_fused.score_blocks_rows(score_rows, live_mask, cluster_axis=TP_AXIS)
        _deallocate(score_rows)
        _retag_tensor(masked, reference=state.compressed_index_cache, shard_dim=None)
        self.mesh_contract.validate_tensor(masked, placement=TensorPlacement.REPLICATED)
        _require_shape(masked, (1, 1, live_rows, blocks), "masked QSA live block scores")
        return masked

    def _sparse_indices_slab(
        self,
        index_query,
        state: Qwen38TTNNQSAGenericState,
        chunk: Qwen38TTNNQSAChunkInputs,
        constants: Qwen38TTNNQSAChunkConstants,
    ):
        """The slab's block selection in ``SLAB_SCORE_BLOCK_ROWS``-row blocks: per block the query tiles scored
        (Sq = 32 calls), the score all-reduce, the causal block mask from the complete-block column by a broadcast
        comparison, ``topk_large_indices``; then the sparse index rows over every row as the chunk forms build them.
        The masks are the ones ``chunk.block_masks`` carries (derived once per slab, bitwise these) or, when the hoist
        is not admitted, derived per layer below.

        With a score width (``chunk.score_blocks``) everything above runs on the row's first
        ``score_blocks`` columns: the indexer's logical k is the first ``score_blocks`` compressed rows plus the window
        tile (a paged state's table rows; a flat cache's leading rows, cut once per call), and each score tile's
        indexer call stops at its score block's top-k bound on device (``kv_len_tensor``); the columns past the bound
        are never read (the bounded top-k)."""

        dram = ttnn.DRAM_MEMORY_CONFIG
        rows = constants.rows
        blocks = self.allocated_compressed_blocks if chunk.score_blocks is None else chunk.score_blocks
        narrowed = blocks != self.allocated_compressed_blocks
        fused_slab = None
        if chunk.row_keep_bits is None:
            # derive_qsa_chunk_inputs left keep / fill to the qsa_slab programs (slab_select_fused)
            from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_slab as fused_slab
        arange_row = constants.arange_blocks_row if chunk.score_arange_row is None else chunk.score_arange_row
        index_kwargs = _paged_indexer_kwargs(state, blocks)
        index_cache = state.compressed_index_cache
        if narrowed and not index_kwargs:
            index_cache = ttnn.slice(
                state.compressed_index_cache,
                (0, 0, 0, 0),
                (1, 1, blocks + ttnn.TILE_SIZE, INDEX_HEAD_DIM),
                memory_config=dram,
            )
        slab_score = getattr(self, "_slab_score_fused", None)
        if slab_score is not None and not _slab_score_admits(blocks, chunk):
            slab_score = None
        gathered_query = None
        if slab_score is not None:
            # TP2 (qsa_slab_score, W39): each device scores both head pairs off the gathered rotated index query (the
            # [1, 2, rows, 128] local heads -> [1, 4, rows, 128], device 0's heads first: 4 KB a row), so the score
            # rows need no all-gather. Pair A (heads 0-1) is device 0's partial of the chain and pair B device 1's,
            # each from the same indexer program on the same operands (the gate is one constant for every head).
            gathered_query = ttnn.all_gather(index_query, dim=1, cluster_axis=TP_AXIS, memory_config=dram)
            _require_shape(gathered_query, (1, INDEX_QUERY_HEADS, rows, INDEX_HEAD_DIM), "gathered QSA index query")
        block_ids_parts = []
        for start in range(0, rows, SLAB_SCORE_BLOCK_ROWS):
            # the score block's own search bound (its last row's complete blocks)
            bound = chunk.topk_valid_lengths[start // SLAB_SCORE_BLOCK_ROWS] if chunk.topk_valid_lengths else None
            # the indexer stops at the same bound
            index_bound = _indexer_bound(bound)
            score_block = getattr(self, "_slab_score_block_fused", None)
            if slab_score is not None and score_block is not None:
                paged = (
                    {"page_table": index_kwargs["page_table"], "page_size": COMPRESS_RATIO * index_kwargs["paged_block_rows"]}
                    if index_kwargs
                    else {}
                )
                masked = score_block(
                    gathered_query,
                    index_cache,
                    self.index_gate,
                    chunk.kv_block_start,
                    start,
                    blocks,
                    INDEXER_MASK_VALUE,
                    index_bound.get("kv_len_tensor"),
                    **paged,
                )
                _retag_tensor(masked, reference=state.compressed_index_cache, shard_dim=None)
                self.mesh_contract.validate_tensor(masked, placement=TensorPlacement.REPLICATED)
                _require_shape(masked, (1, 1, SLAB_SCORE_BLOCK_ROWS, blocks), "masked QSA slab block scores")
            elif slab_score is not None:
                partials = ([], [])
                for tile_start in range(start, start + SLAB_SCORE_BLOCK_ROWS, CHUNK_ROWS):
                    for pair, heads in enumerate(
                        ((0, INDEX_QUERY_HEADS_PER_DEVICE), (INDEX_QUERY_HEADS_PER_DEVICE, INDEX_QUERY_HEADS))
                    ):
                        query_tile = ttnn.slice(
                            gathered_query,
                            (0, heads[0], tile_start, 0),
                            (1, heads[1], tile_start + CHUNK_ROWS, INDEX_HEAD_DIM),
                            memory_config=dram,
                        )
                        partials[pair].append(
                            ttnn.experimental.indexer_score_dsa(
                                query_tile,
                                index_cache,
                                self.index_gate,
                                chunk_start_idx=blocks,
                                compute_kernel_config=self.indexer_compute_config,
                                seq_shard_axes=[STAGING_AXIS],
                                **index_bound,
                                **index_kwargs,
                            )
                        )
                        _deallocate(query_tile)
                masked = slab_score(partials[0], partials[1], chunk.kv_block_start, start, blocks, INDEXER_MASK_VALUE)
                _deallocate(*partials[0], *partials[1])
                # generic_op leaves the allocation's topology: stamp the placement the chain's add would have given it
                _retag_tensor(masked, reference=state.compressed_index_cache, shard_dim=None)
                self.mesh_contract.validate_tensor(masked, placement=TensorPlacement.REPLICATED)
                _require_shape(masked, (1, 1, SLAB_SCORE_BLOCK_ROWS, blocks), "masked QSA slab block scores")
            else:
                score_tiles = []
                for tile_start in range(start, start + SLAB_SCORE_BLOCK_ROWS, CHUNK_ROWS):
                    query_tile = ttnn.slice(
                        index_query,
                        (0, 0, tile_start, 0),
                        (1, INDEX_QUERY_HEADS_PER_DEVICE, tile_start + CHUNK_ROWS, INDEX_HEAD_DIM),
                        memory_config=dram,
                    )
                    local_scores = ttnn.experimental.indexer_score_dsa(
                        query_tile,
                        index_cache,
                        self.index_gate,
                        chunk_start_idx=blocks,
                        compute_kernel_config=self.indexer_compute_config,
                        seq_shard_axes=[STAGING_AXIS],
                        **index_bound,
                        **index_kwargs,
                    )
                    _deallocate(query_tile)
                    score_tiles.append(
                        ttnn.slice(local_scores, (0, 0, 0, 0), (1, 1, CHUNK_ROWS, blocks), memory_config=dram)
                    )
                    _deallocate(local_scores)
                score_rows = ttnn.concat(score_tiles, dim=2, memory_config=dram)
                _deallocate(*score_tiles)
                self.mesh_contract.mark_local_partial(
                    score_rows,
                    replicated_reference=state.compressed_index_cache,
                    expected_shape=(1, 1, SLAB_SCORE_BLOCK_ROWS, blocks),
                )
                # The mask: block b of row j is hidden when b >= complete(j) (slab_block_mask), the layer's own
                # (derived after the all-reduce) or the hoisted one (bitwise: the same function on the same operands,
                # once per slab).
                hoisted = bool(chunk.block_masks)
                scores = _sum_over_tp(score_rows, self.collective_topology)
                if hoisted:
                    mask = chunk.block_masks[start // SLAB_SCORE_BLOCK_ROWS]
                elif fused_slab:
                    # the same mask from the slab position on one data-movement program (fused/qsa_slab, bitwise)
                    mask = fused_slab.block_mask(
                        chunk.kv_block_start, start, SLAB_SCORE_BLOCK_ROWS, blocks, INDEXER_MASK_VALUE
                    )
                else:
                    mask = slab_block_mask(chunk.complete_blocks_col, arange_row, start, INDEXER_MASK_VALUE)
                masked = ttnn.add(scores, mask, memory_config=dram, fast_and_approximate_mode=False)
                _deallocate(scores, *(() if hoisted else (mask,)))
                _require_shape(masked, (1, 1, SLAB_SCORE_BLOCK_ROWS, blocks), "masked QSA slab block scores")
            block_ids_parts.append(
                ttnn.experimental.topk_large_indices(masked, k=BLOCK_TOPK, **_topk_bound(bound), fused_long_rows=True)
            )
            _deallocate(masked)
        if index_cache is not state.compressed_index_cache:
            _deallocate(index_cache)
        if gathered_query is not None:
            _deallocate(gathered_query)
        if len(block_ids_parts) == 1:
            block_ids = block_ids_parts[0]  # ttnn.concat of one tensor returns it (an alias): the part is the result
        else:
            block_ids = ttnn.concat(block_ids_parts, dim=2, memory_config=dram)
            _deallocate(*block_ids_parts)
        _require_shape(block_ids, (1, 1, rows, BLOCK_TOPK), "top-k QSA slab block IDs")
        if block_ids.dtype != ttnn.uint32 or block_ids.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(
                f"topk_large_indices must return UINT32 ROW_MAJOR block IDs, got {tensor_metadata(block_ids)}"
            )
        if fused_slab:
            # the expansion, keep / fill and the paged translation from the slab position (fused/qsa_slab, bitwise)
            sparse_indices = fused_slab.select(block_ids, chunk.kv_block_start, **_paged_kwargs(state))
            _deallocate(block_ids)
            _require_shape(sparse_indices, (1, 1, rows, SPARSE_INDEX_CAPACITY), "QSA slab sparse indices")
            _retag_tensor(sparse_indices, reference=self.sentinel_pad, shard_dim=None)
            self.mesh_contract.validate_tensor(sparse_indices, placement=TensorPlacement.REPLICATED)
            return sparse_indices
        # The expansion to token indices: the chunk forms' ops on the slab's row templates.
        starts = ttnn.bitwise_left_shift(block_ids, 2, memory_config=dram)
        _deallocate(block_ids)
        repeated = ttnn.repeat_interleave(starts, repeats=COMPRESS_RATIO, dim=3, memory_config=dram)
        _deallocate(starts)
        expanded = ttnn.add(repeated, constants.block_offsets_rows, memory_config=dram)
        _deallocate(repeated)
        _require_shape(expanded, (1, 1, rows, TOKEN_BUDGET), "expanded QSA slab block indices")
        template = ttnn.concat([expanded, constants.sentinel_pad_rows], dim=3, memory_config=dram)
        _deallocate(expanded)
        kept = ttnn.bitwise_and(template, chunk.row_keep_bits, memory_config=dram)
        _deallocate(template)
        sparse_indices = ttnn.bitwise_or(kept, chunk.row_fill, memory_config=dram)
        _deallocate(kept)
        _require_shape(sparse_indices, (1, 1, rows, SPARSE_INDEX_CAPACITY), "QSA slab sparse indices")
        if sparse_indices.dtype != ttnn.uint32 or sparse_indices.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"sparse QSA indices must be UINT32 ROW_MAJOR, got {tensor_metadata(sparse_indices)}")
        sparse_indices = _paged_selection_ids(self, sparse_indices, state)
        self.mesh_contract.validate_tensor(sparse_indices, placement=TensorPlacement.REPLICATED)
        return sparse_indices

    def _materialize_rows_chunk(
        self,
        masked_scores,
        chunk: Qwen38TTNNQSAChunkInputs,
        constants: Qwen38TTNNQSAChunkConstants,
        *,
        live_rows: int | None = None,
        state=None,
    ):
        """``state`` the generic state (its paging, M4 W16b: the rows come out as pool rows).  ``live_rows`` (the MTP verify's R): with the multi-core top-k on, only the first R score rows are ranked
        (R rows x 22 cores instead of 32 rows x 3) and the block ids of the padding rows past R are zero (block 0,
        always valid); no real row reads them (their outputs are padding, as in :meth:`_sparse_sdpa`)."""

        rows = chunk.rows
        splits = self._topk_row_splits(live_rows, verify=True) if live_rows is not None and live_rows < rows else None
        # QSA_LIVE_ROWS: the live score rows come in already (no slice), the live sparse rows go out (no pad, no 32-row
        # selection)
        live_in = splits is not None and _shape(masked_scores)[2] == live_rows
        dram = ttnn.DRAM_MEMORY_CONFIG
        if splits is not None and not live_in:
            blocks = self.allocated_compressed_blocks
            live_scores = ttnn.slice(masked_scores, (0, 0, 0, 0), (1, 1, live_rows, blocks), memory_config=dram)
            _deallocate(masked_scores)
            masked_scores = live_scores
        block_ids = ttnn.experimental.topk_large_indices(
            masked_scores, k=BLOCK_TOPK, num_row_splits=splits, **_topk_bound(chunk.topk_valid_length)
        )
        _deallocate(masked_scores)
        if live_in:
            sparse_indices = self._selection_row_fused(
                block_ids,
                self.sentinel_pad,
                constants.block_offsets_rows,
                chunk.row_keep_bits,
                chunk.row_fill,
                **_paged_kwargs(state),
            )
            _deallocate(block_ids)
            _require_shape(sparse_indices, (1, 1, live_rows, SPARSE_INDEX_CAPACITY), "live QSA verify sparse indices")
            _retag_tensor(sparse_indices, reference=self.sentinel_pad, shard_dim=None)
            self.mesh_contract.validate_tensor(sparse_indices, placement=TensorPlacement.REPLICATED)
            return sparse_indices
        if splits is not None:
            live_ids = block_ids
            block_ids = ttnn.pad(live_ids, [(0, 0), (0, 0), (0, rows - live_rows), (0, 0)], 0, memory_config=dram)
            _deallocate(live_ids)
        _require_shape(block_ids, (1, 1, rows, BLOCK_TOPK), "top-k QSA chunk block IDs")
        if block_ids.dtype != ttnn.uint32 or block_ids.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(
                f"topk_large_indices must return UINT32 ROW_MAJOR block IDs, got {tensor_metadata(block_ids)}"
            )
        paged_program = (
            _qsa_state_paged(state) and self._selection_row_fused is not None and rows in PAGED_ROWS_SELECTION_FUSED_ROWS
        )
        if paged_program or (self._rows_fused is not None and rows in ROWS_SELECTION_FUSED_ROWS):
            # program 3 of the verify rows family: the integer chain below as the decode selection program on the tile
            # (on a paged state its PAGED form at every admitted width: the chain would add a translation pass)
            select = self._rows_fused.selection_rows if self._rows_fused is not None and rows == CHUNK_ROWS else None
            sparse_indices = (select or self._selection_row_fused)(
                block_ids,
                self.sentinel_pad,
                constants.block_offsets_rows,
                chunk.row_keep_bits,
                chunk.row_fill,
                **_paged_kwargs(state),
            )
            _deallocate(block_ids)
            _require_shape(sparse_indices, (1, 1, rows, SPARSE_INDEX_CAPACITY), "fused QSA verify sparse indices")
            _retag_tensor(sparse_indices, reference=self.sentinel_pad, shard_dim=None)
            self.mesh_contract.validate_tensor(sparse_indices, placement=TensorPlacement.REPLICATED)
            return sparse_indices
        starts = ttnn.bitwise_left_shift(block_ids, 2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(block_ids)
        repeated = ttnn.repeat_interleave(starts, repeats=COMPRESS_RATIO, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(starts)
        expanded = ttnn.add(repeated, constants.block_offsets_rows, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(repeated)
        _require_shape(expanded, (1, 1, rows, TOKEN_BUDGET), "expanded QSA chunk block indices")
        template = ttnn.concat([expanded, constants.sentinel_pad_rows], dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(expanded)
        kept = ttnn.bitwise_and(template, chunk.row_keep_bits, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(template)
        sparse_indices = ttnn.bitwise_or(kept, chunk.row_fill, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(kept)
        _require_shape(sparse_indices, (1, 1, rows, SPARSE_INDEX_CAPACITY), "QSA chunk sparse indices")
        if sparse_indices.dtype != ttnn.uint32 or sparse_indices.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"sparse QSA indices must be UINT32 ROW_MAJOR, got {tensor_metadata(sparse_indices)}")
        sparse_indices = _paged_selection_ids(self, sparse_indices, state)
        self.mesh_contract.validate_tensor(sparse_indices, placement=TensorPlacement.REPLICATED)
        return sparse_indices

    def _fused_kv_rows(self, full_hidden, rows: int):
        """The slab's pair-grouped K and V as one [k | v] linear on the resident prefill weight, cut into two whole-tile
        column slices (literal bounds, as the projection's head slices)."""

        kv = self.prefill_dense.fused_linear(
            full_hidden, "kv", rows, compute_kernel_config=self.projection_compute_config
        )
        k = ttnn.slice(kv, (0, 0, 0, 0), (1, 1, rows, HEAD_DIM), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        v = ttnn.slice(kv, (0, 0, 0, HEAD_DIM), (1, 1, rows, 2 * HEAD_DIM), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(kv)
        self.prefill_dense.retag_sharded(k, v, reference=full_hidden, shard_dim=3)
        return k, v

    def _main_projection_rows(
        self, full_hidden, hidden_tiles, cos, sin, constants: Qwen38TTNNQSAChunkConstants, *, keep_qg: bool = False
    ):
        """-> (q_rotated, gate, k_rotated, v); ``keep_qg``: the qg projection rows in the gate's place (the fused gate
        reads its columns there), no gate head slices."""

        rows = constants.rows
        # the resident [k | v] sibling (prefill_dense) holds one K/V head per device: TP1's two heads run the two linears
        if is_slab_rows(rows) and LOCAL_KV_HEADS == 1 and self.prefill_dense.resident("kv") is not None:
            (qg,) = self._projection_rows(full_hidden, ("qg",), hidden_tiles)
            k, v = self._fused_kv_rows(full_hidden, rows)
        else:
            qg, k, v = self._projection_rows(full_hidden, ("qg", "k", "v"), hidden_tiles)
        self.mesh_contract.validate_tensor(qg, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        self.mesh_contract.validate_tensor(k, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=3)
        self.mesh_contract.validate_tensor(v, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=3)
        _require_shape(qg, (1, 1, rows, 2 * LOCAL_QUERY_WIDTH), "local QSA query/gate rows")
        _require_shape(k, (1, 1, rows, LOCAL_KV_WIDTH), "local pair-grouped K rows")
        _require_shape(v, (1, 1, rows, LOCAL_KV_WIDTH), "local pair-grouped V rows")
        # Head h's [q_h | gate_h] columns are two tile-aligned slices of the row set; the heads stack on
        # dim 1 (whole 32-row tile blocks), so no padded intermediate reaches a reshape or permute.
        q_heads, gate_heads = [], []
        for head in range(QUERY_HEADS_PER_DEVICE):
            start = head * 2 * HEAD_DIM
            q_heads.append(
                ttnn.slice(qg, (0, 0, 0, start), (1, 1, rows, start + HEAD_DIM), memory_config=ttnn.DRAM_MEMORY_CONFIG)
            )
            if keep_qg:
                continue
            gate_heads.append(
                ttnn.slice(
                    qg,
                    (0, 0, 0, start + HEAD_DIM),
                    (1, 1, rows, start + 2 * HEAD_DIM),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            )
        q = ttnn.concat(q_heads, dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if keep_qg:
            gate = qg
        else:
            _deallocate(qg)
            gate = ttnn.concat(gate_heads, dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _retag_tensor(gate, reference=full_hidden, shard_dim=1)
            _require_shape(gate, (1, QUERY_HEADS_PER_DEVICE, rows, HEAD_DIM), "local QSA gate head rows")
        _deallocate(*q_heads, *gate_heads)
        _retag_tensor(q, reference=full_hidden, shard_dim=1)
        _require_shape(q, (1, QUERY_HEADS_PER_DEVICE, rows, HEAD_DIM), "local QSA query head rows")
        _retag_tensor(k, reference=full_hidden, shard_dim=1)
        _retag_tensor(v, reference=full_hidden, shard_dim=1)

        q_norm = ttnn.rms_norm(
            q,
            epsilon=self.rms_norm_eps,
            weight=self.weights.q_norm,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(q)
        k_rotated = self._normed_rotated_keys(k, cos, sin, rows, full_hidden)
        q_rotated = apply_partial_rope_prefill(q_norm, cos, sin, QUERY_HEADS_PER_DEVICE, ROPE_DIM)
        _deallocate(q_norm)
        _retag_tensor(q_rotated, reference=full_hidden, shard_dim=1)
        for value in (k_rotated, v):
            self.mesh_contract.validate_tensor(value, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=1)
        _require_shape(q_rotated, (1, QUERY_HEADS_PER_DEVICE, rows, HEAD_DIM), "rotated QSA query head rows")
        _require_shape(k_rotated, (1, 1, rows, LOCAL_KV_WIDTH), "rotated pair-grouped K rows")
        return q_rotated, gate, k_rotated, v

    def _write_packed_kv_chunk(
        self,
        state: Qwen38TTNNQSAGenericState,
        chunk_state: Qwen38TTNNQSAChunkState,
        key,
        value,
        chunk: Qwen38TTNNQSAChunkInputs,
    ) -> None:
        rows = chunk.rows
        packed_tiled = ttnn.concat([value, key], dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(value, key)
        _require_shape(packed_tiled, (1, 1, rows, KV_ROW_WIDTH), "packed QSA chunk KV slab")
        kept = ttnn.copy(packed_tiled, chunk_state.kept_kv)
        if kept is not None and _tensor_key(kept) != _tensor_key(chunk_state.kept_kv):
            raise RuntimeError("QSA chunk KV slab was not kept in place")
        # The whole slab, untilized once, lands at row P (the decode's staging write with every row real).
        slab_row_major = ttnn.to_layout(packed_tiled, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(packed_tiled)
        self._write_kv_slab_rows(state, slab_row_major, chunk)

    def _write_kv_slab_rows(self, state: Qwen38TTNNQSAGenericState, slab_row_major, chunk: Qwen38TTNNQSAChunkInputs):
        """The ROW_MAJOR packed ``[v | k]`` rows of the chunk into the KV cache at row P (paged: its pages); consumes
        ``slab_row_major``."""

        rows = chunk.rows
        _retag_tensor(slab_row_major, reference=state.packed_kv_cache, shard_dim=1)
        _require_shape(slab_row_major, (1, 1, rows, KV_ROW_WIDTH), "row-major QSA chunk KV slab")
        self.mesh_contract.validate_tensor(slab_row_major, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=1)
        if self._generic_paged(state):
            self._scatter_kv_rows_paged(state, slab_row_major, chunk.kv_block_start, rows=rows)
            _deallocate(slab_row_major)
            return
        result = ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            state.packed_kv_cache,
            slab_row_major,
            self.slot_zero,
            chunk.kv_block_start,
            0,  # layer_idx inside this one-layer cache
            1,  # num_layers
            STAGING_AXIS,
        )
        if _tensor_key(result) != _tensor_key(state.packed_kv_cache):
            raise RuntimeError("row-major QSA chunk KV update was not in place")
        _deallocate(slab_row_major)

    def _sparse_value_attention_rows(
        self,
        query,
        gate,
        sparse_indices,
        state,
        constants: Qwen38TTNNQSAChunkConstants,
        *,
        sparse_query=None,
        qg_ws=None,
        live_rows: int | None = None,
        kv_end: int | None = None,
        prefill_qg=None,
        gated_memory_config=None,
        qg_owned: bool = True,
        qg_first: int = 0,
    ):
        # q = [zeros | Q at its group's K columns] per local head over the rows, untilized, the zero heads appended
        # (_sparse_query) -- unless a fused tail built it (``sparse_query``: the verify rows' main tail, 32 heads, or
        # the slab's qsa_prefill.qk_tail_rows; ``query`` is None then).  ``prefill_qg``: the slab's qg projection rows in
        # place of ``gate`` (the fused gate reads the gate columns there; otherwise the chain's gate is cut from it).
        rows = constants.rows
        if sparse_query is None:
            heads = sparse_query_heads(self._sdpa_one_core_per_row(rows, live_rows))
            sparse_query = self._sparse_query(
                query, constants.zero_value_half_rows, rows, state.packed_kv_cache, heads=heads
            )
        else:
            heads = _shape(sparse_query)[1] if prefill_qg is not None else SPARSE_QUERY_HEADS
        query_rows = _shape(sparse_query)[2]  # D40 D: the fused main tail's R live rows, or the tile's
        if query_rows != rows and query_rows != live_rows:
            raise RuntimeError(f"a sparse query of {query_rows} rows serves {rows} rows (live {live_rows})")
        _require_shape(sparse_query, (1, heads, query_rows, KV_ROW_WIDTH), "padded sparse QSA query rows")
        if sparse_query.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"padded sparse QSA query rows must be ROW_MAJOR, got {tensor_metadata(sparse_query)}")
        # D40 D: program 5 reads the live rows' attention itself (the tile rows past it are zero): no pad back to the tile
        live_view = QSA_LIVE_VIEWS and qg_ws is not None and self._post_attention_rows is not None
        sparse_output = self._sparse_sdpa(
            sparse_query,
            state.packed_kv_cache,
            sparse_indices,
            live_rows=live_rows,
            kv_end=kv_end,
            state=state,
            pad_to=None if live_view else rows,
        )
        if _shape(sparse_output)[2] != rows and not (
            self._post_attention_rows is not None and self._post_attention_rows_admits(sparse_output, qg_ws, qg_first)
        ):
            # program 5 refuses the live rows: the chain's tile
            sparse_output = self._pad_live_output(sparse_output, rows)
        if qg_ws is not None:
            # the verify tile under program 5 (qsa_rows_post_attention): the qg shard came instead of the chain's
            # gate.  The program serves the row-tile form it admits; any other form takes the chain's gate from it.
            admitted = self._post_attention_rows is not None and self._post_attention_rows_admits(
                sparse_output, qg_ws, qg_first
            )
            if admitted:
                # DQ1's shared verify body lands the gated rows in DRAM (merged before one out-projection), owns qg
                local_flat = self._post_attention_rows(
                    sparse_output,
                    qg_ws,
                    memory_config=gated_memory_config or self.out_act_memory_config,
                    qg_first=qg_first,
                )
                _deallocate(sparse_output)
                if qg_owned:
                    _deallocate(qg_ws)
                _retag_tensor(local_flat, reference=state.packed_kv_cache, shard_dim=3)
                self.mesh_contract.validate_tensor(local_flat, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
                _require_shape(local_flat, (1, 1, rows, LOCAL_QUERY_WIDTH), "fused gated QSA attention rows")
                return local_flat
            gate = self._gate_from_qg(qg_ws, rows, state.packed_kv_cache, qg_first=qg_first)
        if prefill_qg is not None:
            gate_rows = self._prefill_gate
            if gate_rows is not None and gate_rows.gate_admits(sparse_output, prefill_qg, rows):
                local_flat = gate_rows.gate_rows(sparse_output, prefill_qg, rows=rows)
                _deallocate(sparse_output, prefill_qg)
                _retag_tensor(local_flat, reference=state.packed_kv_cache, shard_dim=3)
                self.mesh_contract.validate_tensor(local_flat, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
                _require_shape(local_flat, (1, 1, rows, LOCAL_QUERY_WIDTH), "fused gated QSA attention rows")
                return local_flat
            gate = self._gate_from_qg(prefill_qg, rows, state.packed_kv_cache)
        local = self._local_attention_heads(sparse_output, rows)
        local_tiled = ttnn.to_layout(local, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(local)
        _retag_tensor(local_tiled, reference=gate, shard_dim=1)
        activated_gate = ttnn.sigmoid(gate, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        gated = ttnn.mul(local_tiled, activated_gate, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(local_tiled, activated_gate, gate)
        _require_shape(gated, (1, QUERY_HEADS_PER_DEVICE, rows, HEAD_DIM), "gated QSA attention head rows")
        # Head-major -> one [1,1,rows,1536] row set: six whole-tile head slices concatenated on the last dim
        # (the 1-row path's flatten is a view only at S = 1).
        heads = [
            ttnn.slice(gated, (0, head, 0, 0), (1, head + 1, rows, HEAD_DIM), memory_config=ttnn.DRAM_MEMORY_CONFIG)
            for head in range(QUERY_HEADS_PER_DEVICE)
        ]
        _deallocate(gated)
        local_flat = ttnn.concat(heads, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(*heads)
        _retag_tensor(local_flat, reference=state.packed_kv_cache, shard_dim=3)
        self.mesh_contract.validate_tensor(local_flat, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        _require_shape(local_flat, (1, 1, rows, LOCAL_QUERY_WIDTH), "flat QSA attention rows")
        return local_flat

    def _project_output_rows(self, local_attention, full_hidden, constants: Qwen38TTNNQSAChunkConstants):
        rows = constants.rows
        slab = is_slab_rows(rows)
        # The out-proj is a DRAM-sharded decode linear: one row tile per call, the partials concatenated; the
        # slab runs one 2D-multicast matmul on an interleaved copy of the weight.
        # program 5 of the rows family lands the gated rows in the shard already: no move, one owner
        in_shard = rows == CHUNK_ROWS and local_attention.memory_config() == self.out_act_memory_config
        attention_tiles = (
            [local_attention if in_shard else ttnn.to_memory_config(local_attention, self.out_act_memory_config)]
            if rows == CHUNK_ROWS
            else []
            if slab
            else dram_sharded_row_tiles(local_attention, self.out_act_memory_config)
        )
        partial_tiles = []
        for attention_ws in attention_tiles:
            local_partial_ws = ttnn.linear(
                attention_ws,
                self.weights.out,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.out_program_config,
                compute_kernel_config=self.projection_compute_config,
            )
            _deallocate(attention_ws)
            partial_tiles.append(ttnn.to_memory_config(local_partial_ws, ttnn.DRAM_MEMORY_CONFIG))
            _deallocate(local_partial_ws)
        if slab:
            local_partial = prefill_linear(
                local_attention,
                self.weights.out,
                self._slab_program_config(rows, LOCAL_QUERY_WIDTH, HIDDEN_SIZE),
                compute_kernel_config=self.projection_compute_config,
            )
        if not in_shard:
            _deallocate(local_attention)  # in the shard it was the linear's input and is freed above
        if slab:
            pass
        elif rows == CHUNK_ROWS:
            local_partial = partial_tiles[0]
        else:
            local_partial = ttnn.concat(partial_tiles, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(*partial_tiles)
        output = self._scatter_output(local_partial, full_hidden, rows)
        _require_shape(output, (1, 1, rows, LOCAL_HIDDEN_SIZE), "QSA output projection rows")
        if output.dtype != ttnn.bfloat16:
            raise RuntimeError(f"QSA output projection rows must be BF16, got {tensor_metadata(output)}")
        self.mesh_contract.validate_tensor(output, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        return output

    def row_group_serves(self, passes) -> bool:
        """Whether :meth:`forward_row_group_generic` runs these row-group passes (``(chunk_state, chunk factory,
        constants, rope_rows, start)``): ``qsa_prefill_row_group`` on (TP2) with the fused query / key tails and gate,
        every pass a slab of its constants' rows, starting where the previous ended."""

        from models.demos.blackhole.qwen38_flash_next.ttnn import fused as fused_kernels

        if not passes or self._prefill_gate is None or not fused_kernels.enabled(fused_kernels.qsa_prefill.ROW_GROUP_NAME):
            return False
        start = 0
        for chunk_state, _chunk, constants, rope_rows, first in passes:
            rows = constants.rows
            if first != start or chunk_state.rows != rows or not self._slab_qk_tail_serves(rows) or rope_rows is None:
                return False
            start += rows
        return True

    def _row_group_inputs(self, attention_input, rows: int):
        """The row group's gathered hidden rows (the GR read's fabric gather when it ran one, else the all-gather) and
        its projections over every row: (full hidden, index query, raw index key, qg, [k | v])."""

        from models.demos.blackhole.qwen38_flash_next.ttnn import fused as fused_kernels

        _require_shape(attention_input, (1, 1, rows, LOCAL_HIDDEN_SIZE), "QSA row-group hidden rows")
        self.mesh_contract.validate_tensor(attention_input, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        full_hidden = fused_kernels.gr_rows.take_gathered(attention_input)
        if full_hidden is None:
            full_hidden = _gather_hidden(attention_input, ttnn.DRAM_MEMORY_CONFIG)
        else:
            _retag_tensor(full_hidden, reference=attention_input, shard_dim=None)
        _require_shape(full_hidden, (1, 1, rows, HIDDEN_SIZE), "QSA row-group hidden rows all-gather")
        self.mesh_contract.validate_tensor(full_hidden, placement=TensorPlacement.REPLICATED)
        index_q, raw_key, qg = self._projection_rows(full_hidden, ("index_q", "index_k", "qg"), one_call=True)
        kv = self.prefill_dense.fused_linear(
            full_hidden, "kv", rows, compute_kernel_config=self.projection_compute_config, k_cap=ROW_GROUP_KV_K_CAP
        )
        self.mesh_contract.validate_tensor(index_q, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        self.mesh_contract.validate_tensor(raw_key, placement=TensorPlacement.REPLICATED)
        self.mesh_contract.validate_tensor(qg, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        _require_shape(index_q, (1, 1, rows, INDEX_QUERY_HEADS_PER_DEVICE * INDEX_HEAD_DIM), "row-group index query")
        _require_shape(raw_key, (1, 1, rows, INDEX_HEAD_DIM), "row-group raw index keys")
        _require_shape(qg, (1, 1, rows, 2 * LOCAL_QUERY_WIDTH), "row-group QSA query/gate rows")
        return full_hidden, index_q, raw_key, qg, kv

    def _row_group_output(self, gated, full_hidden, rows: int):
        """The out-projection and its reduce-scatter over the row group's gated rows (consumed)."""

        _retag_tensor(gated, reference=full_hidden, shard_dim=3)
        self.mesh_contract.validate_tensor(gated, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        # T13: the slab's config extended over the row group with the tuned K / M blocks (fp32 DEST, no L1 acc: bitwise)
        partial = prefill_linear(
            gated,
            self.weights.out,
            self.prefill_dense.tuned_program_config(
                rows, LOCAL_QUERY_WIDTH, HIDDEN_SIZE, k_cap=ROW_GROUP_OUT_K_CAP, weight_dtype=self.weights.weight_dtype
            ),
            compute_kernel_config=self.projection_compute_config,
        )
        _deallocate(gated)
        output = self._scatter_output(partial, full_hidden, rows)
        _require_shape(output, (1, 1, rows, LOCAL_HIDDEN_SIZE), "QSA row-group output rows")
        self.mesh_contract.validate_tensor(output, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        return output

    def forward_row_group_generic(self, attention_input, state: Qwen38TTNNQSAGenericState, passes):
        """T9: the row group's QSA attention with the projections and collectives over the group (bitwise the per-pass
        :meth:`forward_chunk_generic`): the hidden all-gather (or the GR read's fabric gather), the index, qg and
        [k | v] linears and, after the passes, the out-projection and its reduce-scatter run once over its R rows; per
        pass (in order: each pass's cache writes precede its attention, as there) the index tail and compressed-index
        write, the sparse indices, ``qk_tail_rows`` at the pass's row offset with the KV write, sparse_sdpa and
        ``gate_rows`` into the group's gated rows. ``passes``: ``(chunk_state, chunk factory, constants, rope_rows,
        start)`` (:meth:`row_group_serves`). The input is left for the caller. Returns ``[1, 1, R, 640 / TP]``."""

        self._validate_generic_state(state)
        rows = sum(constants.rows for _state, _chunk, constants, _rope, _start in passes)
        full_hidden, index_q, raw_key, qg, kv = self._row_group_inputs(attention_input, rows)
        gated = fp_allocate_rows(rows, LOCAL_QUERY_WIDTH, qg.device())
        try:
            for chunk_state, chunk_factory, constants, rope_rows, start in passes:
                chunk = chunk_factory()
                try:
                    self._row_group_pass(
                        state, chunk_state, chunk, constants, rope_rows, start, full_hidden, index_q, raw_key, qg, kv,
                        gated,
                    )
                finally:
                    chunk.deallocate()
        finally:
            _deallocate(index_q, raw_key, qg, kv)
        output = self._row_group_output(gated, full_hidden, rows)
        _deallocate(full_hidden)
        return output

    def _row_group_pass(
        self, state, chunk_state, chunk, constants, rope_rows, start, full_hidden, index_q, raw_key, qg, kv, gated
    ) -> None:
        """One pass of :meth:`forward_row_group_generic`: forward_chunk_generic's per-pass work on the group's
        projections at row ``start``, its gated rows into ``gated`` there."""

        self._validate_chunk_state(chunk_state)
        rows = constants.rows
        if chunk_state.rows != rows or chunk.rows != rows:
            raise ValueError(
                f"QSA chunk constants ({rows} rows), state ({chunk_state.rows}) and inputs ({chunk.rows}) disagree"
            )
        cos, sin = rope_rows.cos, rope_rows.sin
        self._validate_rope_rows(cos, sin, rows, "QSA chunk RoPE")
        self._validate_rope_rows(
            rope_rows.block_start_cos,
            rope_rows.block_start_sin,
            constants.block_tiles * CHUNK_ROWS,
            "QSA chunk block-start RoPE",
        )
        self._validate_chunk_inputs(chunk)
        dram = ttnn.DRAM_MEMORY_CONFIG
        width = INDEX_QUERY_HEADS_PER_DEVICE * INDEX_HEAD_DIM
        pass_index_q = ttnn.slice(index_q, (0, 0, start, 0), (1, 1, start + rows, width), memory_config=dram)
        pass_raw_key = ttnn.slice(raw_key, (0, 0, start, 0), (1, 1, start + rows, INDEX_HEAD_DIM), memory_config=dram)
        _retag_tensor(pass_index_q, reference=full_hidden, shard_dim=3)
        _retag_tensor(pass_raw_key, reference=full_hidden, shard_dim=None)
        index_query = self._index_query_tail(pass_index_q, cos, sin, rows, full_hidden)
        self._write_compressed_index_chunk(
            state, chunk_state, pass_raw_key, rope_rows.block_start_cos, rope_rows.block_start_sin, chunk, constants
        )
        sparse_indices = self._sparse_indices_slab(index_query, state, chunk, constants)
        _deallocate(index_query)
        kv_end = chunk.kv_valid_rows
        if kv_end is None and chunk.score_blocks is not None:
            kv_end = COMPRESS_RATIO * chunk.score_blocks
        heads = sparse_query_heads(self._sdpa_one_core_per_row(rows))
        tail = self._prefill_qk_tail
        sparse_query, slab = tail.qk_tail_rows(
            qg,
            kv,
            self.weights.q_norm,
            self.weights.k_norm,
            cos,
            sin,
            rows=rows,
            sparse_heads=heads,
            eps=self.rms_norm_eps,
            qg_row=start,
            kv_row=start,
        )
        _retag_tensor(sparse_query, reference=state.packed_kv_cache, shard_dim=1)
        self._write_kv_slab_rows(state, slab, chunk)
        sparse_output = self._sparse_sdpa(
            sparse_query, state.packed_kv_cache, sparse_indices, live_rows=None, kv_end=kv_end, state=state
        )
        _deallocate(sparse_indices)
        if not self._prefill_gate.gate_admits(sparse_output, qg, rows):
            raise RuntimeError(f"qsa_prefill_gate: the row group's attention {tensor_metadata(sparse_output)} not admitted")
        self._prefill_gate.gate_rows(sparse_output, qg, gated, rows=rows, qg_row=start, out_row=start)
        _deallocate(sparse_output)

    def warm_row_group_generic(self, attention_input, passes):
        """Compile the programs :meth:`forward_row_group_generic` runs beyond the per-pass slab ones, touching no state:
        the group's gather, projections, out-projection and reduce-scatter, and per pass the index slices and the
        fused tails / gate at the pass's offsets (on scratch outputs; the attention a zero stand-in). Returns the
        group's (meaningless) output rows; the input is left for the caller."""

        rows = sum(constants.rows for _state, _chunk, constants, _rope, _start in passes)
        full_hidden, index_q, raw_key, qg, kv = self._row_group_inputs(attention_input, rows)
        mesh = qg.device()
        gated = fp_allocate_rows(rows, LOCAL_QUERY_WIDTH, mesh)
        dram = ttnn.DRAM_MEMORY_CONFIG
        width = INDEX_QUERY_HEADS_PER_DEVICE * INDEX_HEAD_DIM
        try:
            for _chunk_state, _chunk, constants, rope_rows, start in passes:
                pass_rows = constants.rows
                _deallocate(
                    ttnn.slice(index_q, (0, 0, start, 0), (1, 1, start + pass_rows, width), memory_config=dram),
                    ttnn.slice(raw_key, (0, 0, start, 0), (1, 1, start + pass_rows, INDEX_HEAD_DIM), memory_config=dram),
                )
                heads = sparse_query_heads(self._sdpa_one_core_per_row(pass_rows))
                sparse_query, slab = self._prefill_qk_tail.qk_tail_rows(
                    qg,
                    kv,
                    self.weights.q_norm,
                    self.weights.k_norm,
                    rope_rows.cos,
                    rope_rows.sin,
                    rows=pass_rows,
                    sparse_heads=heads,
                    eps=self.rms_norm_eps,
                    qg_row=start,
                    kv_row=start,
                )
                _deallocate(sparse_query, slab)
                attention = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([1, heads, pass_rows, HEAD_DIM]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, dram
                )
                self._prefill_gate.gate_rows(attention, qg, gated, rows=pass_rows, qg_row=start, out_row=start)
                _deallocate(attention)
        finally:
            _deallocate(index_q, raw_key, qg, kv)
        output = self._row_group_output(gated, full_hidden, rows)
        _deallocate(full_hidden)
        return output

    def _slab_qk_tail_serves(self, rows: int) -> bool:
        """Whether the slab's query / key tails run as qsa_prefill.qk_tail_rows: admitted (TP2), slab rows, the resident
        [k | v] linear (one local K/V head)."""

        return (
            self._prefill_qk_tail is not None
            and is_slab_rows(rows)
            and LOCAL_KV_HEADS == 1
            and self.prefill_dense.resident("kv") is not None
        )

    def _slab_qk_tail(self, full_hidden, cos, sin, state, chunk, constants: Qwen38TTNNQSAChunkConstants):
        """The slab's qg and [k | v] linears, then qk_tail_rows: the sparse query and the packed [v | k] slab, which
        lands in the KV cache here. -> (sparse query, qg rows)."""

        rows = constants.rows
        (qg,) = self._projection_rows(full_hidden, ("qg",), one_call=True)
        kv = self.prefill_dense.fused_linear(
            full_hidden, "kv", rows, compute_kernel_config=self.projection_compute_config
        )
        self.mesh_contract.validate_tensor(qg, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        _require_shape(qg, (1, 1, rows, 2 * LOCAL_QUERY_WIDTH), "local QSA query/gate rows")
        heads = sparse_query_heads(self._sdpa_one_core_per_row(rows))
        tail = self._prefill_qk_tail
        weights = (self.weights.q_norm, self.weights.k_norm)
        if not tail.qk_tail_admits(qg, kv, *weights, cos, sin, rows, heads):
            raise RuntimeError(f"{tail.QK_NAME}: the slab's inputs are not admitted ({tensor_metadata(qg)})")
        sparse_query, slab = tail.qk_tail_rows(
            qg, kv, *weights, cos, sin, rows=rows, sparse_heads=heads, eps=self.rms_norm_eps
        )
        _deallocate(kv)
        _retag_tensor(sparse_query, reference=state.packed_kv_cache, shard_dim=1)
        self._write_kv_slab_rows(state, slab, chunk)
        return sparse_query, qg

    def forward_chunk_generic(
        self,
        hidden_rows,
        state: Qwen38TTNNQSAGenericState,
        chunk_state: Qwen38TTNNQSAChunkState,
        *,
        cos,
        sin,
        block_start_cos,
        block_start_sin,
        chunk: Qwen38TTNNQSAChunkInputs,
        constants: Qwen38TTNNQSAChunkConstants,
    ):
        """Prefill the positions P .. P + rows - 1 of one chunk (P % 32 == 0); same op sequence for every chunk
        of one row count.

        ``state`` is mutated in place (the KV slab at rows P .. P + rows - 1, the rows / 4 compressed blocks
        from P/4; the staging tile and the raw-key ring are left to the eager hand-off, which reads the
        32-row ``chunk_state``).  The RoPE rows are the table lookups at P + j and P + 4i.  Returns the
        ``[1,1,rows,640]`` BF16 TILE hidden-sharded output rows; the input is left for the caller to release.
        """

        self._validate_generic_state(state)
        self._validate_chunk_state(chunk_state)
        rows = constants.rows
        if chunk_state.rows != rows or chunk.rows != rows:
            raise ValueError(
                f"QSA chunk constants ({rows} rows), state ({chunk_state.rows}) and inputs ({chunk.rows}) disagree"
            )
        self._validate_rope_rows(cos, sin, rows, "QSA chunk RoPE")
        self._validate_rope_rows(
            block_start_cos, block_start_sin, constants.block_tiles * CHUNK_ROWS, "QSA chunk block-start RoPE"
        )
        self._validate_chunk_inputs(chunk)
        if constants.allocated_compressed_blocks != self.allocated_compressed_blocks:
            raise ValueError(
                f"QSA chunk constants were built for {constants.allocated_compressed_blocks} blocks, "
                f"the layer has {self.allocated_compressed_blocks}"
            )

        full_hidden = self._all_gather_hidden_rows(hidden_rows, constants)
        hidden_tiles = self._hidden_row_tiles(full_hidden, constants)
        index_query, raw_key = self._index_projection_rows(
            full_hidden, hidden_tiles, cos, sin, constants, then_main=True
        )
        self._write_compressed_index_chunk(
            state, chunk_state, raw_key, block_start_cos, block_start_sin, chunk, constants
        )
        if is_slab_rows(rows):
            sparse_indices = self._sparse_indices_slab(index_query, state, chunk, constants)
            _deallocate(index_query)
        else:
            masked_scores = self._score_blocks_chunk(index_query, state, chunk)
            _deallocate(index_query)
            sparse_indices = self._materialize_rows_chunk(masked_scores, chunk, constants, state=state)

        kv_end = chunk.kv_valid_rows
        if kv_end is None and chunk.score_blocks is not None:
            kv_end = COMPRESS_RATIO * chunk.score_blocks
        if self._slab_qk_tail_serves(rows):
            # T9: the query / key tails as qsa_prefill.qk_tail_rows (bitwise vs the chain below); the slab state's kept
            # [v|k] copy is skipped: only the 32-row chunk state's is read (handoff_chunk_state)
            sparse_query, qg = self._slab_qk_tail(full_hidden, cos, sin, state, chunk, constants)
            local_attention = self._sparse_value_attention_rows(
                None, None, sparse_indices, state, constants, kv_end=kv_end, sparse_query=sparse_query, prefill_qg=qg
            )
        else:
            keep_qg = is_slab_rows(rows) and self._prefill_gate is not None
            query, gate, key, value = self._main_projection_rows(
                full_hidden, hidden_tiles, cos, sin, constants, keep_qg=keep_qg
            )
            if hidden_tiles is not None:
                # the 128-row chunk's L1 activation tiles: freed before sparse_sdpa, whose static CBs fill L1
                _deallocate(*hidden_tiles)
                hidden_tiles = None
            self._write_packed_kv_chunk(state, chunk_state, key, value, chunk)
            local_attention = self._sparse_value_attention_rows(
                query,
                None if keep_qg else gate,
                sparse_indices,
                state,
                constants,
                kv_end=kv_end,
                prefill_qg=gate if keep_qg else None,
            )
        if hidden_tiles is not None:
            _deallocate(*hidden_tiles)
        _deallocate(sparse_indices)
        output = self._project_output_rows(local_attention, full_hidden, constants)
        _deallocate(full_hidden)
        return output

    def handoff_chunk_state(
        self,
        state: Qwen38TTNNQSAGenericState,
        chunk_state: Qwen38TTNNQSAChunkState,
        *,
        ring_select,
        open_block: bool,
    ) -> None:
        """Eager hand-off after the last chunk of a prefill: the generic body's per-token buffers from the kept rows.

        ``kv_staging`` takes the kept ``[v|k]`` slab when the prompt ends inside the last chunk's block (zero when the
        block is complete); ``raw_key_ring`` is ``ring_select @ kept_raw`` (:func:`chunk_handoff_ring_select_rows`). The
        caches need nothing: rows past the prompt are never gathered and the open block's compressed row is rewritten
        from the ring before it is scored.
        """

        self._validate_generic_state(state)
        self._validate_chunk_state(chunk_state)
        if chunk_state.rows != CHUNK_ROWS:
            raise ValueError(f"the QSA hand-off reads the {CHUNK_ROWS}-row chunk state, got {chunk_state.rows} rows")
        _require_shape(ring_select, (1, 1, CHUNK_ROWS, CHUNK_ROWS), "QSA hand-off ring select")
        if ring_select.dtype != ttnn.bfloat16 or ring_select.layout != ttnn.TILE_LAYOUT:
            raise RuntimeError(f"QSA hand-off ring select must be BF16 TILE, got {tensor_metadata(ring_select)}")
        if open_block:
            staged = ttnn.copy(chunk_state.kept_kv, state.kv_staging)
        else:
            staged = ttnn.fill(state.kv_staging, 0.0, output_tensor=state.kv_staging)
        if staged is not None and _tensor_key(staged) != _tensor_key(state.kv_staging):
            raise RuntimeError("QSA KV staging hand-off was not in place")
        # One exact 0/1 selection (HiFi4, fp32 accumulation: one bf16 term times 1.0 plus exact zeros per element)
        # written into the ring itself; the zero rows of the select are the ring's zero rows.
        ring = ttnn.matmul(
            ring_select,
            chunk_state.kept_raw,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
            optional_output_tensor=state.raw_key_ring,
        )
        if ring is not None and _tensor_key(ring) != _tensor_key(state.raw_key_ring):
            raise RuntimeError("QSA raw-key ring hand-off was not in place")

    # ------------------------------------------------------------------ MTP v2 verify (R rows at any P)
    # forward_verify_generic is forward_chunk_generic at an arbitrary P for the R = k + 1 rows of one verify pass, with
    # the cache writes replaced by two-block forms. Nothing is rolled back after a partial accept: KV rows and the
    # compressed blocks P // 4, P // 4 + 1 are written every pass, and rows or blocks past the accepted prefix are
    # finite garbage that the next pass rewrites before any sparse row or per-row mask can expose them. The raw history
    # is the only state with a commit (the GDN FIR history rule). The cache must also hold the next KV block
    # (P & ~31 + 64 <= allocated_context); the host stops verify passes before that.

    def allocate_verify_state(self) -> Qwen38TTNNQSAVerifyState:
        # U6 (MTP): the composed verify body serves every TP (the packed KV row is KV_ROW_WIDTH wide; the fused
        # qsa_rows programs stay TP4-admitted only).
        epoch = self._next_epoch
        self._next_epoch += 1
        self._live_generic_epochs.add(epoch)
        return Qwen38TTNNQSAVerifyState(
            layer_index=self.layer_index,
            epoch=epoch,
            raw_history=self._allocate_replicated_tile_zeros((1, 1, CACHE_WRITE_ROWS, INDEX_HEAD_DIM)),
            raw_rows=self._allocate_replicated_tile_zeros((1, 1, CACHE_WRITE_ROWS, INDEX_HEAD_DIM)),
        )

    def release_verify_state(self, state: Qwen38TTNNQSAVerifyState) -> None:
        self._validate_verify_state(state)
        _deallocate(state.raw_history, state.raw_rows)
        self._live_generic_epochs.remove(state.epoch)

    def _validate_verify_state(self, state: Qwen38TTNNQSAVerifyState) -> None:
        if state.layer_index != self.layer_index:
            raise ValueError(f"QSA verify state belongs to layer {state.layer_index}, expected {self.layer_index}")
        if state.epoch not in self._live_generic_epochs:
            raise ValueError(f"QSA verify state epoch {state.epoch} was not allocated by this module")
        for label, tensor in (("QSA raw history", state.raw_history), ("QSA raw rows", state.raw_rows)):
            _require_shape(tensor, (1, 1, CACHE_WRITE_ROWS, INDEX_HEAD_DIM), label)
            if tensor.dtype != ttnn.bfloat16 or tensor.layout != ttnn.TILE_LAYOUT:
                raise RuntimeError(f"{label} must be BF16 TILE, got {tensor_metadata(tensor)}")
            self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)
        if _tensor_key(state.raw_history) == _tensor_key(state.raw_rows):
            raise RuntimeError("QSA raw history and raw rows must be distinct buffers")

    def _validate_verify_inputs(self, verify: Qwen38TTNNQSAVerifyInputs) -> None:
        self._validate_chunk_inputs(verify.chunk, completed_blocks=1 if verify.single_row else VERIFY_COMPLETED_BLOCKS)
        # (the fused-tail forms of mtp_draft_derive / mtp_verify_derive carry no staging inputs: no select either way)
        if verify.single_row != (verify.kv_block_start_next is None) or (
            verify.kv_read_indices is not None and verify.single_row != (verify.stage_b_select is None)
        ):
            raise RuntimeError(
                f"QSA verify inputs single_row={verify.single_row} must omit exactly the next-block index and select, "
                f"got kv_block_start_next={verify.kv_block_start_next is not None} "
                f"stage_b_select={verify.stage_b_select is not None}"
            )
        for name, tensor, shape, dtype, layout in (
            ("kv_block_start_next", verify.kv_block_start_next, (1, 1, 1, 1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            ("position", verify.position, (1, 1, 1, 1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            ("rows_u32", verify.rows_u32, (1, 1, 1, 1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            ("kv_read_indices", verify.kv_read_indices, (1, 1, CACHE_WRITE_ROWS), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            ("stage_keep", verify.stage_keep, (1, 1, CACHE_WRITE_ROWS, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            (
                "stage_a_select",
                verify.stage_a_select,
                (1, 1, CACHE_WRITE_ROWS, CHUNK_ROWS),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
            ),
            (
                "stage_b_select",
                verify.stage_b_select,
                (1, 1, CACHE_WRITE_ROWS, CHUNK_ROWS),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
            ),
            (
                "pool_select",
                verify.pool_select,
                (1, 1, CHUNK_ROWS, RAW_WINDOW_TILE_ROWS),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
            ),
        ):
            if tensor is None:
                continue  # the single-row form's next-block index and select (checked above); P / R before program 2
            _require_shape(tensor, shape, f"QSA verify input {name}")
            if tensor.dtype != dtype or tensor.layout != layout:
                raise RuntimeError(
                    f"QSA verify input {name} must be {dtype} {layout} {list(shape)}, got {tensor_metadata(tensor)}"
                )

    def sync_verify_raw_history_from_ring(
        self, state: Qwen38TTNNQSAGenericState, verify_state: Qwen38TTNNQSAVerifyState, *, position: int
    ) -> None:
        """Eager mode switch (1-row generic -> verify) at host-known ``P``: history row 2 - i <- ring slot
        ``(P - 1 - i) % 4`` (the raw key of position P - 1 - i; a slot from before the current block has a zero
        pool coefficient, so its stale contents are never pooled).  Rows 3..31 are zeroed."""

        self._validate_generic_state(state)
        self._validate_verify_state(verify_state)
        if isinstance(position, bool) or type(position) is not int or position < 0:
            raise ValueError(f"QSA verify raw-history sync needs a non-negative int position, got {position!r}")
        rows = []
        for back in range(RAW_HISTORY_ROWS, 0, -1):  # positions P - 3, P - 2, P - 1
            slot = (position - back) % COMPRESS_RATIO
            rows.append(
                ttnn.slice(
                    state.raw_key_ring,
                    (0, 0, slot, 0),
                    (1, 1, slot + 1, INDEX_HEAD_DIM),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            )
        combined = ttnn.concat(rows, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(*rows)
        # ttnn.pad inside the input's own tile returns a view of ``combined``: only ``combined`` is released.
        padded = ttnn.pad(
            combined,
            [(0, 0), (0, 0), (0, CACHE_WRITE_ROWS - RAW_HISTORY_ROWS), (0, 0)],
            0.0,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _require_shape(padded, (1, 1, CACHE_WRITE_ROWS, INDEX_HEAD_DIM), "QSA verify raw history tile")
        landed = ttnn.copy(padded, verify_state.raw_history)
        if landed is not None and _tensor_key(landed) != _tensor_key(verify_state.raw_history):
            raise RuntimeError("QSA verify raw history load was not in place")
        _deallocate(combined)

    def handoff_verify_state(
        self,
        state: Qwen38TTNNQSAGenericState,
        verify_state: Qwen38TTNNQSAVerifyState,
        *,
        position: int,
        inputs: Qwen38TTNNQSAHandoffInputs | None = None,
    ) -> None:
        """Eager mode switch (verify -> 1-row generic) at host-known ``P``, after the last pass's commit: the
        staging tile takes the cache block at ``P & ~31`` (rows below ``P % 32`` are the committed rows; the rest
        are rewritten or never gathered), the raw-key ring the open block's raw keys out of the raw history
        (:func:`verify_handoff_ring_select_rows`).  The caches need nothing: the verify path wrote them by position.
        The cache read is the verify body's embedding lookup; every op here is shape-fixed, so one warm covers
        every P.

        ``inputs`` (U18): ``P``'s read indices and ring select already on device (the caller wrote them; no upload
        here, nothing released): the same ops on the same values, so the form can be captured per ring residue."""

        self._validate_generic_state(state)
        self._validate_verify_state(verify_state)
        if isinstance(position, bool) or type(position) is not int or position < 0:
            raise ValueError(f"QSA verify hand-off needs a non-negative int position, got {position!r}")
        replicate = replicate_tensor_2d_mesh_mapper(self.mesh_device)
        page_table = state.paged.page_table if state.paged is not None else None
        if inputs is not None:
            if inputs.page_table is not page_table:
                raise ValueError("the hand-off inputs were written for another page table (or none) than the state's")
            read_indices = inputs.read_indices
        else:
            read_indices = ttnn.from_torch(
                verify_handoff_read_indices_rows(position, page_table),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=replicate,
            )
        looked_up = ttnn.embedding(
            read_indices,
            state.packed_kv_cache,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        resident = ttnn.unsqueeze_to_4D(looked_up) if len(looked_up.shape) == 3 else looked_up
        _retag_tensor(resident, reference=state.packed_kv_cache, shard_dim=1)
        _require_shape(resident, (1, 1, CACHE_WRITE_ROWS, KV_ROW_WIDTH), "QSA hand-off resident KV block rows")
        if resident.dtype != ttnn.bfloat16 or resident.layout != ttnn.TILE_LAYOUT:
            raise RuntimeError(f"QSA hand-off KV block rows must be BF16 TILE, got {tensor_metadata(resident)}")
        staged = ttnn.copy(resident, state.kv_staging)
        if staged is not None and _tensor_key(staged) != _tensor_key(state.kv_staging):
            raise RuntimeError("QSA KV staging verify hand-off was not in place")
        _deallocate(resident)
        if inputs is not None:
            ring_select = inputs.ring_select
        else:
            _deallocate(read_indices)
            ring_select = ttnn.from_torch(
                verify_handoff_ring_select_rows(position),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=replicate,
            )
        ring = ttnn.matmul(
            ring_select,
            verify_state.raw_history,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
            optional_output_tensor=state.raw_key_ring,
        )
        if ring is not None and _tensor_key(ring) != _tensor_key(state.raw_key_ring):
            raise RuntimeError("QSA raw-key ring verify hand-off was not in place")
        if inputs is None:
            _deallocate(ring_select)

    def _raw_window_verify(self, verify_state: Qwen38TTNNQSAVerifyState, raw_rows):
        """``[raw history tile | raw rows tile]``: two whole tiles on dim 2 (the GDN FIR window layout)."""

        window = ttnn.concat([verify_state.raw_history, raw_rows], dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _retag_tensor(window, reference=verify_state.raw_history, shard_dim=None)
        _require_shape(window, (1, 1, RAW_WINDOW_TILE_ROWS, INDEX_HEAD_DIM), "QSA verify raw window")
        return window

    def commit_verify(
        self, verify_state: Qwen38TTNNQSAVerifyState, selectors, *, target: Qwen38TTNNQSAVerifyState | None = None
    ) -> None:
        """``raw_history <- window[a + 1 : a + 4]`` over ``[history | last raw rows]`` (one exact 0/1 selection
        matmul against the pass's ``selectors.history_select``, landing in the persistent history tile).

        With ``target`` the selected history lands in ``target.raw_history`` and ``verify_state`` is read only:
        the draft trace derives the MTP layer's committed history into its own state while the alignment state
        keeps its window for the pass's real commit.
        """

        self._validate_verify_state(verify_state)
        target = verify_state if target is None else target
        self._validate_verify_state(target)
        _require_shape(selectors.history_select, (1, 1, CHUNK_ROWS, RAW_WINDOW_TILE_ROWS), "QSA verify history select")
        if selectors.history_select.dtype != ttnn.bfloat16:
            raise RuntimeError(f"QSA verify history select must be BF16, got {selectors.history_select.dtype}")
        window = self._raw_window_verify(verify_state, verify_state.raw_rows)
        landed = ttnn.matmul(
            selectors.history_select,
            window,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
            optional_output_tensor=target.raw_history,
        )
        if landed is not None and _tensor_key(landed) != _tensor_key(target.raw_history):
            raise RuntimeError("QSA verify raw history select did not land in its persistent buffer")
        _deallocate(window)

    def _write_compressed_index_verify(
        self,
        state: Qwen38TTNNQSAGenericState,
        verify_state: Qwen38TTNNQSAVerifyState,
        raw_key,
        block_start_cos,
        block_start_sin,
        verify: Qwen38TTNNQSAVerifyInputs,
        constants: Qwen38TTNNQSAChunkConstants,
    ) -> None:
        kept = ttnn.copy(raw_key, verify_state.raw_rows)
        if kept is not None and _tensor_key(kept) != _tensor_key(verify_state.raw_rows):
            raise RuntimeError("QSA verify raw rows were not kept in place")
        # Block means of P // 4 (rows 0) and P // 4 + 1 (row 1) as one exact 0.25-select matmul over the raw
        # window (four exact power-of-two products summed in fp32, one bf16 rounding: the ring's quarter-scaled
        # sum), then the decode's norm and block-start RoPE on the whole tile and one paged write per block.
        window = self._raw_window_verify(verify_state, raw_key)
        _deallocate(raw_key)
        pooled = ttnn.matmul(
            verify.pool_select,
            window,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(window)
        _retag_tensor(pooled, reference=state.compressed_index_cache, shard_dim=None)
        _require_shape(pooled, (1, 1, CHUNK_ROWS, INDEX_HEAD_DIM), "pooled verify index keys")
        normalized = ttnn.rms_norm(
            pooled,
            epsilon=self.rms_norm_eps,
            weight=self.weights.index_k_norm,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(pooled)
        rotated = apply_partial_rope_prefill(normalized, block_start_cos, block_start_sin, 1, ROPE_DIM)
        _deallocate(normalized)
        _retag_tensor(rotated, reference=state.compressed_index_cache, shard_dim=None)
        self.mesh_contract.validate_tensor(rotated, placement=TensorPlacement.REPLICATED)
        _require_shape(rotated, (1, 1, CHUNK_ROWS, INDEX_HEAD_DIM), "rotated verify index keys")
        one_row = ttnn.Shape((1, 1, 1, INDEX_HEAD_DIM))
        tile = ttnn.Shape((1, 1, CHUNK_ROWS, INDEX_HEAD_DIM))
        # The blocks the pass can complete: P // 4 and P // 4 + 1, or P // 4 alone for a one-row pass.
        for block, block_index in enumerate(verify.chunk.block_index_i32):
            picked = ttnn.matmul(
                constants.row_selects[block],
                rotated,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                compute_kernel_config=self.compute_config,
            )
            _retag_tensor(picked, reference=rotated, shard_dim=None)
            _require_shape(picked, (1, 1, CHUNK_ROWS, INDEX_HEAD_DIM), f"picked verify compressed row {block}")
            row = ttnn.reshape(picked, one_row, tile)  # a view of picked's tile: row 0 logical
            _retag_tensor(row, reference=rotated, shard_dim=None)
            row_sharded = ttnn.to_memory_config(row, self.compressed_row_memory_config)
            _deallocate(picked)
            result = ttnn.experimental.paged_update_cache(
                state.compressed_index_cache,
                row_sharded,
                update_idxs_tensor=block_index,
                **_paged_table_kwargs(state),
            )
            if _tensor_key(result) != _tensor_key(state.compressed_index_cache):
                raise RuntimeError("compressed QSA verify index update was not in place")
            _deallocate(row_sharded)
        _deallocate(rotated)

    def _index_tail_rows_step(
        self,
        full_hidden,
        cos,
        sin,
        block_start_cos,
        block_start_sin,
        state,
        verify_state: Qwen38TTNNQSAVerifyState,
        verify: Qwen38TTNNQSAVerifyInputs,
        projections=None,
        firsts=(0, 0),
    ):
        """The two index linears on the gathered tile, then the fused index tail of the verify rows (ttnn/fused/qsa_rows
        index_tail_rows) in place of :meth:`_index_query_tail` and :meth:`_write_compressed_index_verify`: the rotated
        index queries ``[1, H, 32, 128]``, ``verify_state.raw_rows`` and the compressed rows of blocks P // 4 (+ 1).
        ``projections`` (DQ1, the shared lanes body): this lane's ``(index_q, raw_key)`` rows in place of the linears
        (the caller's; ``full_hidden`` is the placement reference only)."""

        owned_merged = None
        if projections is None and self.weights.merged_only:
            # a merged-only container (MERGED_ONLY_TP): this step's own merged linear, read through its windows
            owned_merged = self._project_merged(full_hidden)
            projections = (owned_merged, owned_merged)
            firsts = (PROJECTION_FIRST_TILE["index_q"], PROJECTION_FIRST_TILE["index_k"])
        if projections is None:
            index_q_ws, raw_key_ws = self._index_projections_rows(full_hidden)
        else:
            index_q_ws, raw_key_ws = projections
        rotated = self._index_tail_rows(
            index_q_ws,
            raw_key_ws,
            verify.position,
            verify.pool_select,
            verify_state.raw_history,
            verify_state.raw_rows,
            self.weights.index_q_norm,
            self.weights.index_k_norm,
            cos,
            sin,
            block_start_cos,
            block_start_sin,
            state.compressed_index_cache,
            blocks=len(verify.chunk.block_index_i32),
            eps=self.rms_norm_eps,
            **_paged_kwargs(state),
            **({} if firsts == (0, 0) else {"index_q_first": firsts[0], "index_k_first": firsts[1]}),
        )
        _deallocate(owned_merged)
        if projections is None:
            _deallocate(index_q_ws, raw_key_ws)
        _require_shape(rotated, (1, INDEX_QUERY_HEADS_PER_DEVICE, CHUNK_ROWS, INDEX_HEAD_DIM), "fused verify index query")
        _retag_tensor(rotated, reference=full_hidden, shard_dim=1)
        self.mesh_contract.validate_tensor(rotated, placement=TensorPlacement.HEAD_SHARDED, shard_dim=1)
        return rotated

    def _index_projections_rows(self, full_hidden):
        """The index query and raw key linears on the gathered 32-row tile (L1 width-sharded outputs)."""

        if self.weights.merged_only:
            raise ValueError("a merged-only QSA container has no separate projection weights (see _project_merged)")

        index_q_ws = ttnn.linear(
            full_hidden,
            self.weights.index_q,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.index_q_program_config,
            compute_kernel_config=self.projection_compute_config,
        )
        raw_key_ws = ttnn.linear(
            full_hidden,
            self.weights.index_k,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.index_program_config,
            compute_kernel_config=self.projection_compute_config,
        )
        return index_q_ws, raw_key_ws

    def _main_projections_rows(self, full_hidden):
        """The query-gate, key and value linears on the gathered 32-row tile (L1 width-sharded outputs)."""

        if self.weights.merged_only:
            raise ValueError("a merged-only QSA container has no separate projection weights (see _project_merged)")

        qg_ws = ttnn.linear(
            full_hidden,
            self.weights.qg,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.qg_program_config,
            compute_kernel_config=self.projection_compute_config,
        )
        k_ws = ttnn.linear(
            full_hidden,
            self.weights.k_pair_grouped,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.kv_program_config,
            compute_kernel_config=self.projection_compute_config,
        )
        v_ws = ttnn.linear(
            full_hidden,
            self.weights.v_pair_grouped,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.kv_program_config,
            compute_kernel_config=self.projection_compute_config,
        )
        return qg_ws, k_ws, v_ws

    def _main_tail_rows_step(
        self, full_hidden, cos, sin, state, verify: Qwen38TTNNQSAVerifyInputs, constants, projections=None, firsts=(0, 0, 0)
    ):
        """The three main linears on the gathered tile, then the fused main tail of the verify rows
        (ttnn/fused/qsa_rows main_tail_rows) in place of the chain: the decode program's norm / RoPE / head-split /
        query kernels on the tile's 32 rows and the KV write of rows P .. P + R - 1 (P and R read on the core). The
        gate keeps the chain's head slices of qg, which are faster here than the decode post-attention program, unless
        program 5 (``qsa_rows_post_attention``) is on: then the qg shard itself is returned for it. Returns the sparse
        query ``[1,32,32,512]`` ROW_MAJOR and the gate ``[1,6,32,256]`` TILE (or the qg shard)."""

        rows = constants.rows
        if projections is None and self.weights.merged_only:
            # the returned qg shard would be the merged one, whose qg window only the caller can pass on
            raise ValueError("a merged-only QSA container's fused rows main tail needs the caller's merged shard")
        # DQ1 (the shared lanes body): this lane's (qg, k, v) rows from the caller, which owns them all
        qg_ws, k_ws, v_ws = self._main_projections_rows(full_hidden) if projections is None else projections
        # D40 D: the query's R live rows only, where the live rows' key-split sparse_sdpa takes them
        live = (
            QSA_LIVE_VIEWS
            and verify.rows < rows
            and sdpa_key_splits(verify.rows, self._sdpa_role(verify.rows)) is not None
        )
        query_rows = verify.rows if live else rows
        sparse_query = self._rows_fused.main_tail_rows(
            qg_ws,
            k_ws,
            v_ws,
            verify.position,
            self.weights.q_norm,
            self.weights.k_norm,
            cos,
            sin,
            state.packed_kv_cache,
            rows=verify.rows_u32,
            single_row=verify.single_row,
            eps=self.rms_norm_eps,
            **_paged_kwargs(state),
            query_rows=query_rows,
            **({} if firsts == (0, 0, 0) else dict(zip(("qg_first", "k_first", "v_first"), firsts))),
        )
        if projections is None:
            _deallocate(k_ws, v_ws)
        _require_shape(sparse_query, (1, 32, query_rows, 2 * HEAD_DIM), "fused padded sparse QSA query rows")
        _retag_tensor(sparse_query, reference=state.packed_kv_cache, shard_dim=1)
        if self._post_attention_rows is not None:
            # program 5 (qsa_rows_post_attention) reads the gate straight from the qg shard after sparse_sdpa: the
            # shard travels as its own argument (never as the chain's gate), so only the verify tile can take it
            return sparse_query, None, qg_ws
        gate = self._gate_from_qg(qg_ws, rows, full_hidden, qg_first=firsts[0])
        return sparse_query, gate, None

    def _gate_from_qg(self, qg_ws, rows: int, reference, *, qg_first: int = 0):
        """The chain's gate ``[1, 6, rows, 256]`` from the qg projection's L1 shard: head h's second 256 columns of its
        512, the interleaved copy first (as ``_linear_rows`` makes), the six slices concatenated on the head dim;
        ``reference`` carries the mesh placement the gate is retagged with (the gathered hidden or the KV cache)."""

        qg = ttnn.to_memory_config(qg_ws, ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(qg_ws)
        offset = qg_first * ttnn.TILE_SIZE  # the qg window of a merged shard (0: the qg shard itself)
        gate_heads = [
            ttnn.slice(
                qg,
                (0, 0, 0, offset + head * 2 * HEAD_DIM + HEAD_DIM),
                (1, 1, rows, offset + (head + 1) * 2 * HEAD_DIM),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for head in range(QUERY_HEADS_PER_DEVICE)
        ]
        _deallocate(qg)
        gate = ttnn.concat(gate_heads, dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(*gate_heads)
        _retag_tensor(gate, reference=reference, shard_dim=1)
        _require_shape(gate, (1, QUERY_HEADS_PER_DEVICE, rows, HEAD_DIM), "local QSA gate head rows")
        return gate

    def _write_packed_kv_verify(
        self,
        state: Qwen38TTNNQSAGenericState,
        key,
        value,
        verify: Qwen38TTNNQSAVerifyInputs,
    ) -> None:
        packed_tiled = ttnn.concat([value, key], dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(value, key)
        _require_shape(packed_tiled, (1, 1, CHUNK_ROWS, KV_ROW_WIDTH), "packed QSA verify KV rows")
        # The current block's resident rows, read out of the cache at P & ~31 .. + 31 (the embedding lookup of
        # the RoPE tables), keep rows below P % 32; new row j lands at row P % 32 + j (exact 0/1 select
        # matmul); the whole tile is untilized once and rewritten at P & ~31.
        looked_up = ttnn.embedding(
            verify.kv_read_indices,
            state.packed_kv_cache,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        resident = ttnn.unsqueeze_to_4D(looked_up) if len(looked_up.shape) == 3 else looked_up
        _retag_tensor(resident, reference=state.packed_kv_cache, shard_dim=1)
        _require_shape(resident, (1, 1, CACHE_WRITE_ROWS, KV_ROW_WIDTH), "resident QSA KV block rows")
        if resident.dtype != ttnn.bfloat16 or resident.layout != ttnn.TILE_LAYOUT:
            raise RuntimeError(f"resident QSA KV block rows must be BF16 TILE, got {tensor_metadata(resident)}")
        kept = ttnn.multiply(resident, verify.stage_keep, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(resident)  # the 4D view owns the lookup's buffer (the device-token embedding's rule)
        placed = ttnn.matmul(
            verify.stage_a_select,
            packed_tiled,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _retag_tensor(placed, reference=state.packed_kv_cache, shard_dim=1)
        staged = ttnn.add(kept, placed, memory_config=ttnn.DRAM_MEMORY_CONFIG, fast_and_approximate_mode=False)
        _deallocate(kept, placed)
        _retag_tensor(staged, reference=state.packed_kv_cache, shard_dim=1)
        self._write_kv_block_verify(state, staged, verify.chunk.kv_block_start, label="current")
        # The next block: new row j lands at row P % 32 + j - 32 (an all-zero tile when the rows stay inside
        # the current block; those rows are past P + R - 1 and never named by a sparse row before they are
        # rewritten).  A one-row pass never reaches it: the write is skipped.
        if verify.single_row:
            _deallocate(packed_tiled)
            return
        placed_next = ttnn.matmul(
            verify.stage_b_select,
            packed_tiled,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(packed_tiled)
        _retag_tensor(placed_next, reference=state.packed_kv_cache, shard_dim=1)
        self._write_kv_block_verify(state, placed_next, verify.kv_block_start_next, label="next")

    def _write_kv_block_verify(
        self, state: Qwen38TTNNQSAGenericState, staging_tiled, kv_block_start, *, label: str
    ) -> None:
        _require_shape(staging_tiled, (1, 1, CACHE_WRITE_ROWS, KV_ROW_WIDTH), f"QSA verify {label} block staging")
        staging_row_major = ttnn.to_layout(staging_tiled, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(staging_tiled)
        _retag_tensor(staging_row_major, reference=state.packed_kv_cache, shard_dim=1)
        self.mesh_contract.validate_tensor(staging_row_major, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=1)
        if self._generic_paged(state):
            self._scatter_kv_rows_paged(state, staging_row_major, kv_block_start)
            _deallocate(staging_row_major)
            return
        result = ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            state.packed_kv_cache,
            staging_row_major,
            self.slot_zero,
            kv_block_start,
            0,  # layer_idx inside this one-layer cache
            1,  # num_layers
            STAGING_AXIS,
        )
        if _tensor_key(result) != _tensor_key(state.packed_kv_cache):
            raise RuntimeError(f"row-major QSA verify {label} block update was not in place")
        _deallocate(staging_row_major)

    def verify_rows_main_tail(self, rows: int, state=None) -> bool:
        """Whether a verify call of ``rows`` live rows runs the fused rows main tail (qsa_rows main_tail_rows; its KV
        write reads P and R on the core, not the chain's staging inputs). ``state`` (the generic state) matters only
        at TP4, where a paged state keeps the chain; None there answers False."""

        if self._rows_fused is None or not ROWS_MAIN_TAIL_FUSED:
            return False
        if TP_SIZE == 2:
            return sdpa_key_splits(rows, self._sdpa_role(rows)) is not None
        return TP_SIZE == 4 and state is not None and not self._generic_paged(state)

    def forward_verify_generic(
        self,
        hidden_rows,
        state: Qwen38TTNNQSAGenericState,
        verify_state: Qwen38TTNNQSAVerifyState,
        *,
        cos,
        sin,
        block_start_cos,
        block_start_sin,
        verify: Qwen38TTNNQSAVerifyInputs,
        constants: Qwen38TTNNQSAChunkConstants,
    ):
        """The R rows P .. P + R - 1 of one verify pass on the 32-row tile at any P; same op sequence for every P.

        ``hidden_rows`` is the ``[1,1,32,640]`` tile whose rows past R are zero. ``state`` is mutated in place (KV rows
        across the current and next 32-row block, compressed blocks P // 4 and P // 4 + 1; only the current ones with
        ``verify.single_row``); ``verify_state.raw_rows`` takes this pass's raw keys and ``raw_history`` is read only
        (:meth:`commit_verify` commits it next pass). Returns the ``[1,1,32,640]`` BF16 TILE hidden-sharded rows.
        """

        self._validate_generic_state(state)
        self._validate_verify_state(verify_state)
        if constants.rows != CHUNK_ROWS:
            raise ValueError(
                f"QSA verify runs on the {CHUNK_ROWS}-row tile, the chunk constants have {constants.rows} rows"
            )
        self._validate_rope_rows(cos, sin, CHUNK_ROWS, "QSA verify RoPE")
        self._validate_rope_rows(block_start_cos, block_start_sin, CHUNK_ROWS, "QSA verify block-start RoPE")
        self._validate_verify_inputs(verify)
        if self._generic_paged(state) and not verify.paged:
            raise ValueError("a paged QSA state needs verify inputs derived with its page table")
        if constants.allocated_compressed_blocks != self.allocated_compressed_blocks:
            raise ValueError(
                f"QSA chunk constants were built for {constants.allocated_compressed_blocks} blocks, "
                f"the layer has {self.allocated_compressed_blocks}"
            )

        full_hidden = self._all_gather_hidden_rows(hidden_rows, constants)
        main_fused = (
            self.verify_rows_main_tail(verify.rows, state) and verify.position is not None and ROWS_MAIN_TAIL_FUSED
        )
        # MERGED_ONLY_TP: the five projections as one linear whose windows both fused tails and program 5 read
        merged = self._project_merged(full_hidden) if self.weights.merged_only and main_fused else None
        index_firsts = (PROJECTION_FIRST_TILE["index_q"], PROJECTION_FIRST_TILE["index_k"])
        # The verify rows are one 32-row tile: the gathered shard is every linear's input (no row tiles).
        if self._index_tail_rows is not None and verify.position is not None:
            # qsa_rows program 6 (D40 C): the index query tail and the compressed-index write as one program
            index_query = self._index_tail_rows_step(
                full_hidden,
                cos,
                sin,
                block_start_cos,
                block_start_sin,
                state,
                verify_state,
                verify,
                projections=None if merged is None else (merged, merged),
                firsts=(0, 0) if merged is None else index_firsts,
            )
        else:
            index_query, raw_key = self._index_projection_rows(full_hidden, None, cos, sin, constants)
            self._write_compressed_index_verify(
                state, verify_state, raw_key, block_start_cos, block_start_sin, verify, constants
            )
        live_mask = (
            verify.live_neg_mask
            if verify.live_neg_mask is not None
            and self._rows_fused is not None
            and self._selection_row_fused is not None
            and TP_COLLECTIVES
            and verify.chunk.indexer_neg_mask is not None
            and self._topk_row_splits(verify.rows, verify=True) is not None
            and sdpa_key_splits(verify.rows, self._sdpa_role(verify.rows)) is not None
            else None
        )
        sparse_indices = self._sparse_indices_one(index_query, state, verify, live_mask)
        if sparse_indices is None:
            masked_scores = self._score_blocks_chunk(index_query, state, verify.chunk, live_mask=live_mask)
        _deallocate(index_query)
        if sparse_indices is None:
            sparse_indices = self._materialize_rows_chunk(
                masked_scores, verify.chunk, constants, live_rows=verify.rows, state=state
            )

        # main_tail_rows writes the flat cache or (D40, TP2) the paged pool through table row 0; its sparse query has
        # 32 heads, which only the live rows' key-split sdpa takes at TP2 (a one-core-per-row call wants 16)
        # (verify_rows_main_tail checks ROWS_MAIN_TAIL_FUSED too; kept here so the switch stays visible at the branch)
        if main_fused:
            if merged is None:
                sparse_query, gate, qg_ws = self._main_tail_rows_step(full_hidden, cos, sin, state, verify, constants)
                qg_first = 0
            else:
                qg_first = PROJECTION_FIRST_TILE["qg"]
                sparse_query, gate, qg_ws = self._main_tail_rows_step(
                    full_hidden,
                    cos,
                    sin,
                    state,
                    verify,
                    constants,
                    projections=(merged, merged, merged),
                    firsts=(qg_first, PROJECTION_FIRST_TILE["k"], PROJECTION_FIRST_TILE["v"]),
                )
                if qg_ws is None:  # the chain's gate was cut from the merged shard (_gate_from_qg released it)
                    qg_first = 0
            local_attention = self._sparse_value_attention_rows(
                None,
                gate,
                sparse_indices,
                state,
                constants,
                sparse_query=sparse_query,
                qg_ws=qg_ws,
                live_rows=verify.rows,
                qg_first=qg_first,
            )
        else:
            if verify.kv_read_indices is None:
                raise ValueError(
                    "the op-chain QSA verify KV write needs the staging inputs; these verify inputs were derived for "
                    "the fused rows main tail only (mtp_draft_derive)"
                )
            query, gate, key, value = self._main_projection_rows(full_hidden, None, cos, sin, constants)
            self._write_packed_kv_verify(state, key, value, verify)
            local_attention = self._sparse_value_attention_rows(
                query, gate, sparse_indices, state, constants, live_rows=verify.rows
            )
        _deallocate(sparse_indices)
        output = self._project_output_rows(local_attention, full_hidden, constants)
        _deallocate(full_hidden)
        return output

    def verify_shared_admits(self, lanes) -> bool:
        """Whether :meth:`forward_verify_shared` serves ``lanes`` (``(state, verify_state, rope, verify, constants)``
        each): two or more lanes of one live row count R, every lane on the fused index tail, the fused rows main tail
        and program 5 (the TP2 verify form), and ``QWEN38_QSA_LANES_SHARED`` on (the default)."""

        if len(lanes) < 2 or not qsa_lanes_shared_from_env() or not TP_COLLECTIVES:
            return False
        if self._index_tail_rows is None or self._post_attention_rows is None or not ROWS_MAIN_TAIL_FUSED:
            return False
        rows = lanes[0][3].rows
        for state, _verify_state, _rope, verify, constants in lanes:
            if verify.rows != rows or verify.position is None or constants.rows != CHUNK_ROWS:
                return False
            if not self.verify_rows_main_tail(verify.rows, state):
                return False
        return len(lanes) * rows <= CHUNK_ROWS

    def _lanes_sdpa_admits(self, lanes) -> bool:
        """Whether the shared body's lanes take one merged sparse_sdpa and gate (DQ2): the switch on, program 5 and the
        live views on, every lane paged on one KV pool (pool-row indices into one tensor), and the lanes' R-row call on
        the key-split program (no L1 staging window, whose placement is per lane)."""

        if not qsa_lanes_sdpa_from_env() or self._post_attention_rows is None or not QSA_LIVE_VIEWS:
            return False
        rows = lanes[0][3].rows
        if sdpa_key_splits(rows, self._sdpa_role(rows)) is None:
            return False
        pools = set()
        for state, _verify_state, _rope, _verify, _constants in lanes:
            if not _qsa_state_paged(state):
                return False
            pools.add(state.packed_kv_cache.buffer_address())
        return len(pools) == 1

    def _live_rows_of(self, sparse_query, sparse_indices, rows: int):
        """A lane's R live query rows ``[1, 32, R, 512]`` and pool-row indices ``[1, 1, R, capacity]`` (consumes
        both inputs; the fused main tail and the live selection already give R rows, otherwise the tile is cut)."""

        dram = ttnn.DRAM_MEMORY_CONFIG
        if _shape(sparse_query)[2] != rows:
            cut = ttnn.slice(sparse_query, (0, 0, 0, 0), (1, _shape(sparse_query)[1], rows, KV_ROW_WIDTH), memory_config=dram)
            _deallocate(sparse_query)
            sparse_query = cut
        if _shape(sparse_indices)[2] != rows:
            cut = ttnn.slice(sparse_indices, (0, 0, 0, 0), (1, 1, rows, SPARSE_INDEX_CAPACITY), memory_config=dram)
            _deallocate(sparse_indices)
            sparse_indices = cut
        return sparse_query, sparse_indices

    def _lanes_per_sdpa_call(self, rows: int) -> int:
        """How many lanes of ``rows`` rows one merged sparse_sdpa takes with each row at its R-row key-split count (the
        op lowers the splits to ``cores // call rows`` past that, which would change every row's reduction)."""

        grid = self.mesh_device.compute_with_storage_grid_size()
        cores = int(grid.x) * int(grid.y)
        per_call = cores // (rows * sdpa_key_splits(rows, self._sdpa_role(rows)))
        if per_call < 1:
            raise ValueError(f"one lane's {rows} rows do not fit the {cores}-core grid at their key split")
        return per_call

    def _lanes_sdpa_gate(self, lane_rows, qg_tile, lanes, qg_first: int = 0):
        """One sparse_sdpa over the lanes' B*R live rows (the queries and the pool-row indices concatenated
        lane-major; each row keeps its lane's R-row key-split count, so its reduction is the B=1 call's) and program 5
        on the lane-major attention with the shared qg tile (row u*R + j = lane u's row j, the rows past B*R zero).
        Returns the lane-major gated ``[1, 1, 32, LOCAL_QUERY_WIDTH]`` tile; consumes ``lane_rows``."""

        rows = lanes[0][3].rows
        state = lanes[0][0]
        dram = ttnn.DRAM_MEMORY_CONFIG
        # the op caps a call's key splits at cores // rows: each call takes only as many lanes as keep every row's
        # R-row split count on the grid (TP2 110 cores: two R = 5 verify lanes at 8 splits, every R = 1 draft lane)
        per_call = self._lanes_per_sdpa_call(rows)
        parts = []
        for first in range(0, len(lane_rows), per_call):
            group = lane_rows[first : first + per_call]
            if len(group) == 1:
                queries, indices = group[0]
            else:
                queries = ttnn.concat([q for q, _ in group], dim=2, memory_config=dram)
                indices = ttnn.concat([i for _, i in group], dim=2, memory_config=dram)
                queries.update_tensor_topology(group[0][0].tensor_topology())
                indices.update_tensor_topology(group[0][1].tensor_topology())
                for query_rows, index_rows in group:
                    _deallocate(query_rows, index_rows)
            for slot in range(first, first + len(group)):
                lane_rows[slot] = None
            parts.append(
                self._sparse_sdpa(
                    queries, state.packed_kv_cache, indices, role=self._sdpa_role(rows), pad_to=None, split_rows=rows
                )
            )
            _deallocate(indices)
        lane_rows.clear()
        if len(parts) == 1:
            attention = parts[0]
        else:
            attention = ttnn.concat(parts, dim=2, memory_config=dram)
            attention.update_tensor_topology(parts[0].tensor_topology())
            _deallocate(*parts)
        if not self._post_attention_rows_admits(attention, qg_tile, qg_first):
            raise RuntimeError(f"program 5 refuses the lanes' merged attention {tensor_metadata(attention)}")
        gated = self._post_attention_rows(attention, qg_tile, memory_config=dram, qg_first=qg_first)
        _deallocate(attention)
        _retag_tensor(gated, reference=state.packed_kv_cache, shard_dim=3)
        self.mesh_contract.validate_tensor(gated, placement=TensorPlacement.HEAD_SHARDED, shard_dim=3)
        _require_shape(gated, (1, 1, CHUNK_ROWS, LOCAL_QUERY_WIDTH), "the lanes' gated QSA attention rows")
        return gated

    def forward_verify_shared(self, hidden_tile, lanes, *, extract, merge, lane_context):
        """Every lane's :meth:`forward_verify_generic` with one hidden gather, one set of the five projections, one
        out-projection and one reduce-scatter on the lane-major batch tile (DQ1), where :meth:`verify_shared_admits`
        holds.

        ``hidden_tile`` is the lane-major ``[1,1,32,640]`` tile (row ``u*R + j`` = lane u's row j, rows past ``B*R``
        zero); ``lanes`` the lanes' ``(state, verify_state, rope, verify, constants)``; ``extract(source, u)`` and
        ``merge(tiles)`` the caller's exact 0/1 row moves (lane u's rows to rows ``0 .. R-1`` of a tile of their own,
        rows past R zero, and the lanes' rows back lane-major); ``lane_context(u)`` the context each lane's tail runs
        in (its paged view). The projections and the out-projection are row-independent programs on the same 32-row
        tile as a lane's B=1 pass, the gather and the reduce-scatter move or sum each row on its own, and each lane's
        tails read its own rows at rows ``0 .. R-1`` of its own tiles as at B=1, so each lane's rows of the result are
        bitwise its B=1 pass's. Returns the lane-major ``[1,1,32,640]`` output tile (a new buffer the caller frees)."""

        if not self.verify_shared_admits(lanes):
            raise ValueError("the shared QSA verify body needs two or more lanes on the TP2 fused verify form")
        for state, verify_state, rope, verify, constants in lanes:
            self._validate_generic_state(state)
            self._validate_verify_state(verify_state)
            self._validate_rope_rows(rope.cos, rope.sin, CHUNK_ROWS, "QSA verify RoPE")
            self._validate_rope_rows(rope.block_start_cos, rope.block_start_sin, CHUNK_ROWS, "QSA verify block-start RoPE")
            self._validate_verify_inputs(verify)
            if self._generic_paged(state) and not verify.paged:
                raise ValueError("a paged QSA state needs verify inputs derived with its page table")
            if constants.allocated_compressed_blocks != self.allocated_compressed_blocks:
                raise ValueError(
                    f"QSA chunk constants were built for {constants.allocated_compressed_blocks} blocks, "
                    f"the layer has {self.allocated_compressed_blocks}"
                )
        constants = lanes[0][4]
        merged_sdpa = self._lanes_sdpa_admits(lanes)
        stacked = merged_sdpa and qsa_lanes_stack_from_env()
        full_hidden = self._all_gather_hidden_rows(hidden_tile, constants)
        # the five projections once; the lanes' moves read them interleaved (the shards are the linears' outputs)
        shared = []
        firsts = {name: 0 for name, _ in PROJECTION_COLUMNS}
        if self.weights.merged_only:
            # MERGED_ONLY_TP: one linear; its interleaved copy is DQ2's stack (the same columns in the same order)
            merged_ws = self._project_merged(full_hidden)
            if stacked:
                stack = ttnn.to_memory_config(merged_ws, ttnn.L1_MEMORY_CONFIG)
                _require_shape(stack, (1, 1, CHUNK_ROWS, PROJECTIONS_WIDTH), "the stacked QSA projections")
                shared = [stack]
                firsts = dict(PROJECTION_FIRST_TILE)
            else:
                names = [name for name, _ in PROJECTION_COLUMNS]
                windows = self._merged_windows(merged_ws, names, CHUNK_ROWS, full_hidden)
                for window in windows:
                    shared.append(ttnn.to_memory_config(window, ttnn.L1_MEMORY_CONFIG))
                    _deallocate(window)
            _deallocate(merged_ws)
        else:
            for ws in (*self._index_projections_rows(full_hidden), *self._main_projections_rows(full_hidden)):
                shared.append(ttnn.to_memory_config(ws, ttnn.L1_MEMORY_CONFIG))
                _deallocate(ws)
        if stacked and not self.weights.merged_only:
            # DQ2 B: [index_q | index_k | qg | k | v] in PROJECTION_COLUMNS order, one move per lane
            stack = ttnn.concat(shared, dim=3, memory_config=ttnn.L1_MEMORY_CONFIG)
            stack.update_tensor_topology(shared[2].tensor_topology())
            _deallocate(*shared)
            _require_shape(stack, (1, 1, CHUNK_ROWS, PROJECTIONS_WIDTH), "the stacked QSA projections")
            shared = [stack]
            firsts = dict(PROJECTION_FIRST_TILE)
        qg_shared = shared[-1] if stacked else shared[2]
        outputs = []
        try:
            for u, (state, verify_state, rope, verify, lane_constants) in enumerate(lanes):
                with lane_context(u):
                    if stacked:
                        index_q = raw_key = qg = k = v = extract(shared[0], u)
                    else:
                        index_q, raw_key, qg, k, v = (extract(source, u) for source in shared)
                    index_query = self._index_tail_rows_step(
                        full_hidden,
                        rope.cos,
                        rope.sin,
                        rope.block_start_cos,
                        rope.block_start_sin,
                        state,
                        verify_state,
                        verify,
                        projections=(index_q, raw_key),
                        firsts=(firsts["index_q"], firsts["index_k"]),
                    )
                    if not stacked:
                        _deallocate(index_q, raw_key)
                    live_mask = (
                        verify.live_neg_mask
                        if verify.live_neg_mask is not None
                        and self._rows_fused is not None
                        and self._selection_row_fused is not None
                        and TP_COLLECTIVES
                        and verify.chunk.indexer_neg_mask is not None
                        and self._topk_row_splits(verify.rows, verify=True) is not None
                        and sdpa_key_splits(verify.rows, self._sdpa_role(verify.rows)) is not None
                        else None
                    )
                    sparse_indices = self._sparse_indices_one(index_query, state, verify, live_mask)
                    if sparse_indices is None:
                        masked_scores = self._score_blocks_chunk(index_query, state, verify.chunk, live_mask=live_mask)
                    _deallocate(index_query)
                    if sparse_indices is None:
                        sparse_indices = self._materialize_rows_chunk(
                            masked_scores, verify.chunk, lane_constants, live_rows=verify.rows, state=state
                        )
                    sparse_query, gate, qg_ws = self._main_tail_rows_step(
                        full_hidden,
                        rope.cos,
                        rope.sin,
                        state,
                        verify,
                        lane_constants,
                        projections=(qg, k, v),
                        firsts=(firsts["qg"], firsts["k"], firsts["v"]),
                    )
                    _deallocate(k, v)  # the lane's stacked rows too (the gate reads the shared tile)
                    if merged_sdpa:
                        # DQ2: the lane's live query rows and pool-row indices for the one merged sparse_sdpa
                        if not stacked:
                            _deallocate(qg_ws, gate)
                        outputs.append(self._live_rows_of(sparse_query, sparse_indices, verify.rows))
                        continue
                    local_attention = self._sparse_value_attention_rows(
                        None,
                        gate,
                        sparse_indices,
                        state,
                        lane_constants,
                        sparse_query=sparse_query,
                        qg_ws=qg_ws,
                        live_rows=verify.rows,
                        gated_memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    _deallocate(sparse_indices)
                    outputs.append(local_attention)
            if merged_sdpa:
                merged = self._lanes_sdpa_gate(outputs, qg_shared, lanes, qg_first=firsts["qg"])
                outputs = []
        finally:
            _deallocate(*shared)
            if merged_sdpa:
                for pair in outputs:
                    if pair is not None:
                        _deallocate(*pair)
        if not merged_sdpa:
            merged = merge(outputs)  # the gated rows' placement (the merge keeps its tiles' topology)
            _deallocate(*outputs)
        output = self._project_output_rows(merged, full_hidden, constants)
        _deallocate(full_hidden)
        return output

    # ------------------------------------------------------------------ batched lanes (B rows, one tile)
    # forward_decode_lanes is forward_decode_generic for B lanes at their own positions: the chunk path's row-batched
    # stages on the 32-row tile (row u = lane u) with the per-token one-hots replaced by the lane selection tiles.

    def allocate_lane_state(
        self, lanes: int, *, kv_scratch_rows: int = 0, paged: Qwen38QSAPagedBinding | None = None
    ) -> Qwen38TTNNQSALaneState:
        """Allocate the fixed-address caches, staging tiles and raw-key rings of ``lanes`` decode lanes.

        ``kv_scratch_rows`` (a multiple of 32) appends that many rows past the last lane's KV region: the MTP lanes
        verify's redirect target for an inactive lane's block writes (the plain lane body never addresses them).

        ``paged`` (M4 W14b): the caches are the binding's pools (shared with the B=1 chain) read through the binding's
        table, the lanes' own (row u = lane u); only the staging tiles and rings are allocated.  TP1 / TP2 only (the
        per-lane indexer of qsa.LANES_AS_DECODE); TP4 keeps its flat lanes."""

        lanes = require_lane_count(lanes, label="QSA lane count")
        if paged is not None:
            if TP_SIZE == 4 or not LANES_AS_DECODE:
                raise ValueError("paged QSA lanes run at TP1 / TP2 with qsa.LANES_AS_DECODE (the per-lane indexer)")
            if kv_scratch_rows:
                raise ValueError("paged QSA lanes take no KV scratch rows (an inactive lane writes the null block)")
            if paged.paging.allocated_context != self.allocated_context:
                raise ValueError(
                    f"paging for {paged.paging.allocated_context} tokens, the layer holds {self.allocated_context}"
                )
            epoch = self._next_epoch
            self._next_epoch += 1
            self._live_generic_epochs.add(epoch)
            return Qwen38TTNNQSALaneState(
                layer_index=self.layer_index,
                epoch=epoch,
                lanes=lanes,
                packed_kv_cache=paged.pools.kv,
                compressed_index_cache=paged.pools.index,
                compressed_index_cache_flat=None,
                kv_staging=self._allocate_pair_grouped(
                    (1, lanes, CACHE_WRITE_ROWS, KV_ROW_WIDTH), layout=ttnn.TILE_LAYOUT
                ),
                raw_key_ring=self._allocate_replicated_tile_zeros((1, lanes, CACHE_WRITE_ROWS, INDEX_HEAD_DIM)),
                paged=paged,
            )
        if isinstance(kv_scratch_rows, bool) or type(kv_scratch_rows) is not int or kv_scratch_rows < 0:
            raise ValueError(f"QSA lane KV scratch rows must be a non-negative int, got {kv_scratch_rows!r}")
        if kv_scratch_rows % CACHE_WRITE_ROWS:
            raise ValueError(
                f"QSA lane KV scratch rows must be whole blocks of {CACHE_WRITE_ROWS}, got {kv_scratch_rows}"
            )
        rows = self.allocated_compressed_blocks + ttnn.TILE_SIZE
        epoch = self._next_epoch
        self._next_epoch += 1
        self._live_generic_epochs.add(epoch)
        compressed = self._allocate_replicated_tile_zeros((lanes, 1, rows, INDEX_HEAD_DIM))
        flat = ttnn.experimental.view(compressed, (1, 1, lanes * rows, INDEX_HEAD_DIM))
        _retag_tensor(flat, reference=compressed, shard_dim=None)
        return Qwen38TTNNQSALaneState(
            layer_index=self.layer_index,
            epoch=epoch,
            lanes=lanes,
            packed_kv_cache=self._allocate_pair_grouped(
                (1, 1, lanes * self.allocated_context + kv_scratch_rows, KV_ROW_WIDTH), layout=ttnn.ROW_MAJOR_LAYOUT
            ),
            compressed_index_cache=compressed,
            compressed_index_cache_flat=flat,
            kv_staging=self._allocate_pair_grouped((1, lanes, CACHE_WRITE_ROWS, KV_ROW_WIDTH), layout=ttnn.TILE_LAYOUT),
            raw_key_ring=self._allocate_replicated_tile_zeros((1, lanes, CACHE_WRITE_ROWS, INDEX_HEAD_DIM)),
            kv_scratch_rows=kv_scratch_rows,
        )

    def release_lane_state(self, state: Qwen38TTNNQSALaneState) -> None:
        self._validate_lane_state(state)
        if state.paged is None:
            _deallocate(state.packed_kv_cache, state.compressed_index_cache, state.kv_staging, state.raw_key_ring)
        else:
            _deallocate(state.kv_staging, state.raw_key_ring)  # the pools belong to the paged chain
        self._live_generic_epochs.remove(state.epoch)

    def reset_lane_state_inplace(self, state: Qwen38TTNNQSALaneState) -> None:
        """Zero every lane's staging tile and raw-key ring without changing any address (trace safe); the two
        caches need no reset (rows past P_u are never gathered, blocks at or past the complete count are masked)."""

        self._validate_lane_state(state)
        for label, tensor in (("QSA lane KV staging", state.kv_staging), ("QSA lane raw-key ring", state.raw_key_ring)):
            zeroed = ttnn.fill(tensor, 0.0, output_tensor=tensor)
            if _tensor_key(zeroed) != _tensor_key(tensor):
                raise RuntimeError(f"{label} reset was not in place")

    def reset_lane_inplace(self, state: Qwen38TTNNQSALaneState, lane: int) -> None:
        """Zero lane ``lane``'s staging tile and raw-key ring (a keep-mask multiply over the lane axis, the other
        lanes x 1.0), no address change; the caches need no reset.  Eager host upload, never traced."""

        self._validate_lane_state(state)
        if isinstance(lane, bool) or type(lane) is not int or not 0 <= lane < state.lanes:
            raise ValueError(f"QSA lane must be an int in [0,{state.lanes}), got {lane!r}")
        keep = torch.ones(1, state.lanes, 1, 1, dtype=torch.bfloat16)
        keep[0, lane] = 0.0
        keep_lanes = ttnn.from_torch(
            keep,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate_tensor_2d_mesh_mapper(self.mesh_device),
        )
        try:
            for label, tensor in (
                ("QSA lane KV staging", state.kv_staging),
                ("QSA lane raw-key ring", state.raw_key_ring),
            ):
                kept = ttnn.multiply(tensor, keep_lanes, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                key = _tensor_key(tensor)
                copied = ttnn.copy(kept, tensor)
                _deallocate(kept)
                if _tensor_key(tensor) != key or (copied is not None and _tensor_key(copied) != key):
                    raise RuntimeError(f"{label} lane {lane} reset was not in place")
        finally:
            _deallocate(keep_lanes)

    def _validate_lane_state(self, state: Qwen38TTNNQSALaneState) -> None:
        if state.layer_index != self.layer_index:
            raise ValueError(f"QSA lane state belongs to layer {state.layer_index}, expected {self.layer_index}")
        if state.epoch not in self._live_generic_epochs:
            raise ValueError(f"QSA lane state epoch {state.epoch} was not allocated by this module")
        lanes = require_lane_count(state.lanes, label="QSA lane state lanes", error_type=RuntimeError)
        rows = self.allocated_compressed_blocks + ttnn.TILE_SIZE
        if state.paged is not None:
            self._validate_paged_lane_state(state, lanes)
            return
        if state.kv_scratch_rows < 0 or state.kv_scratch_rows % CACHE_WRITE_ROWS:
            raise RuntimeError(f"QSA lane KV scratch rows must be whole blocks, got {state.kv_scratch_rows}")
        expected = (
            (
                "packed QSA lane cache",
                state.packed_kv_cache,
                (1, 1, lanes * self.allocated_context + state.kv_scratch_rows, KV_ROW_WIDTH),
            ),
            ("compressed lane index cache", state.compressed_index_cache, (lanes, 1, rows, INDEX_HEAD_DIM)),
            (
                "flat compressed lane index cache",
                state.compressed_index_cache_flat,
                (1, 1, lanes * rows, INDEX_HEAD_DIM),
            ),
            ("QSA lane KV staging", state.kv_staging, (1, lanes, CACHE_WRITE_ROWS, KV_ROW_WIDTH)),
            ("QSA lane raw-key ring", state.raw_key_ring, (1, lanes, CACHE_WRITE_ROWS, INDEX_HEAD_DIM)),
        )
        for label, tensor, shape in expected:
            _require_shape(tensor, shape, label)
            if tensor.dtype != ttnn.bfloat16:
                raise RuntimeError(f"{label} must be BF16, got {tensor_metadata(tensor)}")
        if state.packed_kv_cache.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"packed QSA lane cache must be ROW_MAJOR, got {tensor_metadata(state.packed_kv_cache)}")
        for label, tensor, _ in expected[1:]:
            if tensor.layout != ttnn.TILE_LAYOUT:
                raise RuntimeError(f"{label} must be TILE, got {tensor_metadata(tensor)}")
        for tensor in (state.packed_kv_cache, state.kv_staging):
            self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=1)
        for tensor in (state.compressed_index_cache, state.compressed_index_cache_flat, state.raw_key_ring):
            self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)

    def _validate_paged_lane_state(self, state: Qwen38TTNNQSALaneState, lanes: int) -> None:
        """A paged lane state: the binding's pools as the caches, no flat view, the lane staging tiles and rings."""

        paging = state.paged.paging
        if state.packed_kv_cache is not state.paged.pools.kv or state.compressed_index_cache is not state.paged.pools.index:
            raise RuntimeError("a paged QSA lane state's caches must be its binding's pools")
        if state.compressed_index_cache_flat is not None or state.kv_scratch_rows:
            raise RuntimeError("a paged QSA lane state has no flat index view and no KV scratch rows")
        expected = (
            ("QSA KV pool", state.packed_kv_cache, (1, 1, paging.pool_rows, KV_ROW_WIDTH), ttnn.ROW_MAJOR_LAYOUT),
            (
                "QSA index pool",
                state.compressed_index_cache,
                (paging.num_pages, 1, paging.index_block_rows, INDEX_HEAD_DIM),
                ttnn.TILE_LAYOUT,
            ),
            ("QSA lane KV staging", state.kv_staging, (1, lanes, CACHE_WRITE_ROWS, KV_ROW_WIDTH), ttnn.TILE_LAYOUT),
            ("QSA lane raw-key ring", state.raw_key_ring, (1, lanes, CACHE_WRITE_ROWS, INDEX_HEAD_DIM), ttnn.TILE_LAYOUT),
        )
        for label, tensor, shape, layout in expected:
            _require_shape(tensor, shape, label)
            if tensor.dtype != ttnn.bfloat16 or tensor.layout != layout:
                raise RuntimeError(f"{label} must be BF16 {layout}, got {tensor_metadata(tensor)}")
        for tensor in (state.packed_kv_cache, state.kv_staging):
            self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=1)
        for tensor in (state.compressed_index_cache, state.raw_key_ring):
            self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)

    def _validate_fused_lane_inputs(self, inputs, lanes: int) -> None:
        """The five position inputs the fused lane body reads (a full :class:`Qwen38TTNNQSALaneInputs` carries them
        too; a :class:`Qwen38TTNNQSAFusedLaneInputs` carries them alone)."""

        blocks = self.allocated_compressed_blocks
        u32 = ttnn.uint32
        if isinstance(inputs, Qwen38TTNNQSALaneInputs):
            self._validate_lane_inputs(inputs, lanes)
            return
        if not isinstance(inputs, Qwen38TTNNQSAFusedLaneInputs):
            raise TypeError("the fused QSA lane body takes Qwen38TTNNQSALaneInputs or Qwen38TTNNQSAFusedLaneInputs")
        for name, tensor, shape, dtype, layout in (
            ("kv_block_start", inputs.kv_block_start, POSITION_INDEX_ROW_SHAPE, u32, ttnn.ROW_MAJOR_LAYOUT),
            ("kv_row_hit", inputs.kv_row_hit, (1, lanes, MAX_LANES, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            (
                "indexer_neg_mask",
                inputs.indexer_neg_mask,
                (1, 1, MAX_LANES, blocks),
                ttnn.bfloat16,
                ttnn.ROW_MAJOR_LAYOUT,
            ),
            (
                "row_keep_bits",
                inputs.row_keep_bits,
                (1, 1, MAX_LANES, SPARSE_INDEX_CAPACITY),
                u32,
                ttnn.ROW_MAJOR_LAYOUT,
            ),
            ("row_fill", inputs.row_fill, (1, 1, MAX_LANES, SPARSE_INDEX_CAPACITY), u32, ttnn.ROW_MAJOR_LAYOUT),
        ):
            _require_shape(tensor, shape, f"QSA fused lane input {name}")
            if tensor.dtype != dtype or tensor.layout != layout:
                raise RuntimeError(
                    f"QSA fused lane input {name} must be {dtype} {layout} {list(shape)}, got {tensor_metadata(tensor)}"
                )

    def _validate_lane_inputs(self, inputs: Qwen38TTNNQSALaneInputs, lanes: int) -> None:
        if not isinstance(inputs, Qwen38TTNNQSALaneInputs):
            raise TypeError("the QSA lane chain takes Qwen38TTNNQSALaneInputs (the selection tiles and scalars)")
        blocks = self.allocated_compressed_blocks
        u32 = ttnn.uint32
        expected = (
            ("kv_row_start_row", inputs.kv_row_start_row, POSITION_INDEX_ROW_SHAPE, u32, ttnn.ROW_MAJOR_LAYOUT),
            *(
                (f"kv_row_start_lanes[{lane}]", scalar, (1, 1, 1, 1), u32, ttnn.ROW_MAJOR_LAYOUT)
                for lane, scalar in enumerate(inputs.kv_row_start_lanes)
            ),
            ("block_index_i32", inputs.block_index_i32, (lanes,), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
            ("kv_hit_tiles", inputs.kv_hit_tiles, (1, lanes, MAX_LANES, MAX_LANES), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            ("kv_keep_col", inputs.kv_keep_col, (1, lanes, MAX_LANES, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            (
                "ring_hit_tiles",
                inputs.ring_hit_tiles,
                (1, lanes, MAX_LANES, MAX_LANES),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
            ),
            ("ring_keep_col", inputs.ring_keep_col, (1, lanes, MAX_LANES, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            (
                "indexer_neg_mask",
                inputs.indexer_neg_mask,
                (1, 1, MAX_LANES, blocks),
                ttnn.bfloat16,
                ttnn.ROW_MAJOR_LAYOUT,
            ),
            (
                "row_keep_bits",
                inputs.row_keep_bits,
                (1, 1, MAX_LANES, SPARSE_INDEX_CAPACITY),
                u32,
                ttnn.ROW_MAJOR_LAYOUT,
            ),
            ("row_fill", inputs.row_fill, (1, 1, MAX_LANES, SPARSE_INDEX_CAPACITY), u32, ttnn.ROW_MAJOR_LAYOUT),
            ("kv_block_start", inputs.kv_block_start, POSITION_INDEX_ROW_SHAPE, u32, ttnn.ROW_MAJOR_LAYOUT),
            ("kv_row_hit", inputs.kv_row_hit, (1, lanes, MAX_LANES, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT),
        )
        if len(inputs.kv_row_start_lanes) != lanes:
            raise ValueError(f"QSA lane inputs carry {len(inputs.kv_row_start_lanes)} slab rows, expected {lanes}")
        for name, tensor, shape, dtype, layout in expected:
            _require_shape(tensor, shape, f"QSA lane input {name}")
            if tensor.dtype != dtype or tensor.layout != layout:
                raise RuntimeError(
                    f"QSA lane input {name} must be {dtype} {layout} {list(shape)}, got {tensor_metadata(tensor)}"
                )

    def _write_compressed_index_lanes(
        self,
        state: Qwen38TTNNQSALaneState,
        raw_key,
        block_start_cos,
        block_start_sin,
        lanes: Qwen38TTNNQSALaneInputs,
        lane_constants: Qwen38TTNNQSALaneConstants,
    ) -> None:
        count = state.lanes
        # Ring slot P_u % 4 of lane u <- its raw key row: the selection matmul places row u of the raw-key tile at
        # row P_u % 4 of lane u's ring tile (one nonzero term per element, fp32 accumulation), the keep column
        # zeroes that slot first.
        placed = ttnn.matmul(
            lanes.ring_hit_tiles,
            raw_key,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(raw_key)
        _require_shape(placed, (1, count, CACHE_WRITE_ROWS, INDEX_HEAD_DIM), "placed lane raw index keys")
        kept = ttnn.multiply(state.raw_key_ring, lanes.ring_keep_col, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ring = ttnn.add(kept, placed, output_tensor=state.raw_key_ring, fast_and_approximate_mode=False)
        if _tensor_key(ring) != _tensor_key(state.raw_key_ring):
            raise RuntimeError("raw QSA lane index key ring update was not in place")
        _deallocate(kept, placed)

        # Each lane's tile reduces as the 1-row ring (rows 4-31 exactly zero, the 1/4-scaled sum over 32 rows), then
        # the B pooled rows become one 32-row tile (rows past B zero) for the row norm and block-start RoPE.
        pooled = ttnn.sum(
            state.raw_key_ring,
            dim=2,
            keepdim=True,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
            scalar=1.0 / COMPRESS_RATIO,
        )
        _require_shape(pooled, (1, count, 1, INDEX_HEAD_DIM), "pooled lane raw index keys")
        pooled_row_major = ttnn.to_layout(pooled, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(pooled)
        pooled_rows = ttnn.experimental.view(pooled_row_major, (1, 1, count, INDEX_HEAD_DIM))  # same pages
        padded_rows = (
            pooled_rows
            if count == MAX_LANES
            else ttnn.pad(
                pooled_rows,
                [(0, 0), (0, 0), (0, MAX_LANES - count), (0, 0)],
                0.0,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        )
        pooled_tile = ttnn.to_layout(padded_rows, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(pooled_row_major, None if padded_rows is pooled_rows else padded_rows)
        _retag_tensor(pooled_tile, reference=state.compressed_index_cache, shard_dim=None)
        _require_shape(pooled_tile, (1, 1, MAX_LANES, INDEX_HEAD_DIM), "pooled lane index key rows")
        normalized = ttnn.rms_norm(
            pooled_tile,
            epsilon=self.rms_norm_eps,
            weight=self.weights.index_k_norm,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(pooled_tile)
        rotated = apply_partial_rope_prefill(normalized, block_start_cos, block_start_sin, 1, ROPE_DIM)
        _deallocate(normalized)
        _retag_tensor(rotated, reference=state.compressed_index_cache, shard_dim=None)
        self.mesh_contract.validate_tensor(rotated, placement=TensorPlacement.REPLICATED)
        _require_shape(rotated, (1, 1, MAX_LANES, INDEX_HEAD_DIM), "rotated lane index key rows")

        # Rows to users: lane u's row is user u's one-head input, one user per core, all users in one write.
        rotated_row_major = ttnn.to_layout(rotated, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(rotated)
        lane_rows = (
            rotated_row_major
            if count == MAX_LANES
            else ttnn.slice(
                rotated_row_major, (0, 0, 0, 0), (1, 1, count, INDEX_HEAD_DIM), memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
        )
        users = ttnn.experimental.view(lane_rows, (1, count, 1, INDEX_HEAD_DIM))  # same pages
        users_tiled = ttnn.to_layout(users, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(rotated_row_major, None if lane_rows is rotated_row_major else lane_rows)
        _require_shape(users_tiled, (1, count, 1, INDEX_HEAD_DIM), "compressed lane rows as users")
        users_sharded = ttnn.to_memory_config(users_tiled, lane_constants.compressed_rows_memory_config)
        _deallocate(users_tiled)
        table_kwargs, table_rows = _paged_lane_table_rows(state)  # paged lanes: user u's stick is table row u
        result = ttnn.experimental.paged_update_cache(
            state.compressed_index_cache,
            users_sharded,
            update_idxs_tensor=lanes.block_index_i32,
            **table_kwargs,
        )
        if _tensor_key(result) != _tensor_key(state.compressed_index_cache):
            raise RuntimeError("compressed QSA lane index update was not in place")
        _deallocate(users_sharded, table_rows)

    def _score_blocks_lanes(
        self,
        index_query,
        state: Qwen38TTNNQSALaneState,
        lanes: Qwen38TTNNQSALaneInputs,
        lane_constants: Qwen38TTNNQSALaneConstants,
    ):
        count, blocks = state.lanes, self.allocated_compressed_blocks
        rows = blocks + ttnn.TILE_SIZE
        # Row u of the 32-row query tile is scored against lane u's blocks only: the wide form scores the flat
        # view once (its window is the last user's never-written tile, so every column is visible) and slices
        # lane u's column range; the per-lane form scores user u's slots per call.  Lane u's row is then row u
        # of the lane-local [32, blocks] score rows the chunk stages take (rows past B zero).
        lane_rows = []
        if lane_constants.indexer_form == "wide":
            if state.paged is not None:
                raise ValueError("the paged lanes score with the per-lane indexer")
            local_scores = ttnn.experimental.indexer_score_dsa(
                index_query,
                state.compressed_index_cache_flat,
                self.index_gate,
                chunk_start_idx=count * rows - ttnn.TILE_SIZE,
                compute_kernel_config=self.indexer_compute_config,
                seq_shard_axes=[STAGING_AXIS],
            )
            for lane in range(count):
                lane_rows.append(
                    ttnn.slice(
                        local_scores,
                        (0, 0, lane, lane * rows),
                        (1, 1, lane + 1, lane * rows + blocks),
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                )
            _deallocate(local_scores)
        else:
            for lane in range(count):
                local_scores = ttnn.experimental.indexer_score_dsa(
                    index_query,
                    state.compressed_index_cache,
                    self.index_gate,
                    chunk_start_idx=self.indexer_chunk_start,
                    compute_kernel_config=self.indexer_compute_config,
                    seq_shard_axes=[STAGING_AXIS],
                    **_indexer_bound(_lane_bound(lanes, lane)),
                    **(
                        _paged_lane_indexer_kwargs(state, blocks, lane)
                        if state.paged is not None
                        else {"cache_batch_idx": lane}
                    ),
                )
                lane_rows.append(
                    ttnn.slice(
                        local_scores, (0, 0, lane, 0), (1, 1, lane + 1, blocks), memory_config=ttnn.DRAM_MEMORY_CONFIG
                    )
                )
                _deallocate(local_scores)
        stacked = lane_rows[0] if count == 1 else ttnn.concat(lane_rows, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if count > 1:
            _deallocate(*lane_rows)
        score_rows = (
            stacked
            if count == MAX_LANES
            else ttnn.pad(
                stacked, [(0, 0), (0, 0), (0, MAX_LANES - count), (0, 0)], 0.0, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
        )
        if score_rows is not stacked:
            _deallocate(stacked)
        self.mesh_contract.mark_local_partial(
            score_rows,
            replicated_reference=state.compressed_index_cache,
            expected_shape=(1, 1, MAX_LANES, blocks),
        )
        # the TP sum of the generic body (_score_blocks_generic): TP2's gather + add, TP1's identity (W14a)
        scores = _sum_over_tp(score_rows, self.collective_topology)
        self.mesh_contract.validate_tensor(scores, placement=TensorPlacement.REPLICATED)
        masked = ttnn.add(
            scores,
            lanes.indexer_neg_mask,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            fast_and_approximate_mode=False,
        )
        _deallocate(scores)
        _require_shape(masked, (1, 1, MAX_LANES, blocks), "masked QSA lane block scores")
        if masked.dtype != ttnn.bfloat16 or masked.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"masked QSA lane block scores must be BF16 ROW_MAJOR, got {tensor_metadata(masked)}")
        return masked

    def _materialize_rows_lanes(
        self,
        masked_scores,
        lanes: Qwen38TTNNQSALaneInputs,
        constants: Qwen38TTNNQSAChunkConstants,
        lane_constants: Qwen38TTNNQSALaneConstants,
        state: Qwen38TTNNQSALaneState | None = None,
    ):
        # The chunk's row materialization with lane u's KV offset folded into its block-offset row: the expanded
        # ids and the tail ids (lanes.row_fill) address lane u's region of the flat cache; the sentinels are
        # untouched (the offset rows are added before the keep mask and the OR).
        block_ids = ttnn.experimental.topk_large_indices(masked_scores, k=BLOCK_TOPK, **_topk_bound(lanes.topk_valid_length))
        _deallocate(masked_scores)
        _require_shape(block_ids, (1, 1, MAX_LANES, BLOCK_TOPK), "top-k QSA lane block IDs")
        if block_ids.dtype != ttnn.uint32 or block_ids.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(
                f"topk_large_indices must return UINT32 ROW_MAJOR block IDs, got {tensor_metadata(block_ids)}"
            )
        starts = ttnn.bitwise_left_shift(block_ids, 2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(block_ids)
        repeated = ttnn.repeat_interleave(starts, repeats=COMPRESS_RATIO, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(starts)
        expanded = ttnn.add(repeated, lane_constants.block_offsets_lanes, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(repeated)
        _require_shape(expanded, (1, 1, MAX_LANES, TOKEN_BUDGET), "expanded QSA lane block indices")
        template = ttnn.concat([expanded, constants.sentinel_pad_rows], dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(expanded)
        kept = ttnn.bitwise_and(template, lanes.row_keep_bits, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(template)
        sparse_indices = ttnn.bitwise_or(kept, lanes.row_fill, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(kept)
        _require_shape(sparse_indices, (1, 1, MAX_LANES, SPARSE_INDEX_CAPACITY), "QSA lane sparse indices")
        if sparse_indices.dtype != ttnn.uint32 or sparse_indices.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"sparse QSA indices must be UINT32 ROW_MAJOR, got {tensor_metadata(sparse_indices)}")
        if state is not None and state.paged is not None:
            # M4 W14b: row u's lane-local ids through lane u's table row (rows past the lanes: the null block)
            from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_pages

            physical = qsa_pages.paged_rows_composed(
                sparse_indices, state.paged.page_table.tensor, state.paged.paging.page_size, per_row=True
            )
            _deallocate(sparse_indices)
            _retag_tensor(physical, reference=self.sentinel_pad, shard_dim=None)
            sparse_indices = physical
        self.mesh_contract.validate_tensor(sparse_indices, placement=TensorPlacement.REPLICATED)
        return sparse_indices

    def _write_packed_kv_lanes(
        self,
        state: Qwen38TTNNQSALaneState,
        key,
        value,
        lanes: Qwen38TTNNQSALaneInputs,
    ) -> None:
        count = state.lanes
        packed_rows = ttnn.concat([value, key], dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(value, key)
        _require_shape(packed_rows, (1, 1, MAX_LANES, KV_ROW_WIDTH), "packed QSA lane KV rows")
        # Staging row P_u % 32 of lane u <- its packed row (the selection matmul and the keep column, in place on
        # the TILE staging), then one untilize of every lane's tile feeds the per-lane ROW_MAJOR slab writes at
        # row u*C + (P_u & ~31), read on device from the lane's metadata scalar.
        placed = ttnn.matmul(
            lanes.kv_hit_tiles,
            packed_rows,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(packed_rows)
        _require_shape(placed, (1, count, CACHE_WRITE_ROWS, KV_ROW_WIDTH), "placed packed QSA lane KV")
        kept = ttnn.multiply(state.kv_staging, lanes.kv_keep_col, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        staged = ttnn.add(kept, placed, output_tensor=state.kv_staging, fast_and_approximate_mode=False)
        if _tensor_key(staged) != _tensor_key(state.kv_staging):
            raise RuntimeError("QSA lane KV staging update was not in place")
        _deallocate(kept, placed)
        self._write_kv_slabs_lanes(
            state, state.kv_staging, lanes.kv_row_start_lanes, label="filled QSA lane KV staging"
        )

    def _write_kv_slabs_lanes(self, state: Qwen38TTNNQSALaneState, staging_tiled, row_starts, *, label: str) -> None:
        """One untilize of every lane's ``[1,B,32,512]`` staging tile, then lane u's slab written at its flat-cache
        row ``row_starts[u]`` (read on device from the lane's metadata scalar); the staging is left to the caller."""

        count = state.lanes
        slabs = ttnn.to_layout(staging_tiled, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _retag_tensor(slabs, reference=state.packed_kv_cache, shard_dim=1)
        _require_shape(slabs, (1, count, CACHE_WRITE_ROWS, KV_ROW_WIDTH), label)
        for lane in range(count):
            slab = (
                slabs
                if count == 1
                else ttnn.slice(
                    slabs,
                    (0, lane, 0, 0),
                    (1, lane + 1, CACHE_WRITE_ROWS, KV_ROW_WIDTH),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            )
            _retag_tensor(slab, reference=state.packed_kv_cache, shard_dim=1)
            self.mesh_contract.validate_tensor(slab, placement=TensorPlacement.KV_PAIR_GROUPED, shard_dim=1)
            if state.paged is not None:
                # M4 W14b: lane u's 32 rows through lane u's table row from its logical block start (device scalar)
                from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_pages

                qsa_pages.kv_page_scatter(
                    slab,
                    state.packed_kv_cache,
                    state.paged.page_table.tensor,
                    rows=CACHE_WRITE_ROWS,
                    page_size=state.paged.paging.page_size,
                    position=row_starts[lane],
                    table_row=lane,
                )
                if slab is not slabs:
                    _deallocate(slab)
                continue
            result = ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                state.packed_kv_cache,
                slab,
                self.slot_zero,
                row_starts[lane],
                0,  # layer_idx inside this one-layer cache
                1,  # num_layers
                STAGING_AXIS,
            )
            if _tensor_key(result) != _tensor_key(state.packed_kv_cache):
                raise RuntimeError("row-major QSA lane KV update was not in place")
            if slab is not slabs:
                _deallocate(slab)
        _deallocate(slabs)

    def forward_decode_lanes(
        self,
        hidden_rows,
        state: Qwen38TTNNQSALaneState,
        *,
        cos,
        sin,
        block_start_cos,
        block_start_sin,
        lanes: Qwen38TTNNQSALaneInputs,
        constants: Qwen38TTNNQSAChunkConstants,
        lane_constants: Qwen38TTNNQSALaneConstants,
    ):
        """Decode one token per lane at the lanes' own positions; same op sequence for every position row.

        ``hidden_rows`` is the ``[1,1,32,640]`` hidden-sharded tile with row u = lane u; ``state`` is mutated in place
        and keeps its addresses; ``lanes`` holds the per-step tensors of :func:`derive_qsa_lane_inputs`. Returns the
        ``[1,1,32,640]`` BF16 TILE output rows; the input is left for the caller to release.
        """

        self._validate_lane_state(state)
        self._validate_rope_rows(cos, sin, CHUNK_ROWS, "QSA lane RoPE")
        self._validate_rope_rows(block_start_cos, block_start_sin, CHUNK_ROWS, "QSA lane block-start RoPE")
        self._validate_lane_inputs(lanes, state.lanes)
        if constants.rows != CHUNK_ROWS:
            raise ValueError(
                f"QSA lanes run on the {CHUNK_ROWS}-row tile, the chunk constants have {constants.rows} rows"
            )
        if constants.allocated_compressed_blocks != self.allocated_compressed_blocks:
            raise ValueError(
                f"QSA chunk constants were built for {constants.allocated_compressed_blocks} blocks, "
                f"the layer has {self.allocated_compressed_blocks}"
            )
        if lane_constants.lanes != state.lanes or lane_constants.allocated_context != self.allocated_context:
            raise ValueError(
                f"QSA lane constants were built for {lane_constants.lanes} lanes at {lane_constants.allocated_context} "
                f"tokens, the state has {state.lanes} lanes at {self.allocated_context}"
            )

        full_hidden = self._all_gather_hidden_rows(hidden_rows, constants)
        index_query, raw_key = self._index_projection_rows(full_hidden, None, cos, sin, constants, then_main=True)
        self._write_compressed_index_lanes(state, raw_key, block_start_cos, block_start_sin, lanes, lane_constants)
        masked_scores = self._score_blocks_lanes(index_query, state, lanes, lane_constants)
        _deallocate(index_query)
        sparse_indices = self._materialize_rows_lanes(masked_scores, lanes, constants, lane_constants, state)

        query, gate, key, value = self._main_projection_rows(full_hidden, None, cos, sin, constants)
        self._write_packed_kv_lanes(state, key, value, lanes)
        local_attention = self._sparse_value_attention_rows(query, gate, sparse_indices, state, constants)
        _deallocate(sparse_indices)
        output = self._project_output_rows(local_attention, full_hidden, constants)
        _deallocate(full_hidden)
        return output

    # ------------------------------------------------------------------ lane verify (B lanes x R rows, one tile)

    def allocate_lane_verify_state(self, lanes: int) -> Qwen38TTNNQSALaneVerifyState:
        require_tp4_body("lane verify state")
        lanes = require_lane_count(lanes, label="QSA lane verify lanes")
        epoch = self._next_epoch
        self._next_epoch += 1
        self._live_generic_epochs.add(epoch)
        return Qwen38TTNNQSALaneVerifyState(
            layer_index=self.layer_index,
            epoch=epoch,
            lanes=lanes,
            raw_history=self._allocate_replicated_tile_zeros((1, lanes, CACHE_WRITE_ROWS, INDEX_HEAD_DIM)),
            raw_rows=self._allocate_replicated_tile_zeros((1, 1, lanes * CACHE_WRITE_ROWS, INDEX_HEAD_DIM)),
        )

    def release_lane_verify_state(self, state: Qwen38TTNNQSALaneVerifyState) -> None:
        self._validate_lane_verify_state(state)
        _deallocate(state.raw_history, state.raw_rows)
        self._live_generic_epochs.remove(state.epoch)

    def _validate_lane_verify_state(self, state: Qwen38TTNNQSALaneVerifyState) -> int:
        if state.layer_index != self.layer_index:
            raise ValueError(f"QSA lane verify state belongs to layer {state.layer_index}, expected {self.layer_index}")
        if state.epoch not in self._live_generic_epochs:
            raise ValueError(f"QSA lane verify state epoch {state.epoch} was not allocated by this module")
        lanes = require_lane_count(state.lanes, label="QSA lane verify lanes", error_type=RuntimeError)
        for label, tensor, shape in (
            ("QSA lane raw history", state.raw_history, (1, lanes, CACHE_WRITE_ROWS, INDEX_HEAD_DIM)),
            ("QSA lane raw rows", state.raw_rows, (1, 1, lanes * CACHE_WRITE_ROWS, INDEX_HEAD_DIM)),
        ):
            _require_shape(tensor, shape, label)
            if tensor.dtype != ttnn.bfloat16 or tensor.layout != ttnn.TILE_LAYOUT:
                raise RuntimeError(f"{label} must be BF16 TILE, got {tensor_metadata(tensor)}")
            self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)
        if _tensor_key(state.raw_history) == _tensor_key(state.raw_rows):
            raise RuntimeError("QSA lane raw history and raw rows must be distinct buffers")
        return lanes

    def _raw_window_lanes(self, verify_state: Qwen38TTNNQSALaneVerifyState):
        """``[raw_history_u | raw_rows_u]`` per lane, ``[1,B,64,128]``: the raw rows viewed ``[1,B,32,128]`` (whole
        tiles, the same pages) beside the history tiles."""

        rows = ttnn.experimental.view(verify_state.raw_rows, (1, verify_state.lanes, CACHE_WRITE_ROWS, INDEX_HEAD_DIM))
        _retag_tensor(rows, reference=verify_state.raw_rows, shard_dim=None)
        window = ttnn.concat([verify_state.raw_history, rows], dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _retag_tensor(window, reference=verify_state.raw_rows, shard_dim=None)
        _require_shape(window, (1, verify_state.lanes, RAW_WINDOW_TILE_ROWS, INDEX_HEAD_DIM), "QSA lane raw window")
        return window

    def commit_verify_lanes(
        self,
        verify_state: Qwen38TTNNQSALaneVerifyState,
        selectors,
        *,
        target: Qwen38TTNNQSALaneVerifyState | None = None,
    ) -> None:
        """``raw_history_u <- window_u[c_u : c_u + 3]`` for every lane: one equal-batch exact 0/1 selection matmul
        against the pass's per-lane ``history_select`` (the KEEP row copies an inactive lane's history unchanged). With
        ``target`` the histories land in ``target.raw_history`` and ``verify_state`` is read only (as in
        :meth:`commit_verify`)."""

        lanes = self._validate_lane_verify_state(verify_state)
        target = verify_state if target is None else target
        if self._validate_lane_verify_state(target) != lanes:
            raise ValueError("QSA lane commit target must hold the same lane count")
        _require_shape(
            selectors.history_select, (1, lanes, CHUNK_ROWS, RAW_WINDOW_TILE_ROWS), "QSA lane history select"
        )
        if selectors.history_select.dtype != ttnn.bfloat16:
            raise RuntimeError(f"QSA lane history select must be BF16, got {selectors.history_select.dtype}")
        window = self._raw_window_lanes(verify_state)
        landed = ttnn.matmul(
            selectors.history_select,
            window,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
            optional_output_tensor=target.raw_history,
        )
        if landed is not None and _tensor_key(landed) != _tensor_key(target.raw_history):
            raise RuntimeError("QSA lane raw history select did not land in its persistent buffer")
        _deallocate(window)

    def _write_compressed_index_lanes_verify(
        self,
        state: Qwen38TTNNQSALaneState,
        verify_state: Qwen38TTNNQSALaneVerifyState,
        raw_key,
        block_start_cos,
        block_start_sin,
        inputs: Qwen38TTNNQSALaneVerifyInputs,
        lane_constants: Qwen38TTNNQSALaneConstants,
        lane_verify: Qwen38TTNNQSALaneVerifyConstants,
    ) -> None:
        """The lane-major raw keys into every lane's raw rows (the expand select: exact row copies), the two block
        means of every lane pooled over its raw window (one 0.25-select matmul per lane, equal batch) and gathered
        into ONE 32-row tile (row ``2u + i`` = lane u's block i) before the norm and the block-start RoPE whose cos /
        sin rows are lanes ``2u + i``; then, per block, every lane's row picked into user u's row 0 and written by one
        ``paged_update_cache`` at the lanes' block indices.  An inactive lane's pooled rows are junk landing in blocks
        at or past ``P_u // 4`` that its own indexer mask hides until its next real pass rewrites them."""

        count = state.lanes
        dram = ttnn.DRAM_MEMORY_CONFIG
        landed = ttnn.matmul(
            lane_verify.expand_select,
            raw_key,
            memory_config=dram,
            compute_kernel_config=self.compute_config,
            optional_output_tensor=verify_state.raw_rows,
        )
        if landed is not None and _tensor_key(landed) != _tensor_key(verify_state.raw_rows):
            raise RuntimeError("QSA lane verify raw rows were not landed in place")
        _deallocate(raw_key)
        window = self._raw_window_lanes(verify_state)
        pooled_lanes = ttnn.matmul(
            inputs.pool_select, window, memory_config=dram, compute_kernel_config=self.compute_config
        )
        _deallocate(window)
        _require_shape(pooled_lanes, (1, count, CHUNK_ROWS, INDEX_HEAD_DIM), "pooled QSA lane verify index keys")
        pooled_flat = ttnn.experimental.view(pooled_lanes, (1, 1, count * CHUNK_ROWS, INDEX_HEAD_DIM))
        _retag_tensor(pooled_flat, reference=pooled_lanes, shard_dim=None)
        pooled = ttnn.matmul(
            lane_verify.pick_pooled, pooled_flat, memory_config=dram, compute_kernel_config=self.compute_config
        )
        _deallocate(pooled_lanes)
        _retag_tensor(pooled, reference=state.compressed_index_cache, shard_dim=None)
        _require_shape(pooled, (1, 1, CHUNK_ROWS, INDEX_HEAD_DIM), "pooled QSA lane verify index tile")
        normalized = ttnn.rms_norm(
            pooled,
            epsilon=self.rms_norm_eps,
            weight=self.weights.index_k_norm,
            memory_config=dram,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(pooled)
        rotated = apply_partial_rope_prefill(normalized, block_start_cos, block_start_sin, 1, ROPE_DIM)
        _deallocate(normalized)
        _retag_tensor(rotated, reference=state.compressed_index_cache, shard_dim=None)
        self.mesh_contract.validate_tensor(rotated, placement=TensorPlacement.REPLICATED)
        _require_shape(rotated, (1, 1, CHUNK_ROWS, INDEX_HEAD_DIM), "rotated QSA lane verify index keys")
        for block, block_index in enumerate(inputs.block_index_i32):
            picked = ttnn.matmul(
                lane_verify.pick_users[block], rotated, memory_config=dram, compute_kernel_config=self.compute_config
            )
            _retag_tensor(picked, reference=rotated, shard_dim=None)
            _require_shape(picked, (1, count, CHUNK_ROWS, INDEX_HEAD_DIM), f"picked QSA lane verify users {block}")
            users = ttnn.reshape(
                picked, ttnn.Shape((1, count, 1, INDEX_HEAD_DIM)), ttnn.Shape(tuple(picked.padded_shape))
            )  # row 0 of every lane's tile: the same pages
            users.update_tensor_topology(picked.tensor_topology())
            users_sharded = ttnn.to_memory_config(users, lane_constants.compressed_rows_memory_config)
            _deallocate(picked)
            result = ttnn.experimental.paged_update_cache(
                state.compressed_index_cache, users_sharded, update_idxs_tensor=block_index
            )
            if _tensor_key(result) != _tensor_key(state.compressed_index_cache):
                raise RuntimeError("compressed QSA lane verify index update was not in place")
            _deallocate(users_sharded)
        _deallocate(rotated)

    def _score_blocks_lanes_verify(
        self,
        index_query,
        state: Qwen38TTNNQSALaneState,
        inputs: Qwen38TTNNQSALaneVerifyInputs,
        lane_verify: Qwen38TTNNQSALaneVerifyConstants,
    ):
        """The wide indexer once over the lane-major query tile and the flat compressed cache, row r windowed to
        lane_of(r)'s columns (the fused row windows, or the chain's slices), the score all-reduce and the per-row mask.
        """

        count, blocks = state.lanes, self.allocated_compressed_blocks
        rows = blocks + ttnn.TILE_SIZE
        local_scores = ttnn.experimental.indexer_score_dsa(
            index_query,
            state.compressed_index_cache_flat,
            self.index_gate,
            chunk_start_idx=count * rows - ttnn.TILE_SIZE,
            compute_kernel_config=self.indexer_compute_config,
            seq_shard_axes=[STAGING_AXIS],
        )
        score_rows = self._lane_score_rows_of(local_scores, lane_verify.lanes_of_rows, count, rows, blocks)
        _deallocate(local_scores)
        _require_shape(score_rows, (1, 1, CHUNK_ROWS, blocks), "local QSA lane verify block scores")
        self.mesh_contract.mark_local_partial(
            score_rows, replicated_reference=state.compressed_index_cache, expected_shape=(1, 1, CHUNK_ROWS, blocks)
        )
        scores = ttnn.all_reduce(
            score_rows,
            cluster_axis=TP_AXIS,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=self.collective_topology,
        )
        _deallocate(score_rows)
        self.mesh_contract.validate_tensor(scores, placement=TensorPlacement.REPLICATED)
        masked = ttnn.add(
            scores, inputs.indexer_neg_mask, memory_config=ttnn.DRAM_MEMORY_CONFIG, fast_and_approximate_mode=False
        )
        _deallocate(scores)
        _require_shape(masked, (1, 1, CHUNK_ROWS, blocks), "masked QSA lane verify block scores")
        if masked.dtype != ttnn.bfloat16 or masked.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(
                f"masked QSA lane verify block scores must be BF16 ROW_MAJOR, got {tensor_metadata(masked)}"
            )
        return masked

    def _write_packed_kv_lanes_verify(
        self, state: Qwen38TTNNQSALaneState, key, value, inputs: Qwen38TTNNQSALaneVerifyInputs
    ) -> None:
        """Every lane's current block: its resident rows read out of the flat cache at the lane's (redirected) rows,
        the rows below ``P_u % 32`` kept, the lane's new rows placed by the staging select (an A-batched matmul
        against the lane-major packed tile), untilized once and written per lane; then every lane's next block."""

        count = state.lanes
        dram = ttnn.DRAM_MEMORY_CONFIG
        packed_tiled = ttnn.concat([value, key], dim=3, memory_config=dram)
        _deallocate(value, key)
        _require_shape(packed_tiled, (1, 1, CHUNK_ROWS, KV_ROW_WIDTH), "packed QSA lane verify KV rows")
        looked_up = ttnn.embedding(
            inputs.kv_read_indices,
            state.packed_kv_cache,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=dram,
        )
        resident = ttnn.unsqueeze_to_4D(looked_up) if len(looked_up.shape) == 3 else looked_up
        _retag_tensor(resident, reference=state.packed_kv_cache, shard_dim=1)
        _require_shape(resident, (1, 1, count * CACHE_WRITE_ROWS, KV_ROW_WIDTH), "resident QSA lane KV block rows")
        blocks = ttnn.experimental.view(resident, (1, count, CACHE_WRITE_ROWS, KV_ROW_WIDTH))
        _retag_tensor(blocks, reference=state.packed_kv_cache, shard_dim=1)
        kept = ttnn.multiply(blocks, inputs.stage_keep, memory_config=dram)
        _deallocate(resident)  # the 4D owner of the lookup's buffer (the lane view shares it)
        placed = ttnn.matmul(
            inputs.stage_a_select, packed_tiled, memory_config=dram, compute_kernel_config=self.compute_config
        )
        _retag_tensor(placed, reference=state.packed_kv_cache, shard_dim=1)
        staged = ttnn.add(kept, placed, memory_config=dram, fast_and_approximate_mode=False)
        _deallocate(kept, placed)
        _retag_tensor(staged, reference=state.packed_kv_cache, shard_dim=1)
        self._write_kv_slabs_lanes(state, staged, inputs.kv_row_start_lanes, label="QSA lane verify current blocks")
        _deallocate(staged)
        if inputs.single_row:  # one row per lane: it never reaches the next block (the B=1 draft rows' rule)
            _deallocate(packed_tiled)
            return
        placed_next = ttnn.matmul(
            inputs.stage_b_select, packed_tiled, memory_config=dram, compute_kernel_config=self.compute_config
        )
        _deallocate(packed_tiled)
        _retag_tensor(placed_next, reference=state.packed_kv_cache, shard_dim=1)
        self._write_kv_slabs_lanes(
            state, placed_next, inputs.kv_row_start_next_lanes, label="QSA lane verify next blocks"
        )
        _deallocate(placed_next)

    def forward_verify_lanes(
        self,
        hidden_rows,
        state: Qwen38TTNNQSALaneState,
        verify_state: Qwen38TTNNQSALaneVerifyState,
        *,
        cos,
        sin,
        block_start_cos,
        block_start_sin,
        inputs: Qwen38TTNNQSALaneVerifyInputs,
        constants: Qwen38TTNNQSAChunkConstants,
        lane_constants: Qwen38TTNNQSALaneConstants,
        lane_verify: Qwen38TTNNQSALaneVerifyConstants,
    ):
        """The R rows ``P_u .. P_u + R - 1`` of every lane in one lane-major 32-row tile; same op sequence for every
        position row.

        ``state`` is mutated in place (an inactive lane's KV writes land in the scratch rows);
        ``verify_state.raw_rows`` takes the pass's raw keys per lane and ``raw_history`` is read only
        (:meth:`commit_verify_lanes` commits it). Returns the ``[1,1,32,640]`` BF16 TILE hidden-sharded rows.
        """

        self._validate_lane_state(state)
        lanes = self._validate_lane_verify_state(verify_state)
        self._validate_rope_rows(cos, sin, CHUNK_ROWS, "QSA lane verify RoPE")
        self._validate_rope_rows(block_start_cos, block_start_sin, CHUNK_ROWS, "QSA lane verify block-start RoPE")
        if state.lanes != lanes or lane_constants.lanes != lanes or lane_verify.lanes != lanes:
            raise ValueError(
                f"QSA lane verify: state {state.lanes}, verify state {lanes}, lane constants {lane_constants.lanes} "
                f"and lane verify constants {lane_verify.lanes} lanes must agree"
            )
        if state.paged is not None:
            raise ValueError("QSA lane verify runs on flat lane caches (the paged lanes have no scratch rows)")
        if inputs.lanes != lanes or state.kv_scratch_rows < 2 * CACHE_WRITE_ROWS:
            raise ValueError(
                f"QSA lane verify inputs are for {inputs.lanes} lanes and the flat cache has {state.kv_scratch_rows} "
                f"scratch rows; the redirect needs {2 * CACHE_WRITE_ROWS}"
            )
        if constants.rows != CHUNK_ROWS or constants.allocated_compressed_blocks != self.allocated_compressed_blocks:
            raise ValueError("QSA lane verify runs on the layer's 32-row chunk constants")
        if (
            lane_constants.allocated_context != self.allocated_context
            or lane_verify.allocated_context != self.allocated_context
        ):
            raise ValueError("QSA lane constants were built for another context")

        full_hidden = self._all_gather_hidden_rows(hidden_rows, constants)
        index_query, raw_key = self._index_projection_rows(full_hidden, None, cos, sin, constants, then_main=True)
        self._write_compressed_index_lanes_verify(
            state, verify_state, raw_key, block_start_cos, block_start_sin, inputs, lane_constants, lane_verify
        )
        masked_scores = self._score_blocks_lanes_verify(index_query, state, inputs, lane_verify)
        _deallocate(index_query)
        sparse_indices = self._materialize_rows_lanes(masked_scores, inputs, constants, lane_verify)

        query, gate, key, value = self._main_projection_rows(full_hidden, None, cos, sin, constants)
        self._write_packed_kv_lanes_verify(state, key, value, inputs)
        local_attention = self._sparse_value_attention_rows(query, gate, sparse_indices, state, constants)
        _deallocate(sparse_indices)
        output = self._project_output_rows(local_attention, full_hidden, constants)
        _deallocate(full_hidden)
        return output

    # ------------------------------------------------------------------ fused lane body (the six programs at B rows)
    # _forward_decode_lanes_fused is _forward_decode_generic_fused over B lanes: the same six ttnn/fused/qsa_block
    # programs with rows = lanes, on the lane tile viewed as its B valid rows (same pages), so every kept kernel runs
    # the 1-row body's configuration. Bound to forward_decode_lanes at construction when all six programs are on.

    def _validate_lane_call(
        self, state, cos, sin, block_start_cos, block_start_sin, lanes, constants, lane_constants
    ) -> int:
        """The lane body's argument checks (:meth:`forward_decode_lanes`'s, shared with the fused form)."""

        self._validate_lane_state(state)
        self._validate_rope_rows(cos, sin, CHUNK_ROWS, "QSA lane RoPE")
        self._validate_rope_rows(block_start_cos, block_start_sin, CHUNK_ROWS, "QSA lane block-start RoPE")
        self._validate_fused_lane_inputs(lanes, state.lanes)
        if constants.rows != CHUNK_ROWS:
            raise ValueError(
                f"QSA lanes run on the {CHUNK_ROWS}-row tile, the chunk constants have {constants.rows} rows"
            )
        if constants.allocated_compressed_blocks != self.allocated_compressed_blocks:
            raise ValueError(
                f"QSA chunk constants were built for {constants.allocated_compressed_blocks} blocks, "
                f"the layer has {self.allocated_compressed_blocks}"
            )
        if lane_constants.lanes != state.lanes or lane_constants.allocated_context != self.allocated_context:
            raise ValueError(
                f"QSA lane constants were built for {lane_constants.lanes} lanes at {lane_constants.allocated_context} "
                f"tokens, the state has {state.lanes} lanes at {self.allocated_context}"
            )
        return state.lanes

    @staticmethod
    def _lane_rows_view(tensor, rows: int):
        """``tensor`` [1, n, 32, W] (one padded row tile per dim-1 index) as the logical rows ``[1, n, rows, W]`` of
        the same tile: a metadata view (same buffer, same pages; never released on its own -- the buffer's owner
        releases it), the distributed topology copied over.  ``rows == 32`` returns the tensor itself."""

        shape = _shape(tensor)
        if shape[2] == rows:
            return tensor
        view = ttnn.reshape(
            tensor, ttnn.Shape((shape[0], shape[1], rows, shape[3])), ttnn.Shape(tuple(tensor.padded_shape))
        )
        view.update_tensor_topology(tensor.tensor_topology())
        return view

    def _all_gather_hidden_lanes_fused(self, hidden_lanes, rows: int):
        """:meth:`_all_gather_hidden` on the B-row view of the lane tile: the gathered rows land in the eight-core
        activation shard the index and main linears read (one tile, the 1-row body's own gather)."""

        _require_shape(hidden_lanes, (1, 1, rows, HIDDEN_SIZE // TP_SIZE), "QSA lane hidden rows")
        self.mesh_contract.validate_tensor(hidden_lanes, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        full_hidden = _gather_hidden(hidden_lanes, self.hidden_act_memory_config)  # TP1: a copy (W14a)
        _require_shape(full_hidden, (1, 1, rows, HIDDEN_SIZE), "QSA lane hidden all-gather")
        self.mesh_contract.validate_tensor(full_hidden, placement=TensorPlacement.REPLICATED)
        return full_hidden

    def _score_blocks_lanes_fused(
        self,
        index_query,
        state: Qwen38TTNNQSALaneState,
        lanes: Qwen38TTNNQSALaneInputs,
        lane_constants: Qwen38TTNNQSALaneConstants,
    ):
        """:meth:`_score_blocks_lanes` up to the lane rows (the wide indexer on the flat cache with the lane windows
        taken by ``_lane_score_rows_of``, qsa_block's program here, in place of the chain's B slices and concat; or one
        indexer call per lane), then the 1-row fused form's collective split: the all-gather of the B local rows
        (device d's rows at d * B) and the fused merge (ttnn/fused/qsa_block.score_merge: moreh_sum's device order,
        then the lane inputs' mask rows, read per lane)."""

        count, blocks = state.lanes, self.allocated_compressed_blocks
        rows = blocks + ttnn.TILE_SIZE
        tile_shape = ttnn.Shape((1, INDEX_QUERY_HEADS_PER_DEVICE, ttnn.TILE_SIZE, INDEX_HEAD_DIM))
        query_tile = ttnn.reshape(index_query, tile_shape, tile_shape)
        _retag_tensor(query_tile, reference=index_query, shard_dim=1)
        lane_rows = []
        if lane_constants.indexer_form == "wide":
            if state.paged is not None:
                raise ValueError("the paged lanes score with the per-lane indexer")
            local_scores = ttnn.experimental.indexer_score_dsa(
                query_tile,
                state.compressed_index_cache_flat,
                self.index_gate,
                chunk_start_idx=count * rows - ttnn.TILE_SIZE,
                compute_kernel_config=self.indexer_compute_config,
                seq_shard_axes=[STAGING_AXIS],
            )
            lane_rows.append(self._lane_score_rows_of(local_scores, tuple(range(count)), count, rows, blocks))
            _deallocate(local_scores)
        else:
            for lane in range(count):
                local_scores = ttnn.experimental.indexer_score_dsa(
                    query_tile,
                    state.compressed_index_cache,
                    self.index_gate,
                    chunk_start_idx=self.indexer_chunk_start,
                    compute_kernel_config=self.indexer_compute_config,
                    seq_shard_axes=[STAGING_AXIS],
                    **_indexer_bound(_lane_bound(lanes, lane)),
                    **(
                        _paged_lane_indexer_kwargs(state, blocks, lane)
                        if state.paged is not None
                        else {"cache_batch_idx": lane}
                    ),
                )
                lane_rows.append(
                    ttnn.slice(
                        local_scores, (0, 0, lane, 0), (1, 1, lane + 1, blocks), memory_config=ttnn.DRAM_MEMORY_CONFIG
                    )
                )
                _deallocate(local_scores)
        score_rows = (
            lane_rows[0]
            if len(lane_rows) == 1
            else ttnn.concat(lane_rows, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        )
        if len(lane_rows) > 1:
            _deallocate(*lane_rows)
        _require_shape(score_rows, (1, 1, count, blocks), "local QSA lane block scores")
        self.mesh_contract.mark_local_partial(
            score_rows,
            replicated_reference=state.compressed_index_cache,
            expected_shape=(1, 1, count, blocks),
        )
        # the rows as 2 KB pages, as the one-row path gathers them (ttnn.all_gather refuses a 65,536-byte page);
        # device d's row r page c lands at gathered page (d * count + r) * pages + c
        pages = blocks // SCORE_GATHER_PAGE
        paged = ttnn.reshape(score_rows, (1, 1, count * pages, SCORE_GATHER_PAGE))
        _deallocate(score_rows)
        gathered = ttnn.all_gather(
            paged,
            dim=2,
            cluster_axis=TP_AXIS,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _deallocate(paged)
        _require_shape(
            gathered, (1, 1, TP_SIZE * count * pages, SCORE_GATHER_PAGE), "gathered QSA lane block score pages"
        )
        masked = self._score_merge_fused(gathered, lanes.indexer_neg_mask)
        _deallocate(gathered)
        _retag_tensor(masked, reference=state.compressed_index_cache, shard_dim=None)
        self.mesh_contract.validate_tensor(masked, placement=TensorPlacement.REPLICATED)
        _require_shape(masked, (1, 1, count, blocks), "masked QSA lane block scores")
        return masked

    def _forward_decode_lanes_fused(
        self,
        hidden_rows,
        state: Qwen38TTNNQSALaneState,
        *,
        cos,
        sin,
        block_start_cos,
        block_start_sin,
        lanes,
        constants: Qwen38TTNNQSAChunkConstants,
        lane_constants: Qwen38TTNNQSALaneConstants,
    ):
        """:meth:`forward_decode_lanes` with the six ttnn/fused/qsa_block programs at B rows in place of the lane
        chain's 32-row glue; bound at construction when all six are on. Same contract; rows past the lane count are
        exact zeros. ``lanes`` is a full :class:`Qwen38TTNNQSALaneInputs` or a :class:`Qwen38TTNNQSAFusedLaneInputs`."""

        count = self._validate_lane_call(
            state, cos, sin, block_start_cos, block_start_sin, lanes, constants, lane_constants
        )
        hidden_lanes = self._lane_rows_view(hidden_rows, count)
        cos_lanes, sin_lanes, block_cos_lanes, block_sin_lanes = (
            self._lane_rows_view(table, count) for table in (cos, sin, block_start_cos, block_start_sin)
        )
        full_hidden = self._all_gather_hidden_lanes_fused(hidden_lanes, count)
        merged = self._project_merged(full_hidden) if self.weights.merged_only else None
        index_query = self._index_tail_step(
            full_hidden,
            cos_lanes,
            sin_lanes,
            block_cos_lanes,
            block_sin_lanes,
            state,
            lanes,
            projections=merged,
            rows=count,
        )
        masked_scores = self._score_blocks_lanes_fused(index_query, state, lanes, lane_constants)
        _deallocate(index_query)
        sparse_indices = self._materialize_row_fused(
            masked_scores,
            lanes,
            rows=count,
            block_offsets=lane_constants.block_offsets_lanes,
            lanes=True,
            state=state if state.paged is not None else None,
        )
        sparse_query, qg_ws = self._main_tail_step(
            full_hidden,
            cos_lanes,
            sin_lanes,
            state,
            lanes,
            projections=merged,
            rows=count,
            lane_rows=self.allocated_context,
        )
        local_attention = self._sparse_value_attention_fused(
            sparse_query,
            qg_ws,
            sparse_indices,
            state,
            qg_first=0 if merged is None else PROJECTION_FIRST_TILE["qg"],
            rows=count,
            lanes=True,
        )
        _deallocate(sparse_indices)
        output = self._project_output_fused(local_attention, full_hidden, rows=count)
        _deallocate(full_hidden)
        return self._lane_rows_view(output, CHUNK_ROWS)
