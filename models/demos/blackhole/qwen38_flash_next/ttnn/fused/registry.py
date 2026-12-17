# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The fused decode kernels by name and the ``QWEN38_FUSED`` / ``QWEN38_FUSED_OFF`` switches.

Every fused kernel stands in for one named chain of existing ttnn ops. ``DEFAULT_ON`` kernels serve by default;
``QWEN38_FUSED_OFF`` (comma-separated names, or ``all``) falls back to the composed chains and ``QWEN38_FUSED`` switches
an opt-in kernel on. An unregistered name raises, so a typo cannot silently change what runs. Callers resolve once at
construction and keep the choice through trace capture.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from models.demos.blackhole.qwen38_flash_next.config import tp_size_from_env
from models.demos.blackhole.qwen38_flash_next.manifests import ACTIVE_MANIFEST, QWEN38_FLASH_NEXT, QWEN4_35B_A3B

ENV = "QWEN38_FUSED"
OFF_ENV = "QWEN38_FUSED_OFF"
ALL = "all"
# Tolerance classes: BITWISE keeps the chain's arithmetic order; ULP re-associates or fuses the same math; COMPONENT
# moves the chain's precision points (e.g. fp32 state kept), so only the tt/ oracle can judge it.
BITWISE, ULP, COMPONENT = "bitwise", "ulp", "component"
TOLERANCE_CLASSES = (BITWISE, ULP, COMPONENT)
_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
# The kernels that serve by default.
DEFAULT_ON: frozenset[str] = frozenset(
    {
        "gdn_rows_wrap",
        "gdn_rows_scan",
        "gdn_slab_rows",
        "gdn_body",
        "gdn_step",
        "gr_read",
        "gr_recip_last",
        "gr_rows",
        "gr_slab",
        "line_gather",
        "gr_gather",
        "gr_write",
        "greedy_tail",
        "moe_post",
        "moe_slab_reduce",
        "ple",
        "ple_slab",
        "qsa_slab",
        "qsa_slab_score",
        "qsa_score_block",
        "qsa_prefill_gate",
        "qsa_prefill_qk_tail",
        "qsa_prefill_row_group",
        "position_derive",
        "qsa_index_tail",
        "qsa_main_tail",
        "qsa_rows",
        "qsa_rows_post_attention",
        "qsa_rows_index_tail",
        "qsa_post_attention",
        "qsa_score_merge",
        "qsa_selection_row",
        "qsa_widen_partial",
        "router_tail",
        "sampler_tail",
        "sampler_greedy_from_row",
        "mtp_head_greedy_from_rows",
        "candidate_row",
        "mtp_mixer_ds",
        "mtp_mixer",
        "mtp_mixer_packed",
        "mtp_tail_reuse_inputs",
        "mtp_lm_head_chunks",
        "mtp_sampler_merge",
        "mtp_tail_row_a",
        "mtp_final_post_2d",
        "mtp_draft_derive",
        "mtp_verify_derive",
        "shared_expert",
        "moe_dense",
        "host_routed_pack",
        "lm_head_topk",
    }
)


# The tensor-parallel widths each kernel is proven correct at. Every kernel was written for and validated on the TP4
# (1x4) layout; at TP1 / TP2 a kernel runs only when this table names it there (a device proof at that width against
# the composed chain or the tt/ oracle), otherwise it is refused by admission and its composed chain serves. Several
# kernels are silently wrong at another width (gr_read's 1/H scaler, greedy_tail's staging, qsa_index_tail's head 0,
# the GDN rows buffers), so the default is refusal. An explicit QWEN38_FUSED request for a refused kernel raises.
#
# The proofs are per model (keyed (model, TP)): a proof at one model's shapes says nothing about another's.
# TP_ADMITTED is the active model's table (QWEN38_MODEL); the first model's entries follow.
TP4_ONLY = frozenset({4})
TP_ADMITTED_BY_MODEL: dict[str, dict[str, frozenset[int]]] = {QWEN38_FLASH_NEXT.key: {}}
TP_ADMITTED: dict[str, frozenset[int]] = TP_ADMITTED_BY_MODEL[QWEN38_FLASH_NEXT.key]

# U2 (GDN): the fused GDN programs compiled for each width's head geometry (gdn_geometry: 12 / 24 / 48 value heads per
# device): the decode step, the 32-row wrap (gdn_pre_rows / gdn_post_rows around the public recurrence) and the
# verify-rows fold, proven against the tt/ oracle (and the wrap against its chain: bitwise but for the log decay g,
# whose softplus tt-metal has since rewritten) at TP1 / TP2 on the simulators and the p150s; TP4 bitwise unchanged
# (notes: 2026-11-18 - q38fn fused gdn). The step's lanes form (the plain batched lanes, rows = B) serves at every width
# since M4 W14a (proof: tests/test_gdn_lanes_device.py at TP2 / TP1); the fold's lanes form is capped per TP
# (gdn_rows_scan.MAX_LANES_BY_TP) and serves only the TP4 MTP lanes.
TP_ADMITTED["gdn_step"] = frozenset({1, 2, 4})
TP_ADMITTED["gdn_rows_wrap"] = frozenset({1, 2, 4})
TP_ADMITTED["gdn_rows_scan"] = frozenset({1, 2, 4})
# W26 (fused slab prep): the full prefill-slab GDN body (gdn_pre_rows over the slab's tile rows with the chain's softplus
# and token-major gates, the chunk prims as the composite dispatches them, gdn_post_rows), bitwise against the composed
# slab body at TP2 / TP1 on the p150s (tests/test_gdn_slab_rows_device.py; notes: 2026-11-23 - q38fn fused slab prep).
# TP4 is not re-validated: its slabs keep the chain.
TP_ADMITTED["gdn_slab_rows"] = frozenset({1, 2})
# T4 (fused prefill plan): the row-group GDN body (projections and collectives over the row group, gdn_pre_rows / the
# chunk prims / gdn_post_rows per pass at row offsets), bitwise against the per-pass schedule at TP2
# (tests/test_gdn_body_device.py; notes: 2026-11-25 - q38fn gdn fused). Row groups run at TP2 only.
TP_ADMITTED["gdn_body"] = frozenset({2})
# T7 (CCL overlap): the row-group GR read's block-rows all-gather inside lowrank_gate (fused/line_gather: two transport
# cores send over the fabric while the program computes), bitwise the consumer's ttnn.all_gather (tiles copied
# unchanged) at TP2 (tests/test_gr_rows_device.py; notes: 2026-11-26 - q38fn t7 ccl overlap). TP2 only: the transport
# is a two-device line.
TP_ADMITTED["line_gather"] = frozenset({2})
# AG1 (decode CCL fold, D8's build-out): every decode / verify / draft / lanes mixer's hidden all-gather of the block a
# fused GR read just produced, filled inside that read's pipelined low_rank_gate (fused/gr_read gather_into /
# take_gathered; the line_gather transport on two cores), bitwise the consumer's ttnn.all_gather (tiles copied
# unchanged, padding rows included) at TP2 (tests/test_gr_gather_device.py; notes: 2026-12-14 - q38fn ag1 fused gather).
TP_ADMITTED["gr_gather"] = frozenset({2})

# ---- U3 (QSA): the qsa_block / qsa_rows programs at the TP2 / TP1 geometry (fused/qsa_block: 12 / 24 local heads,
# 1 / 2 local K/V heads, 2 / 4 index heads). Proof: tests/test_qsa_block_device.py (each program bitwise against its
# composed chain at that TP, simulator and hardware) and tests/test_qsa_fused_tp.py (the module's fused decode, 32/128-row
# chunks and slabs bitwise against the composed module on the real checkpoint, hardware). Not admitted: the widened
# fp32 partial and the score merge at TP1 (no collective to feed, nothing to merge), qsa_rows_post_attention (the MTP
# verify body's, TP4 only until D40 B, below). qsa_rows at TP1/TP2 is proven for its chunk programs (the score merge on 32/128 rows at TP2,
# the selection rows at both); the module serves the TP2 score merge and keeps the chain's selection where the program
# measured no faster (ttnn/qsa.py ROWS_*_FUSED_ROWS); its verify program (main_tail_rows) refuses at TP1 (and at TP2 until D40 B).
TP_ADMITTED.update(
    {
        "qsa_index_tail": frozenset({1, 2, 4}),
        "qsa_main_tail": frozenset({1, 2, 4}),
        "qsa_post_attention": frozenset({1, 2, 4}),
        "qsa_widen_partial": frozenset({2, 4}),
        "qsa_selection_row": frozenset({1, 2, 4}),
        "qsa_score_merge": frozenset({2, 4}),
        "qsa_rows": frozenset({1, 2, 4}),
    }
)
# D40 B: program 5 (the verify tile's post-attention, 96 cores at TP2) with the TP2 main_tail_rows (flat / paged KV
# stage). Proof: tests/test_qsa_rows_main_tail_device.py (bitwise against the composed chains, simulator x2, hardware).
TP_ADMITTED["qsa_rows_post_attention"] = frozenset({2, 4})
# D40 C: program 6, the verify tile's index tail (query tail + the pooled compressed-index write, flat / paged). Proof:
# tests/test_qsa_rows_index_tail_device.py (bitwise against the chain, simulator x2, hardware); TP2 only (the other
# widths' head layouts are the decode index_tail's, not proven here).
TP_ADMITTED["qsa_rows_index_tail"] = frozenset({2})

# ---- U4 (dense): GR, PLE, MoE dense, sampling tails; proofs in the lab note "2026-11-18 - q38fn fused dense" ----
# Each entry below: a device proof at that width against the composed chain (bitwise unless noted) on the 1- / 2-chip
# sim and on hardware (tests/test_*_tp_device.py), and TP4's compile-time values unchanged (4-chip sim golden).
# router_tail: TP-free (the replicated router logits); rows 1 / 5 / 32.
TP_ADMITTED["router_tail"] = frozenset({1, 2, 4})
# gr_read: TP-parametrized (local hidden 2560/TP, 5 x HIDDEN_TILES/5 gate cores, 1/2560 RMS scaler); off TP4 it follows
# the current chain's exact fp32 partial reloads and device sum. TP1: two normalize producers, no collectives.
TP_ADMITTED["gr_read"] = frozenset({1, 2, 4})
# gr_write: local hidden 2560/TP; rows 1 / 5 / 32.
TP_ADMITTED["gr_write"] = frozenset({1, 2, 4})
# host_routed_pack (W32): the host-routed MoE readback row (hidden bits + scores + indices + pad) as the chain's
# untilize and one data-movement program, bitwise against the chain (tests/test_host_routed_pack_device.py: rows
# 1/2/5/32, the model's width-sharded L1 hidden and DRAM, denormals / signed zeros / inf / NaN) on the 1- / 2- / 4-chip
# simulators (TP-free: the replicated gathered hidden).
TP_ADMITTED["host_routed_pack"] = frozenset({1, 2, 4})
# gr_slab: the prefill slab read's norm and gate stretches (W26), bitwise vs the slab chain at TP2 / TP1
# (tests/test_gr_slab_device.py; notes: 2026-11-23 - q38fn fused slab prep). TP4 keeps the chain (not validated).
TP_ADMITTED["gr_slab"] = frozenset({1, 2})
# gr_rows: the row-group GR read and write as three programs around the two all_gathers (T3), bitwise vs the
# row-group chain (tests/test_gr_rows_device.py; notes: 2026-11-25 - q38fn gr fused). Row groups run at TP2 only.
TP_ADMITTED["gr_rows"] = frozenset({2})
# ple_slab: the PLE layer's prefill-slab injection on the branch-major slab (W33), bitwise vs the per-128-row-block chain
# at TP2 / TP1 (tests/test_ple_slab_device.py; notes: 2026-11-24 - q38fn prefill fuse). TP4 keeps the chain.
TP_ADMITTED["ple_slab"] = frozenset({1, 2})
# qsa_slab: the prefill slab's QSA keep / fill, sparse-row expansion, paged translation and block masks from the slab
# position (W33), bitwise vs the chain at TP2 / TP1 (tests/test_qsa_slab_device.py). TP4 keeps the chain.
TP_ADMITTED["qsa_slab"] = frozenset({1, 2})
# qsa_slab_score: the TP2 slab score block's pair sum and mask add from the indexer's per-tile outputs, both head pairs
# scored on each device off the all-gathered index query (W39), bitwise vs the chain (tests/test_qsa_slab_device.py;
# notes: 2026-11-24 - q38fn prefill host). TP1 has no pair to sum; TP4 keeps the chain.
TP_ADMITTED["qsa_slab_score"] = frozenset({2})
# qsa_score_block: the TP2 slab score block (both head pairs, pair add, block mask) as one program over a query group
# and a band of the index cache (T5 / P10a), bitwise vs the W39 form (tests/test_qsa_score_topk_device.py; notes:
# 2026-11-25 - q38fn qsa topk). TP1 / TP4 keep their chains.
TP_ADMITTED["qsa_score_block"] = frozenset({2})
# qsa_prefill_gate: the TP2 prefill slab's QSA output gate (sigmoid x attention from the qg rows) as one program (T9),
# bitwise vs the chain (tests/test_qsa_prefill_device.py; notes: 2026-11-26 - q38fn t9 qsa glue). TP2 only (one local
# K/V head; TP1 / TP4 keep their chains).
TP_ADMITTED["qsa_prefill_gate"] = frozenset({2})
# qsa_prefill_qk_tail: the TP2 prefill slab's query / key tails to the sparse query and the packed [v | k] slab (T9);
# its kernels take the TP2 geometry (12 local query heads, one K/V head).
TP_ADMITTED["qsa_prefill_qk_tail"] = frozenset({2})
# qsa_prefill_row_group: a row group's QSA projections / collectives over the group, the fused tails per pass (T9).
TP_ADMITTED["qsa_prefill_row_group"] = frozenset({2})
# shared_expert / moe_post / moe_dense: the MoE layer (moe.py's call shapes, also gated by FUSED_MOE_TP_SIZES), resident
# and host-routed, rows 1 / 32: 2 / 4 shared-expert tiles per storage core; moe_post's owner rows are the group-call
# union; moe_dense's down linear over K = the local intermediate.
TP_ADMITTED["shared_expert"] = frozenset({1, 2, 4})
TP_ADMITTED["moe_post"] = frozenset({1, 2, 4})
TP_ADMITTED["moe_dense"] = frozenset({1, 2, 4})
# moe_slab_reduce: the prefill slab's weighted reduce (W34), bitwise vs the slab chain at TP2 / TP1 (tests/
# test_moe_slab_reduce_device.py; notes: 2026-11-24 - q38fn moe rows). TP4 keeps the chain (not validated).
TP_ADMITTED["moe_slab_reduce"] = frozenset({1, 2})
# greedy_tail / candidate_row: LM-head and planted tied logits; token row and values bitwise, candidate ids the chain's
# up to ties (ttnn.topk does not order equal values); scan cores 40 x 4/TP, staging sized from the core's tiles.
TP_ADMITTED["greedy_tail"] = frozenset({1, 2, 4})
TP_ADMITTED["candidate_row"] = frozenset({1, 2, 4})
# sampler_tail: LANES = 32 x TP, bitwise the host reference and the composite.
TP_ADMITTED["sampler_tail"] = frozenset({1, 2, 4})
# D37 item 2: sampler_tail's greedy flag from the candidate row (owner tie-break of resolve.cpp over 32 x TP lanes),
# bitwise the greedy chain's id on canonical rows (tests/test_d37_greedy_from_row_device.py).
TP_ADMITTED["sampler_greedy_from_row"] = frozenset({1, 2, 4})
# HT2: the split verify head's greedy ids from its canonical candidate rows (greedy_tail rows_greedy: resolve.cpp's owner
# rule over the gathered lists' lane 0), bitwise the rows greedy chain (tests/test_ht2_head_greedy_from_rows_device.py).
TP_ADMITTED["mtp_head_greedy_from_rows"] = frozenset({1, 2, 4})
# HT3: the 1..4-row LM head as one program (lm_head_topk: the chunk linears' multi-core pipeline with running per-item
# maxima / top 32; greedy_tail's merges under GT_ID_TIES), bitwise the chunk linears and their scans
# (tests/test_ht3_fused_head_device.py, 16 random chunks in the served layout, bf8 / bf4, planted ties). TP4 not run.
TP_ADMITTED["lm_head_topk"] = frozenset({2})
# D37 item 1a: the MTP input mixer's fc on the TP2 DRAM-sharded program (TP_DECODE_PROGRAMS (2560, 1280, 8)), bitwise
# the interleaved linear (tests/test_mtp_input_fast_device.py); TP1 / TP4 keep the interleaved linears.
TP_ADMITTED["mtp_mixer_ds"] = frozenset({2})
# D45: the MTP input mixer as fused programs (fused/mtp_mixer: P1, one staging all-gather, P2), bitwise the chain in the
# 1-row and 32-row forms (tests/test_mtp_mixer_fused_device.py, tests/test_mtp_input_fast_device.py); TP2's layout only.
TP_ADMITTED["mtp_mixer"] = frozenset({2})
TP_ADMITTED["mtp_mixer_fast"] = frozenset({2})  # D45's fast mode (ULP; opt-in)
# MT1: P2's packed rows form (<= 8 live token rows: the four branches' rows in one tile, the hidden fc at M = 1),
# bitwise the unpacked P2 on the live rows, padding rows zero (tests/test_mtp_mixer_fused_device.py); needs mtp_mixer.
TP_ADMITTED["mtp_mixer_packed"] = frozenset({2})
# D37 item 7a: the split tail reads the head's RoPE rows / QSA verify inputs (ttnn.copy into pre-capture buffers): no
# kernel, TP-free (replicated position inputs); the tail's inputs are the head's bytes at the same P.
TP_ADMITTED["mtp_tail_reuse_inputs"] = frozenset({1, 2, 4})
# D37 item 3a: the greedy_tail scans' segmented reads of the LM head's column chunks (8 / 16 / 32 at TP4 / TP2 / TP1; any
# count of tile-aligned chunks): the concat's values and global ids (tests/test_d37_logit_chunks_device.py).
TP_ADMITTED["mtp_lm_head_chunks"] = frozenset({1, 2, 4})
# D37 item 8: sampler_tail's sorted_rows form (a TP-way merge of the canonical shard lists), bitwise the selection at any
# TP (tests/test_d37_sampler_merge_device.py).
TP_ADMITTED["mtp_sampler_merge"] = frozenset({1, 2, 4})
# D37 item 7b: the alignment head on the selected row(s); every op is row-independent (per-row norms, one-tile DS
# matmuls, per-row scans), so row a's results are the R-row forms' row a (tests/test_d37_tail_row_a_device.py).
TP_ADMITTED["mtp_tail_row_a"] = frozenset({1, 2, 4})
# D37 item 4 (post half): the MTP final mixer's RMS post with use_2d_core_grid, bitwise the default grid (D19's argument
# for the input mixer's posts; tests/test_d37_tail_row_a_device.py).
TP_ADMITTED["mtp_final_post_2d"] = frozenset({1, 2, 4})
# D44: the MTP draft pass's position inputs (every lane and row) as one data-movement program, bitwise the per-row
# chain (tests/test_d44_draft_derive_device.py); TP2 only: the draft takes it where its QSA layer runs the fused rows
# main tail at one row (TP1 keeps the op-chain KV write, which reads the staging inputs the program leaves out).
TP_ADMITTED["mtp_draft_derive"] = frozenset({2})
# DQ1: the verify pass's position inputs (every lane) as the same program's verify form, bitwise the per-lane chain
# (tests/test_dq1_verify_derive_device.py); TP2 only, as D44: the fused rows main tail's form (no staging inputs).
TP_ADMITTED["mtp_verify_derive"] = frozenset({2})
# ple: local hidden 2560/TP (PLE_BRANCH_TILES conv geometry), body and injected forms over 4 positions, conv state rows.
TP_ADMITTED["ple"] = frozenset({1, 2, 4})
# position_derive: TP-free (replicated position rows).
TP_ADMITTED["position_derive"] = frozenset({1, 2, 4})
# gr_recip_last: the COMPONENT-class GR read front (as at TP4) on gr_fold's line transports over TP2's two-device line
# (each device's one neighbour; the transport scratch CBs placed first for the 40-tile branches): the gathered stats
# bitwise the chain's stats + all_gather, the gathered partials one set of pages on every device, the block input
# against the oracle as gr_read's, trace replay bitwise (tests/test_gr_recip_last_tp_device.py, 2-chip sim and
# hardware); TP4's line program unchanged (4-chip sim golden). TP1 has no line (no collectives): gr_read serves.
TP_ADMITTED["gr_recip_last"] = frozenset({2, 4})
# ---- end U4 (dense) ----

# --- U6 (MTP) ---------------------------------------------------------------------------------------------------------
# mtp_accept takes its lane count (32 x TP) from the candidate row's width: bitwise its host mirror at 32 / 64 / 128 lanes
# on the 1-chip and 4-chip simulators (tests/test_mtp_accept_device.py). The pass calls it directly (the device-decided
# sampled form, QWEN38_MTP_DEVICE_ACCEPT=1); this entry records the widths it serves.
TP_ADMITTED["mtp_accept"] = frozenset({1, 2, 4})
# --- end U6 (MTP) -----------------------------------------------------------------------------------------------------

# Second model: a kernel serves only where it is proven at its shapes (several grids are still built for the first
# model's tile counts); every other kernel is refused there and its composed chain serves; an explicit QWEN38_FUSED
# request for a refused one raises. Entries are added per kernel as each is re-parameterized and proven.
TP_ADMITTED_BY_MODEL[QWEN4_35B_A3B.key] = {
    # The kernels re-parameterized from the dims (head counts, tile counts, block divisors) and proven bitwise their
    # composed chains at the second model's shapes on the 2-chip simulator (TP2 only; the first model's geometry
    # is unchanged, pinned by tests/test_model_dims_static.py):
    # qsa_prefill: 8 local query heads (qk_cbs.h QK_LOCAL_HEADS), tests/test_qsa_prefill_device.py (gate, qk tail at
    # 16 / 32 sparse heads, rows 512 / 2048, and the row-group passes).
    "qsa_prefill_gate": frozenset({2}),
    "qsa_prefill_qk_tail": frozenset({2}),
    "qsa_prefill_row_group": frozenset({2}),
    # mtp_mixer: RECT_ROWS = local hidden tiles / matmul width (tests/test_mtp_mixer_fused_device.py, 1 and 32 rows,
    # and the fast mode's splits).
    "mtp_mixer": frozenset({2}),
    "mtp_mixer_fast": frozenset({2}),
    "mtp_mixer_packed": frozenset({2}),
    # ple: the lanes conv block from the local tiles (tests/test_ple_fused_tp_device.py, body, injected and lanes).
    "ple": frozenset({2}),
    # Q3b (prefill): the layer-major prefill's fused programs, each bitwise its composed chain at the second model's
    # shapes on the 2-chip simulator and the p150 pair (TP2; the admit plugin of validation/q4a3b-q3b runs each test
    # file at QWEN38_MODEL=qwen4-35b-a3b; notes: 2026-12-05 - q4a3b q3b prefill fused kernels).
    # moe_slab_reduce: the slab's weighted reduce over the top-8 slots (tests/test_moe_slab_reduce_device.py).
    "moe_slab_reduce": frozenset({2}),
    # gr_slab: the slab GR read / write glue at 32-tile branches (tests/test_gr_slab_device.py).
    "gr_slab": frozenset({2}),
    # gdn_slab_rows: the slab GDN body at 16 / 32 local heads (tests/test_gdn_pre_rows_device.py,
    # tests/test_gdn_slab_rows_device.py); gdn_body: the row-group GDN body (tests/test_gdn_body_device.py).
    "gdn_slab_rows": frozenset({2}),
    "gdn_body": frozenset({2}),
    # qsa_slab / qsa_slab_score: the slab QSA selection and score glue at 8 local query heads
    # (tests/test_qsa_slab_device.py, 16 cases sim and hardware); qsa_score_block: the score block top-k
    # (tests/test_qsa_score_topk_device.py, 8 cases hardware; the 2-chip simulator stops after the first case, bitwise,
    # at an SFPCONFIG mode it does not model).
    "qsa_slab": frozenset({2}),
    "qsa_slab_score": frozenset({2}),
    "qsa_score_block": frozenset({2}),
    # gr_rows (with its line_gather transport): the row-group GR write / read programs with the partial row derived from
    # the rank (320 wide: rank 256, the injection tile, a zero tile; norm_down N subblocks of 2), bitwise the chain at
    # 16384 / 8192 rows (attn and mlp; 8192 on the 2-chip simulator, 16384 / 8192 / 4096 on the p150 pair) and the
    # fused gather bitwise ttnn.all_gather (tests/test_gr_rows_device.py).
    "gr_rows": frozenset({2}),
    "line_gather": frozenset({2}),
    # gr_gather (AG1): the decode mixers' hidden all-gather inside the GR read's low_rank_gate (32 local tiles: 16 per
    # link), bitwise ttnn.all_gather (tests/test_gr_gather_device.py).
    "gr_gather": frozenset({2}),
    # ple_slab: the slab PLE gate / conv / inject at the 2048-wide embedding (tests/test_ple_slab_device.py, 6 cases on
    # the p150 pair; the 2-chip simulator's first case bitwise, the rest at ~15 min per step still running).
    "ple_slab": frozenset({2}),
    # Q4a (decode): the decode / verify programs, each bitwise its composed chain at the second model's shapes on the
    # 2-chip simulator and the p150 pair (TP2; the admit plugin of validation/q4a3b-q4a runs each test file at
    # QWEN38_MODEL=qwen4-35b-a3b; notes: 2026-12-06 - q4a3b q4a decode fused kernels).
    # router_tail: 256 experts, top 8 (tests/test_router_tail_device.py, rows 1 / 5 / 32).
    "router_tail": frozenset({2}),
    # shared_expert / moe_post / moe_dense: the MoE layer on the serving backend (all-resident), each cumulative case
    # bitwise the composed layer per device, eager and traced, rows 1 / 5 / 32 (tests/test_moe_fused_model_device.py;
    # hardware: the 2-chip simulator's composed chain is not reproducible at rows 5, nor its fused shared expert at 32).
    "shared_expert": frozenset({2}),
    "moe_post": frozenset({2}),
    "moe_dense": frozenset({2}),
    # The decode QSA programs at 8 local query heads (tests/test_qsa_block_device.py, test_qsa_rows_main_tail_device.py,
    # test_qsa_rows_index_tail_device.py, and the module's fused decode on the checkpoint, tests/test_qsa_fused_tp.py).
    "qsa_index_tail": frozenset({2}),
    "qsa_main_tail": frozenset({2}),
    "qsa_post_attention": frozenset({2}),
    "qsa_widen_partial": frozenset({2}),
    "qsa_selection_row": frozenset({2}),
    "qsa_score_merge": frozenset({2}),
    "qsa_rows": frozenset({2}),
    "qsa_rows_post_attention": frozenset({2}),
    "qsa_rows_index_tail": frozenset({2}),
    # The head: greedy_tail / candidate_row (tests/test_greedy_tail_tp_device.py, test_candidate_rows_device.py),
    # position_derive (tests/test_position_derive_tp_device.py).
    "greedy_tail": frozenset({2}),
    "candidate_row": frozenset({2}),
    "position_derive": frozenset({2}),
    # Not here: gdn_rows_wrap. Its programs keep the source model's softplus for the log decay g while the chain's
    # ttnn.softplus has since been rewritten (~3e-5 relative; tests/test_gdn_rows_device.py holds g to a tolerance), so
    # it moves the 32-row chunked prefill and the verify rows off the chain: 1 of 24 greedy completions unchanged.
    # gr_read (the partial row rank + 2 tiles, DOWN_COLUMNS / LOW_RANK_CORES / GATE_COLUMNS from the rank and hidden;
    # tests/test_gr_fused_tp_device.py, attn and mlp) and gr_write (tests/test_gr_device.py). gr_recip_last is
    # COMPONENT: below, with the off-chain set.
    "gr_read": frozenset({2}),
    "gr_write": frozenset({2}),
    # The sampling tail and the MTP pass's bitwise programs and switches (tests/test_sampling_tails_device.py,
    # test_d37_greedy_from_row_device.py, test_d37_sampler_merge_device.py, test_d37_logit_chunks_device.py,
    # test_d37_tail_row_a_device.py, test_d44_draft_derive_device.py, test_mtp_accept_device.py,
    # test_mtp_input_fast_device.py; mtp_tail_reuse_inputs is a copy of the head's inputs, no kernel). sampler_tail's
    # admission turns QWEN38_MTP_SAMPLED_DRAFTS' default on here (mtp_draft_sampling.sampled_drafts_from_env).
    "sampler_tail": frozenset({2}),
    "sampler_greedy_from_row": frozenset({2}),
    "mtp_head_greedy_from_rows": frozenset({2}),
    "mtp_sampler_merge": frozenset({2}),
    "mtp_lm_head_chunks": frozenset({2}),
    "mtp_tail_row_a": frozenset({2}),
    "mtp_final_post_2d": frozenset({2}),
    "mtp_tail_reuse_inputs": frozenset({2}),
    "mtp_draft_derive": frozenset({2}),
    "mtp_verify_derive": frozenset({2}),
    "mtp_accept": frozenset({2}),
    "mtp_mixer_ds": frozenset({2}),
    # Off the chain (served outputs change, as at the first model, where all three serve by default): the GDN decode
    # step and the verify-rows fold (COMPONENT: fp32 recurrent state) at 8 key / 16 value heads per device, each against
    # the CPU oracle arithmetic (tests/test_gdn_step_device.py rows 1-4, tests/test_gdn_rows_scan_device.py rows 1 / 5:
    # also bitwise the step run row by row) on the 2-chip simulator and the p150 pair; and the 32-row wrap (the source
    # model's softplus for g, see above; tests/test_gdn_rows_device.py, g to a tolerance, the rest bitwise), which the
    # fold composes. End to end against P1's oracle by teacher forcing on the 35 items, greedy against the bitwise set
    # (lab note "2026-12-06 - q4a3b q4a decode fused kernels").
    "gdn_step": frozenset({2}),
    "gdn_rows_scan": frozenset({2}),
    "gdn_rows_wrap": frozenset({2}),
    # gr_recip_last (COMPONENT): TP2's split GR front, its widths from gr_read's (SPLIT_WIDTH = DOWN_COLUMNS, 5 x 2
    # workers a branch; WRITE_CORES 4 x 8, one per local hidden column), against the oracle as at the first model
    # (tests/test_gr_recip_last_tp_device.py, attn and mlp, 2-chip simulator and the p150 pair).
    "gr_recip_last": frozenset({2}),
}

TP_ADMITTED = TP_ADMITTED_BY_MODEL[ACTIVE_MANIFEST.key]
# A kernel the table does not name: the first model's TP4 (every kernel was written for and validated on its 1x4
# layout); nothing for any other model.
UNLISTED_ADMITTED = TP4_ONLY if ACTIVE_MANIFEST.reference_dims else frozenset()


def tp_admitted(name: str) -> frozenset[int]:
    """The TP widths ``name`` serves at for the active model (first model: TP4 only unless ``TP_ADMITTED`` names
    more; other models: only what their table names)."""

    return TP_ADMITTED.get(name, UNLISTED_ADMITTED)


@dataclass(frozen=True)
class GateSpec:
    """How the component gate feeds a kernel captured real inputs.

    ``inputs`` returns the keyword arguments both callables take (one tile row per position); ``output`` returns the
    result as a host tensor ``[rows, ...]``; ``reference`` returns the oracle's value of the same quantity, or None.
    """

    inputs: Callable[[Any, Mapping[str, Any], tuple[int, ...], int], dict[str, Any]]
    output: Callable[[Any], Any]
    reference: Callable[[Mapping[str, Any], tuple[int, ...], int], Any] | None = None
    layers: tuple[int, ...] = (0,)
    topk: int | None = None


@dataclass(frozen=True)
class FusedKernel:
    name: str
    replaces: str
    tolerance: str
    fused: Callable[..., Any]
    composed: Callable[..., Any]
    gate: GateSpec | None = None
    # Required for a COMPONENT-class kernel in DEFAULT_ON; BITWISE defaults need none.
    component_proof: str | None = None
    # Input contract over the call's arguments: ``resolve_admitted`` runs the fused program only when it holds and the
    # composed chain otherwise. None: the fused callable serves every call.
    admits: Callable[..., bool] | None = None

    @property
    def default_on(self) -> bool:
        return self.name in DEFAULT_ON

    def __post_init__(self) -> None:
        if not _NAME.match(self.name) or self.name == ALL:
            raise ValueError(f"fused kernel name must match {_NAME.pattern} and not be {ALL!r}, got {self.name!r}")
        if self.tolerance not in TOLERANCE_CLASSES:
            raise ValueError(
                f"fused kernel {self.name}: tolerance must be one of {TOLERANCE_CLASSES}, got {self.tolerance!r}"
            )


_REGISTRY: dict[str, FusedKernel] = {}


def register(kernel: FusedKernel) -> FusedKernel:
    if kernel.name in _REGISTRY:
        raise ValueError(f"fused kernel {kernel.name!r} is registered twice")
    _REGISTRY[kernel.name] = kernel
    return kernel


def kernels() -> dict[str, FusedKernel]:
    return dict(_REGISTRY)


def kernel(name: str) -> FusedKernel:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"no fused kernel {name!r}; registered: {sorted(_REGISTRY)}") from None


def _names(environ: Mapping[str, str], variable: str) -> frozenset[str]:
    tokens = [t.strip() for t in environ.get(variable, "").split(",") if t.strip()]
    if ALL in tokens:
        return frozenset(_REGISTRY)
    unknown = sorted(set(tokens) - set(_REGISTRY))
    if unknown:
        raise ValueError(f"{variable} names unregistered fused kernels {unknown}; registered: {sorted(_REGISTRY)}")
    return frozenset(tokens)


def default_names() -> frozenset[str]:
    """``DEFAULT_ON``, every name of which must be registered and BITWISE, or COMPONENT with its component-gate proof."""

    unknown = sorted(DEFAULT_ON - set(_REGISTRY))
    if unknown:
        raise ValueError(f"DEFAULT_ON names unregistered fused kernels {unknown}; registered: {sorted(_REGISTRY)}")
    unproven = sorted(
        name
        for name in DEFAULT_ON
        if _REGISTRY[name].tolerance != BITWISE
        and not (_REGISTRY[name].tolerance == COMPONENT and _REGISTRY[name].component_proof)
    )
    if unproven:
        raise ValueError(f"DEFAULT_ON kernels {unproven} are neither BITWISE nor COMPONENT with a component-gate proof")
    return DEFAULT_ON


def enabled_names(environ: Mapping[str, str] = os.environ, *, tp: int | None = None) -> frozenset[str]:
    """The kernels that run: ``DEFAULT_ON`` plus ``QWEN38_FUSED``, less ``QWEN38_FUSED_OFF``, less every kernel not
    admitted at the process's TP width (``tp``: default ``QWEN38_TP``; see ``TP_ADMITTED``)."""

    tp = tp_size_from_env(environ) if tp is None else tp
    off = _names(environ, OFF_ENV)
    requested = _names(environ, ENV) - off
    refused = sorted(name for name in requested if tp not in tp_admitted(name))
    if refused:
        raise ValueError(
            f"{ENV} requests fused kernels {refused}, which are not admitted at TP{tp} (TP_ADMITTED); "
            "their composed chains serve there"
        )
    return frozenset(name for name in (default_names() | requested) - off if tp in tp_admitted(name))


def enabled(name: str, environ: Mapping[str, str] = os.environ) -> bool:
    kernel(name)
    return name in enabled_names(environ)


def resolve(name: str, environ: Mapping[str, str] = os.environ) -> Callable[..., Any]:
    """The kernel's fused callable when it runs (see ``enabled_names``), else its composed chain."""

    entry = kernel(name)
    return entry.fused if name in enabled_names(environ) else entry.composed


class AdmittedStep:
    """Per-call dispatch: the fused program when ``kernel.admits`` holds, the composed chain otherwise.

    A traced capture keeps whichever branch its real tensors took."""

    def __init__(self, entry: FusedKernel) -> None:
        if entry.admits is None:
            raise ValueError(f"fused kernel {entry.name!r} has no admission predicate")
        self.kernel = entry
        self.fused = entry.fused
        self.composed = entry.composed
        self.admits = entry.admits

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self.admits(*args, **kwargs):
            return self.fused(*args, **kwargs)
        return self.composed(*args, **kwargs)


def resolve_admitted(name: str, environ: Mapping[str, str] = os.environ) -> Callable[..., Any]:
    """``resolve`` with the kernel's admission: an ``AdmittedStep`` when the kernel runs and declares ``admits``."""

    entry = kernel(name)
    if name not in enabled_names(environ):
        return entry.composed
    if entry.admits is None:
        return entry.fused
    return AdmittedStep(entry)
