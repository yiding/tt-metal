// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_score_topk's circular buffers (ttnn/fused/qsa_score_topk/__init__.py allocates them with these indices).

#pragma once

#include <cstdint>

namespace qsa_score {
constexpr uint32_t cb_q = 0;           // the group's query tiles [qt][head 0..3][dim 0..3], bf16
constexpr uint32_t cb_k = 1;           // k batches [k][dim], bf16, double-buffered
constexpr uint32_t cb_w = 2;           // the gate expanded per head (2 tiles)
constexpr uint32_t cb_qk = 3;          // relu(q k^T) per (pair, k, head), bf16 (the indexer's cb_qk)
constexpr uint32_t cb_ab = 4;          // the pair scores per (pair, k), bf16 (the indexer's per-call outputs)
constexpr uint32_t cb_sum = 5;         // the pair add, bf16 (score_merge's cb_sum)
constexpr uint32_t cb_merged = 6;      // the masked scores of one (q tile, k batch), tile layout
constexpr uint32_t cb_mask_const = 7;  // the visible (zero) and hidden mask tiles
constexpr uint32_t cb_mask_part = 8;   // the partial mask tiles, in walk order
constexpr uint32_t cb_meta_compute = 9;
constexpr uint32_t cb_meta_writer = 10;
constexpr uint32_t cb_scratch = 11;  // the reader's position / bound words and page-table row
constexpr uint32_t cb_out = 16;      // one (q tile, k batch) of masked scores, row-major
}  // namespace qsa_score
