// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 dsa_select: circular buffer indices (tt/fused/dsa_select/__init__.py allocates them with these indices).

#pragma once

#include <cstdint>

namespace dsa_select {
constexpr uint32_t cb_q = 0;        // index query, 4 heads x 4 dim tiles, bf16 (rows 0..R-1 live, the rest zero)
constexpr uint32_t cb_k = 1;        // index-key tiles [key tile][dim tile], bf16, double-buffered batches
constexpr uint32_t cb_w = 2;        // per-head weight tiles, fp32: tile h row r = w[r, h] in every column
constexpr uint32_t cb_raw = 3;      // q k^T per (key tile, head), fp32
constexpr uint32_t cb_s = 4;        // the head-summed score per key tile, fp32
constexpr uint32_t cb_meta_c = 5;   // reader -> compute mailbox
constexpr uint32_t cb_meta_w = 6;   // reader -> writer mailbox
constexpr uint32_t cb_scratch = 7;  // reader scratch (position / weight faces)
constexpr uint32_t cb_stage = 8;    // writer row staging (bf16 row-major)
constexpr uint32_t rows_max = 16;   // positions and weights are read from face 0 (tile rows 0..15)
constexpr uint32_t neg_inf_bf16 = 0xFF80u;
}  // namespace dsa_select
