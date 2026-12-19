// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// CB indices of the nc95 fused MoE router tail (tt/fused/moe_route/__init__.py mirrors them).
#pragma once

#include <cstdint>

namespace mroute {
constexpr uint32_t cb_lg = 0;     // fp32 [ET] copy: router logits
constexpr uint32_t cb_bias = 1;   // fp32 [ET] copy: router bias (rows replicated)
constexpr uint32_t cb_sc = 2;     // fp32 [ET] copy: sigmoid scores
constexpr uint32_t cb_keys = 3;   // fp32 [ET]: scores + bias (to the writer's top-k)
constexpr uint32_t cb_mask = 4;   // fp32 [1] copy: the 10th key of row t on every column of row t (from the writer)
constexpr uint32_t cb_w = 5;      // fp32 [ET]: routing weights (to the writer)
constexpr uint32_t cb_one = 6;    // fp32 [1]: 1.0
constexpr uint32_t cb_rh = 7;     // fp32 [1]: 1 / sum (column 0) hi
constexpr uint32_t cb_rl = 8;     // fp32 [1]: lo
constexpr uint32_t cb_rsf = 9;    // fp32 [1] copy: 1 / sum broadcast over the columns
constexpr uint32_t cb_ids = 10;   // raw [1] (writer scratch): local expert id per slot, uint16
constexpr uint32_t cb_ws = 11;    // fp32 [ST] (writer scratch): slot weights, column 0
constexpr uint32_t cb_off = 12;   // raw [1] (writer scratch): this card's first expert id (uint32 word 0)
constexpr uint32_t cb_keys2 = 13;  // fp32 [ET] copy: the compute's own keys
constexpr uint32_t cb_wu = 14;    // fp32 [ET] copy: scores * mask
constexpr uint32_t cb_keys3 = 15;  // fp32 [ET]: the keys for the reader's half of the top-k scan (N18 split)
constexpr uint32_t cb_rtop = 16;   // raw [1]: the reader's per-row top-k keys (T*KK words) then ids (T*KK words)
constexpr uint32_t fp32_tile_bytes = 4096;
}  // namespace mroute
