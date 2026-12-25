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
// N40 multi-core form (mc_*.cpp): every core of the program holds these at one address
constexpr uint32_t cb_wall = 17;   // fp32 [ET] (merge core): every core's wu rows 0..T-1 at its global tile positions
constexpr uint32_t cb_lists = 18;  // raw [C] pages: core c's sorted local top-k (keys T*KK words, then ids T*KK words)
constexpr uint32_t cb_thr = 19;    // raw [1]: the k-th key of each row (fp32 bits, T words) from the merge core
constexpr uint32_t cb_g = 20;      // fp32 [1] (merge core): wu of the selected experts, row t column j = rank j of row t
constexpr uint32_t cb_gw = 21;     // fp32 [1] (merge core): their weights (wu * 1/sum * scale), same positions
// N38 ROUTE_REMAP (expert cache) build, writer scratch (single-core writer / multi-core merge core)
constexpr uint32_t cb_tab = 22;    // raw [1]: this card's table row, uint16 [512]
constexpr uint32_t cb_lat = 23;    // raw [LT] x 1 KB: rows 0..15 of each lat tile
constexpr uint32_t cb_rec = 24;    // raw [1]: the host record
constexpr uint32_t list_page_bytes = 2048;  // >= 16 rows x 10 x 2 words
constexpr uint32_t fp32_tile_bytes = 4096;
}  // namespace mroute
