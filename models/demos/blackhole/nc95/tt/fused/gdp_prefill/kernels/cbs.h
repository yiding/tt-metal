// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 GDP prefill glue (N7 #3): CB indices and shapes of the pre / post row programs
// (tt/fused/gdp_prefill/__init__.py allocates the CBs with these indices).
#pragma once

#include <cstdint>

namespace gdp_pre {
// pre: reader -> compute
constexpr uint32_t cb_p = 0;      // bf16 [22]: projection q|k|v column tiles of the unit (conv tap 3)
constexpr uint32_t cb_slot = 1;   // bf16 [66]: shifted conv inputs, slot j row r = x[t0 + r - 3 + j]
constexpr uint32_t cb_tap = 2;    // bf16 [88]: taps 0..3 per column tile (row 0)
constexpr uint32_t cb_db = 3;     // bf16 [2]: decay | beta logits (gate units only)
constexpr uint32_t cb_gc = 4;     // fp32 [2] copy: dt_bias, -A (gate units only)
// compute -> writer
constexpr uint32_t cb_y = 5;      // bf16 [22]: silu(conv), rounded to nearest even
constexpr uint32_t cb_gates = 6;  // fp32 [3]: log decay (tile 0), sigmoid(db tile 0..1) (tiles 1, 2)
// reader internal
constexpr uint32_t cb_prev = 7;   // bf16 [22]: the previous row tile (or the window at rows 29..31)
constexpr uint32_t cb_rscr = 8;   // bf16 [1]: window-out tile staging
// writer internal
constexpr uint32_t cb_wscr = 9;   // bf16 [30] + fp32 [6]: interleaved output tiles

constexpr uint32_t conv_tiles = 22, q_tiles = 4, k_tiles = 12, v_tiles = 6, dv_tiles = 2;
}  // namespace gdp_pre

namespace gdp_post {
// post: reader -> compute
constexpr uint32_t cb_o = 0;     // fp32 [2] copy: o rows 3t+2 of the unit's 32 tokens, dv 2 tiles
constexpr uint32_t cb_z = 1;     // bf16 [2]: z
constexpr uint32_t cb_w = 2;     // fp32 [2]: o_norm (row 0)
constexpr uint32_t cb_one = 3;   // fp32 [1]: 1.0
// compute internal
constexpr uint32_t cb_g = 4;     // fp32 [2] copy: o * silu(z)
constexpr uint32_t cb_wf = 5;    // fp32 [2] copy: o_norm broadcast over the rows
constexpr uint32_t cb_sqh = 6;   // fp32 [1]
constexpr uint32_t cb_sql = 7;   // fp32 [1]
constexpr uint32_t cb_rsf = 8;   // fp32 [1] copy
// compute -> writer
constexpr uint32_t cb_out = 9;   // bf16 [2]
// reader internal
constexpr uint32_t cb_ost = 10;  // fp32 [6]: the unit's o tiles (3 interleaved row tiles x 2)
constexpr uint32_t dv_tiles = 2;
}  // namespace gdp_post
