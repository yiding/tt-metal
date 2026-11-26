// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_prefill qk_tail: CB indices and item geometry shared by the norm program (N) and the rope program (R)
// (must match qsa_prefill/__init__.py).
//
// N's items per row tile r (``kinds`` of them, r-major): j < 12 query head j (rms_norm with q_norm), j == 12 the key
// (rms_norm with k_norm), j == 13 the value (untilize only), j >= 14 a zero head 12 + j - 14 of the sparse query.
// R's items per row tile: j < 12 query head j, j == 12 the key (RoPE on the two normalized tiles N kept).

#pragma once

#include <cstdint>

namespace qk_tail {
constexpr uint32_t local_heads = 12, key_item = 12, value_item = 13, pad_first = 14;
constexpr uint32_t head_tiles = 8, rope_tiles = 2, pass_tiles = head_tiles - rope_tiles, tile_bytes = 2048;
constexpr uint32_t head_row_bytes = 512, rope_row_bytes = rope_tiles * 64, pass_row_bytes = pass_tiles * 64;
constexpr uint32_t query_row_bytes = 2 * head_row_bytes;

// N
constexpr uint32_t cb_x = 0, cb_scaler = 1, cb_eps = 2, cb_q_gamma = 3, cb_xmm2 = 4, cb_ex2 = 5, cb_ex2pe = 6,
                   cb_fusion = 7, cb_k_gamma = 9, cb_n = 16, cb_head = 17, cb_pass_rows = 18, cb_value_rows = 19,
                   cb_zero = 20;
// R
constexpr uint32_t cb_in = 0, cb_rot = 1, cb_cos = 2, cb_sin = 3, cb_scalar = 4, cb_rot_neg = 5, cb_xcos = 6,
                   cb_rsin = 7, cb_out = 16, cb_rope_rows = 18;
}  // namespace qk_tail
