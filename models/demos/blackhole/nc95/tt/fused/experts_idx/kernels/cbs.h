// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// CB indices of the nc95 indexed-experts program (tt/fused/experts_idx/__init__.py mirrors them).
#pragma once

#include <cstdint>

namespace xidx {
constexpr uint32_t cb_lat = 0;    // bf16 [LT]: the latent rows (rows 0..T-1 read; other rows unused)
constexpr uint32_t cb_w1 = 1;     // bfp4 [W1_SLOTS LT]: per slot its w1 column (k = 0..LT-1)
constexpr uint32_t cb_hs = 2;     // bf16 [2]: one slot's h tile (row t(s) used)
constexpr uint32_t cb_hc = 3;     // bf16 [CT]: compact h column (row s%32 of tile s/32 = slot s), writer-built
constexpr uint32_t cb_hr = 4;     // bf16 [CT]: relu^2 of the compact column (to the B cores)
constexpr uint32_t cb_h = 5;      // bf16 [KQ CT]: this B core's k quarter of the compact h (written by the A cores)
constexpr uint32_t cb_w2 = 6;     // bfp4 [W2_SLOTS KQ]: per slot its w2 column quarter
constexpr uint32_t cb_os = 7;     // fp32 [2]: one slot's partial o tile (row s%32 used)
constexpr uint32_t cb_p = 8;      // fp32 [KK] copy: P_j row t = slot t*KK + j's partial o (0 off this card)
constexpr uint32_t cb_w = 9;      // fp32 [KK] copy: W_j row t = ws[t*KK + j] on every column
constexpr uint32_t cb_part = 10;  // fp32 [1]: this core's weighted partial (to the owner)
constexpr uint32_t cb_rcv = 11;   // fp32 [Q-1] copy: the other quarters' partials (owner; written remotely)
constexpr uint32_t cb_out = 12;   // fp32 [1]: the output tile (owner)
constexpr uint32_t cb_ctl = 13;   // uint32 [1]: word 0 = valid slot count nv, words 1.. = the valid slots
constexpr uint32_t cb_meta = 14;  // raw [1]: the ids page (uint16 local expert per slot)
constexpr uint32_t cb_wsraw = 15; // fp32 [WST]: the slot weights [S, 1] tiles
constexpr uint32_t cb_zero = 16;  // raw 2 KB: zero bytes (the output padding rows' source, owner writer)
constexpr uint32_t bf16_tile_bytes = 2048, fp32_tile_bytes = 4096, bfp4_tile_bytes = 576;
constexpr uint32_t max_slots = 128;

// word / half-word index of (row, col 0) of a 32x32 tile's face column f
constexpr uint32_t row_elem(uint32_t r, uint32_t f) { return ((r >> 4) * 2 + f) * 256 + (r & 15) * 16; }
}  // namespace xidx
