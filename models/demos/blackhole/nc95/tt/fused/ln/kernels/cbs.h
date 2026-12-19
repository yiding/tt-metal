// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// CB indices of the nc95 fused LayerNorm (tt/fused/ln/__init__.py mirrors them). "copy" CBs are unpacked to DST as
// exact fp32 (copy_tile only).
#pragma once

#include <cstdint>

namespace ln {
constexpr uint32_t cb_x = 0;     // [K] input tiles of this core (fp32 copy or bf16)
constexpr uint32_t cb_nw = 2;    // fp32 [2K] copy: weight then bias (rows replicated)
constexpr uint32_t cb_one = 3;   // fp32 [1]: 1.0 (broadcast operand)
constexpr uint32_t cb_gat = 4;   // fp32 [2G] copy: every core's partial sums (x, then x^2)
constexpr uint32_t cb_mix = 6;   // fp32 [K] copy: x as fp32
constexpr uint32_t cb_sq = 7;    // fp32 [K] copy: x^2
constexpr uint32_t cb_part = 8;  // fp32 [2]: this core's partial row sums (column 0): x, x^2
constexpr uint32_t cb_rh = 9;    // fp32 [1]: a column-0 statistic, hi
constexpr uint32_t cb_rl = 10;   // fp32 [1]: lo
constexpr uint32_t cb_rsf = 11;  // fp32 [1] copy: rsqrt(var + eps) broadcast over the columns
constexpr uint32_t cb_out = 12;  // bf16 [K]: the normed output
constexpr uint32_t cb_s1 = 13;   // fp32 [1] copy: the summed x statistic (column 0)
constexpr uint32_t cb_mub = 14;  // fp32 [1] copy: the mean broadcast over the columns
constexpr uint32_t cb_r = 15;    // fp32 [1] copy: rsqrt(var + eps) (column 0)
constexpr uint32_t cb_mu = 16;   // fp32 [1] copy: the mean (column 0)
constexpr uint32_t fp32_tile_bytes = 4096, bf16_tile_bytes = 2048, face_bytes_fp32 = 1024;
}  // namespace ln
