// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// CB indices of the nc95 fused residual-stream program (tt/fused/resid/__init__.py cb_table mirrors them). "copy" CBs
// are unpacked to DST as exact fp32 (copy_tile only).
#pragma once

#include <cstdint>

namespace resid {
constexpr uint32_t cb_s = 0;     // fp32 [3K] copy: the streams' tiles of this core (stream-major)
constexpr uint32_t cb_y = 1;     // fp32|bf16 [K] copy: the written block output
constexpr uint32_t cb_nw = 2;    // fp32 [R*K] copy: norm weights (rows replicated), read-major
constexpr uint32_t cb_one = 3;   // fp32 [1]: 1.0 (broadcast operand)
constexpr uint32_t cb_gat = 4;   // fp32 [R*G] copy: every core's partial sum of squares (face 0 of slot j%4 of tile j/4)
constexpr uint32_t cb_sn = 5;    // fp32 [3K] copy: the new streams (a write)
constexpr uint32_t cb_mix = 6;   // fp32 [R*K] copy: bf16-rounded stream mix per read
constexpr uint32_t cb_sq = 7;    // fp32 [K] copy: squares of one read's mix
constexpr uint32_t cb_part = 8;  // fp32 [R]: this core's partial row sums (column 0)
constexpr uint32_t cb_rh = 9;    // fp32 [1]: rsqrt statistic (column 0) hi
constexpr uint32_t cb_rl = 10;   // fp32 [1]: lo
constexpr uint32_t cb_rsf = 11;  // fp32 [1] copy: rsqrt statistic broadcast over the columns
constexpr uint32_t cb_out = 12;  // bf16 [R*K]: normed reads
constexpr uint32_t cb_z = 13;    // fp32 [K] copy: the replicated term added to every y part (N18 MoE routed fold)
constexpr uint32_t max_reads = 2;
constexpr uint32_t fp32_tile_bytes = 4096, bf16_tile_bytes = 2048, face_bytes_fp32 = 1024;
}  // namespace resid
