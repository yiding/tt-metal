// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// CB indices of the prefill-rows form of the fused residual-stream program (N9; tt/fused/resid/__init__.py ROWS_CBS
// mirrors them). One core owns whole row tiles (all D columns: no cross-core statistic); "copy" CBs are unpacked to
// DST as exact fp32.
#pragma once

#include <cstdint>

namespace resid_rows {
constexpr uint32_t cb_s = 0;     // fp32 [2 NS KC] copy: stream tiles of one column chunk (stream-major)
constexpr uint32_t cb_y = 1;     // fp32|bf16 [2 YP KC] copy: the written block output (TP parts, part-major)
constexpr uint32_t cb_nw = 2;    // bf16 [R DT]: norm weights (rows replicated), resident for the whole program
constexpr uint32_t cb_one = 3;   // fp32 [1]: 1.0
constexpr uint32_t cb_sn = 4;    // fp32 [3 KC]: new streams -> writer
constexpr uint32_t cb_snc = 5;   // fp32 [3 KC] copy: new streams, compute's own copy (the reads' source)
constexpr uint32_t cb_mix = 6;   // bf16 [R DT]: the row tile's bf16 stream mixes (chunk-major, then read, then column)
constexpr uint32_t cb_sq = 7;    // fp32 [KC] copy: squares of one read's mix over a chunk
constexpr uint32_t cb_acc0 = 8;  // fp32 [2] copy: running sum of squares, read 0
constexpr uint32_t cb_rh = 9;    // fp32 [1]
constexpr uint32_t cb_rl = 10;   // fp32 [1]
constexpr uint32_t cb_rsf = 11;  // fp32 [1] copy: rsqrt statistic over the columns
constexpr uint32_t cb_out = 12;  // bf16 [2 KC]: normed read output -> writer
constexpr uint32_t cb_acc1 = 13; // fp32 [2] copy: running sum of squares, read 1
constexpr uint32_t fp32_tile_bytes = 4096, bf16_tile_bytes = 2048;
}  // namespace resid_rows
