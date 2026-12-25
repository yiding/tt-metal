// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// N17: a row-position-invariant fp32 SFPU row sum. The SFPU row reduce (sfpu_reduce REDUCE_ROW, ckernel_sfpu_reduce.h
// perform_reduce_row_face_pair) folds a row's 8-column partials in an order that depends on the row's 4-row group
// (rows 0-3, 4-7, 8-11, 12-15 are merged into one register with different pairings), so the same row data summed at
// tile row 1 and at tile row 5 can round differently. B=2 lanes put lane 1's rows at tile rows R..2R-1, which made lane
// 1's verify rows differ from the same rows at B=1 (nc95 N13 / N17 notes).
//
// row_sum<R, DY>(x): column 0 of rows 0..R-1 of DST tile x = the row sums, each in the order the reduce uses for tile
// rows 0..3. R <= 4: the plain reduce (bitwise unchanged). R > 4: per 4-row group g, rows 4g..4g+3 (faces 0-1) are moved
// to rows 0..3 of the scratch DST tile x + DY, reduced there, and moved back (all 16 columns of faces 0-1; column 0 is
// the sum, the other columns are unspecified, as with the plain reduce). Rows R..15 of x are left as they were.
// Rows >= 16 are not handled (R <= 16: decode / verify rows).
#pragma once

#include "api/compute/common_globals.h"
#include "api/compute/compute_kernel_api.h"

#ifdef TRISC_MATH
#include "ckernel.h"
#include "ckernel_defs.h"
#include "sfpi.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"

namespace ckernel::sfpu {
// sfpi DST rows: 32 per fp32 tile, 8 per face; within a face, 2 per 4-row group (even, odd columns)
template <int G, int DY, bool BACK>
inline void row_group_move() {
#pragma GCC unroll 2
    for (int f = 0; f < 2; f++) {
#pragma GCC unroll 2
        for (int e = 0; e < 2; e++) {
            if constexpr (BACK) {
                sfpi::vFloat v = sfpi::dst_reg[DY * 32 + f * 8 + e];
                sfpi::dst_reg[f * 8 + 2 * G + e] = v;
            } else {
                sfpi::vFloat v = sfpi::dst_reg[f * 8 + 2 * G + e];
                sfpi::dst_reg[DY * 32 + f * 8 + e] = v;
            }
        }
    }
}
}  // namespace ckernel::sfpu
#endif

namespace row_sum_ns {
template <int G, int DY, bool BACK>
ALWI void move(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, row_group_move, (G, DY, BACK), idst, ckernel::VectorMode::RC_custom));
}

template <int G, int NG, int DY>
ALWI void groups(uint32_t x) {
    if constexpr (G < NG) {
        move<G, DY, false>(x);
        sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(x + DY);
        move<G, DY, true>(x);
        groups<G + 1, NG, DY>(x);
    }
}
}  // namespace row_sum_ns

template <uint32_t R, int DY>
ALWI void row_sum(uint32_t x) {
    static_assert(R >= 1 && R <= 16 && DY > 0, "rows inside the top faces, scratch tile after x");
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    if constexpr (R <= 4) {
        sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(x);
    } else {
        row_sum_ns::groups<0, static_cast<int>((R + 3) / 4), DY>(x);
    }
}
