// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// SFPU helpers of the fused residual-stream program: in-place bf16 round-to-nearest-even of an fp32 DST tile (the
// chain's fp32 -> bf16 typecast; the value stays fp32, exactly bf16-representable), and the in-order sum of gathered
// partial faces into face 0 of the accumulator tile.
#pragma once

#include "api/compute/common_globals.h"
#ifdef TRISC_MATH
#include "ckernel.h"
#include "ckernel_defs.h"
#include "sfpi.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "ckernel_sfpu_conversions.h"

namespace ckernel::sfpu {
template <int ITERATIONS = 8>
inline void resid_rne_bf16() {
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat a = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = float32_to_bf16_rne(a);
        sfpi::dst_reg++;
    }
}

// face 0 of the tile at the call's DST index += faces F0..F0+NF-1 of the tile SRC tiles further on (in order); one
// call (VectorMode::RC_custom), 8 sfpi rows per face, 32 per fp32 tile
template <int SRC, int F0, int NF>
inline void resid_face_acc() {
#pragma GCC unroll 8
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat a = sfpi::dst_reg[d];
#pragma GCC unroll 4
        for (int f = 0; f < NF; f++) {
            a = a + sfpi::dst_reg[SRC * 32 + (F0 + f) * 8 + d];
        }
        sfpi::dst_reg[d] = a;
    }
}
}  // namespace ckernel::sfpu
#endif

ALWI void resid_rne_init() { MATH(SFPU_UNARY_INIT(abs)); }

ALWI void resid_rne_tile(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, resid_rne_bf16, (8), idst, ckernel::VectorMode::RC));
}

// the rounding over rows [0, R) only (2 * ceil(R / 4) iterations of faces 0 and 1, gdp_rows.h's rule; N41 live rows):
// each element as resid_rne_tile, the other rows left as they are
template <uint32_t R>
ALWI void resid_rne_rows(uint32_t idst) {
    static_assert(R >= 1 && R <= 16, "row-limited SFPU covers faces 0 and 1 only");
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, resid_rne_bf16, (2 * ((R + 3) / 4)), idst, ckernel::VectorMode::R));
}

template <int SRC, int F0, int NF>
ALWI void resid_face_acc_tile(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, resid_face_acc, (SRC, F0, NF), idst, ckernel::VectorMode::RC_custom));
}
