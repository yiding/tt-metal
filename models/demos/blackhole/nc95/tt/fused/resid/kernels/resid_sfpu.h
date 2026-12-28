// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// SFPU helper for relu2: in-place bf16 round-to-nearest-even of an fp32 DST tile (the
// chain's fp32 -> bf16 typecast; the value stays fp32, exactly bf16-representable).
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
}  // namespace ckernel::sfpu
#endif

ALWI void resid_rne_init() { MATH(SFPU_UNARY_INIT(abs)); }

ALWI void resid_rne_tile(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, resid_rne_bf16, (8), idst, ckernel::VectorMode::RC));
}
