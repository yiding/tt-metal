// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// fp32 = hi + lo split for FPU operands. A matmul keeps ~10 explicit mantissa bits of in0 and ~9 of in1 (HiFi4, fp32
// DST; tools/n5a_fpu_probe.py), so an fp32 operand loses ~2^-10 relative. hi = x with the low 14 mantissa bits
// cleared is exact in either operand; lo = x - hi is exact in fp32 and small (|lo| < 2^-9 |x|), so its own truncation
// costs ~2^-18 |x|. A product a*b then runs as a_hi*b_hi + a_lo*b_hi + a_hi*b_lo (matmul calls accumulating in DST
// keep ~21 bits), ~2^-18 relative instead of ~2^-10.
#pragma once

#include "api/compute/common_globals.h"
#ifdef TRISC_MATH
#include "ckernel.h"
#include "ckernel_defs.h"
#include "sfpi.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"

#ifndef GDP_SPLIT_MASK
#define GDP_SPLIT_MASK 0xFFFFC000u  // hi = 9 explicit mantissa bits: exact in both matmul operands
#endif

namespace ckernel::sfpu {
// tile at the call's dst index -> hi at +hi_off rows, lo at +lo_off rows (sfpi rows; 32 per fp32 tile); input kept
template <int ITERATIONS = 8>
inline void gdp_split_tf32(const uint32_t hi_off, const uint32_t lo_off) {
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat a = sfpi::dst_reg[0];
        sfpi::vInt bits = sfpi::as<sfpi::vInt>(a) & sfpi::vInt(static_cast<int>(GDP_SPLIT_MASK));
        sfpi::vFloat hi = sfpi::as<sfpi::vFloat>(bits);
        sfpi::dst_reg[hi_off] = hi;
        sfpi::dst_reg[lo_off] = a - hi;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

ALWI void gdp_split_tile_init() { MATH(SFPU_UNARY_INIT(abs)); }

// DST tile idst -> hi in DST tile hi_dst, lo in DST tile lo_dst (both > idst)
ALWI void gdp_split_tile(uint32_t idst, uint32_t hi_dst, uint32_t lo_dst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, gdp_split_tf32, (8), idst, ckernel::VectorMode::RC, (hi_dst - idst) * 32,
        (lo_dst - idst) * 32));
}
