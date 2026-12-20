// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Element-wise SFPU ops over a tile's first R rows only (copied from q38fn ttnn/fused/kernels/gdn_lane_rows.h, minus
// the model-specific softplus): each element's arithmetic is the whole-tile op's; padding rows keep their input values.
// On Blackhole one SFPU iteration covers four tile rows' even or odd columns of a face, so rows [0, R) take
// 2 * ceil(R / 4) iterations of faces 0 and 1 (VectorMode::R) while R <= 16; wider tiles run whole.
#pragma once

#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

namespace gdp_rows {

template <uint32_t R>
constexpr int iterations = R <= 16 ? 2 * ((R + 3) / 4) : 8;
template <uint32_t R>
constexpr ckernel::VectorMode mode = R <= 16 ? ckernel::VectorMode::R : ckernel::VectorMode::RC;

template <uint32_t R>
ALWI void silu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, iterations<R>), idst, mode<R>));
}

template <uint32_t R>
ALWI void add(uint32_t idst0, uint32_t idst1, uint32_t odst) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sfpu_binary,
        (APPROX, ckernel::BinaryOp::ADD, iterations<R>, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default),
        idst0,
        idst1,
        odst,
        mode<R>)));
}

template <uint32_t R>
ALWI void sub(uint32_t idst0, uint32_t idst1, uint32_t odst) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sfpu_binary,
        (APPROX, ckernel::BinaryOp::SUB, iterations<R>, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default),
        idst0,
        idst1,
        odst,
        mode<R>)));
}

template <uint32_t R>
ALWI void mul(uint32_t idst0, uint32_t idst1, uint32_t odst) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sfpu_binary_mul,
        (APPROX, ckernel::BinaryOp::MUL, iterations<R>, DST_ACCUM_MODE),
        idst0,
        idst1,
        odst,
        mode<R>)));
}

// mul_unary_tile (binop_with_scalar MUL, the fp32 scalar's bits) over rows [0, R): N41 resid / ln live rows
template <uint32_t R>
ALWI void mul_scalar(uint32_t idst, uint32_t param_bits) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_binop_with_scalar,
        (APPROX, ckernel::MUL_UNARY, iterations<R>, DST_ACCUM_MODE),
        idst,
        mode<R>,
        param_bits));
}

}  // namespace gdp_rows
