// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Element-wise SFPU ops over a tile's first R rows only (the GDN decode kernels' lane / verify rows; the other rows
// are tile padding that no output row reads).  Each element's arithmetic is the whole-tile op's, so the R rows are
// bitwise the whole-tile result; the padding rows keep their input values.  On Blackhole one SFPU iteration covers
// four tile rows' even or odd columns of a face, so rows [0, R) take 2 * ceil(R / 4) iterations of faces 0 and 1
// (VectorMode::R) while R <= 16; wider tiles run whole.  Requires the ops' usual inits.
#pragma once

#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/exp.h"
#include "source_softplus.h"

namespace gdn_rows {

template <uint32_t R>
constexpr int iterations = R <= 16 ? 2 * ((R + 3) / 4) : 8;
template <uint32_t R>
constexpr ckernel::VectorMode mode = R <= 16 ? ckernel::VectorMode::R : ckernel::VectorMode::RC;
static_assert(iterations<1> == 2 && iterations<5> == 4 && iterations<32> == 8, "two iterations per four rows");

template <uint32_t R>
ALWI void silu(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, iterations<R>), idst, mode<R>));
}

template <uint32_t R>
ALWI void sigmoid(uint32_t idst) {
    ckernel::sigmoid_tile<mode<R>, false, DST_ACCUM_MODE, iterations<R>>(idst);
}

template <uint32_t R>
ALWI void exp(uint32_t idst) {
    ckernel::exp_tile<false, false, ckernel::InputClamping::ClampToNegative, iterations<R>>(idst, mode<R>);
}

template <uint32_t R>
ALWI void softplus(uint32_t idst, uint32_t beta, uint32_t beta_reciprocal, uint32_t threshold) {
    ckernel::qwen38_softplus_tile<DST_ACCUM_MODE, iterations<R>>(idst, beta, beta_reciprocal, threshold, mode<R>);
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

}  // namespace gdn_rows
