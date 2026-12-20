// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// N44 GDP prologue live rows (gdp_step compute only): the whole-tile calls of gdp_step's gates / l2 norms over rows
// [0, R), in gdp_rows.h's form (2 * ceil(R / 4) iterations of faces 0-1, VectorMode::R): the same calculate_*
// instantiations as softplus_tile, exp_tile<false>, sigmoid_tile<RC, false>, rsqrt_tile, add / mul_unary_tile and
// gdp_split_tile with fewer iterations. R = 32 is the whole-tile call itself. A header of its own so the other
// kernels that include gdp_rows.h / gdp_split.h keep their token streams.
#pragma once

#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "gdp_rows.h"
#include "gdp_split.h"

namespace gdp_rows {

template <uint32_t R>
ALWI void softplus(uint32_t idst, uint32_t beta, uint32_t beta_reciprocal, uint32_t threshold) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_softplus,
        (APPROX, DST_ACCUM_MODE, iterations<R>),
        idst,
        mode<R>,
        beta,
        beta_reciprocal,
        threshold));
}

template <uint32_t R>
ALWI void exp(uint32_t idst) {
    ckernel::exp_tile<false, false, ckernel::InputClamping::ClampToNegative, iterations<R>>(idst, mode<R>);
}

template <uint32_t R>
ALWI void sigmoid(uint32_t idst) {
    ckernel::sigmoid_tile<mode<R>, false, DST_ACCUM_MODE, iterations<R>>(idst);
}

template <uint32_t R>
ALWI void rsqrt(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_rsqrt, (APPROX, iterations<R>, DST_ACCUM_MODE, false), idst, mode<R>));
}

// add_unary_tile (op ckernel::ADD_UNARY) / mul_unary_tile (ckernel::MUL_UNARY) with the fp32 scalar's bits
template <uint32_t R, int OP>
ALWI void binop_scalar(uint32_t idst, uint32_t param_bits) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_binop_with_scalar,
        (APPROX, OP, iterations<R>, DST_ACCUM_MODE),
        idst,
        mode<R>,
        param_bits));
}

// gdp_split_tile over rows [0, R); rows >= 4 * ceil(R / 4) of hi_dst / lo_dst keep their values
template <uint32_t R>
ALWI void split(uint32_t idst, uint32_t hi_dst, uint32_t lo_dst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, gdp_split_tf32, (iterations<R>), idst,
        mode<R>, (hi_dst - idst) * 32, (lo_dst - idst) * 32));
}

}  // namespace gdp_rows
