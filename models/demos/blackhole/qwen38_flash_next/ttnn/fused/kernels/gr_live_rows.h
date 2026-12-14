// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The GR kernels' SFPU ops over a tile's first R rows only (GR_LIVE_ROWS: the verify head's 5 / 10 rows; the other
// rows are tile padding no output row reads). Each call keeps the caller's exact template arguments (the fp32-dest
// flag F as the full-tile call passes it), so rows [0, R) are bitwise the full-tile op; the padding rows keep their
// input values. On Blackhole one SFPU iteration covers four tile rows' even or odd columns of a face, so rows [0, R)
// take 2 * ceil(R / 4) iterations of faces 0 and 1 (VectorMode::R). Only R <= 16 is admitted (the Python side leaves
// the define off above 16). Not the GDN helpers (gdn_lane_rows.h): they pass DST_ACCUM_MODE as the flag, which the GR
// calls do not, and are not bitwise here.
#pragma once

#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"

namespace gr_rows {

template <uint32_t R>
constexpr int iterations = 2 * ((R + 3) / 4);
static_assert(iterations<1> == 2 && iterations<5> == 4 && iterations<10> == 6 && iterations<16> == 8, "4 rows / 2 iterations");

template <uint32_t R, bool F>
ALWI void silu(uint32_t idst) {
    static_assert(R >= 1 && R <= 16, "row-limited SFPU covers faces 0 and 1 only");
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, F, calculate_silu, (F, iterations<R>), idst, ckernel::VectorMode::R));
}

template <uint32_t R, bool F>
ALWI void sigmoid(uint32_t idst) {
    static_assert(R >= 1 && R <= 16, "row-limited SFPU covers faces 0 and 1 only");
    ckernel::sigmoid_tile<ckernel::VectorMode::R, false, F, iterations<R>>(idst);
}

template <uint32_t R, bool F>
ALWI void mul(uint32_t idst0, uint32_t idst1, uint32_t odst) {
    static_assert(R >= 1 && R <= 16, "row-limited SFPU covers faces 0 and 1 only");
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        F,
        calculate_sfpu_binary_mul,
        (APPROX, ckernel::BinaryOp::MUL, iterations<R>, F),
        idst0,
        idst1,
        odst,
        ckernel::VectorMode::R)));
}

}  // namespace gr_rows
