// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// N41: the element-wise SFPU ops of the fused residual-stream program and the fused LayerNorm, either over the whole
// tile (LIVE false: the ops as before) or over the tile's first R rows only (LIVE true: gdp_rows.h, 2 * ceil(R / 4)
// iterations of faces 0 and 1). Every element the row-limited op computes is bitwise the whole-tile op's (same SFPU
// function, same template flags: DST_ACCUM_MODE, the default rounding); the other rows keep what DST held. The FPU copies,
// the row sums, the statistic and the packs are not changed.
#pragma once

#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "../../kernels/gdp_rows.h"
#include "resid_sfpu.h"

namespace live_rows {

template <bool LIVE, uint32_t R>
ALWI void mul_s(uint32_t idst, uint32_t bits) {
    if constexpr (LIVE) {
        gdp_rows::mul_scalar<R>(idst, bits);
    } else {
        ckernel::mul_unary_tile(idst, bits);
    }
}

template <bool LIVE, uint32_t R>
ALWI void add(uint32_t a, uint32_t b, uint32_t o) {
    if constexpr (LIVE) {
        gdp_rows::add<R>(a, b, o);
    } else {
        ckernel::add_binary_tile(a, b, o);
    }
}

template <bool LIVE, uint32_t R>
ALWI void sub(uint32_t a, uint32_t b, uint32_t o) {
    if constexpr (LIVE) {
        gdp_rows::sub<R>(a, b, o);
    } else {
        ckernel::sub_binary_tile(a, b, o);
    }
}

template <bool LIVE, uint32_t R>
ALWI void mul(uint32_t a, uint32_t b, uint32_t o) {
    if constexpr (LIVE) {
        gdp_rows::mul<R>(a, b, o);
    } else {
        ckernel::mul_binary_tile(a, b, o);
    }
}

template <bool LIVE, uint32_t R>
ALWI void rne(uint32_t idst) {
    if constexpr (LIVE) {
        resid_rne_rows<R>(idst);
    } else {
        resid_rne_tile(idst);
    }
}

}  // namespace live_rows
