// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 DS3 A: relu_tile / mul_binary_tile / add_binary_tile over the live SFPU vectors of a score tile only.
//
// Each call is the LLK call it replaces (the same params wrapper: _llk_math_eltwise_sfpu_start_, the per-face sfpu
// function, the face step, _llk_math_eltwise_sfpu_done_) with two changes: the per-face function is the same LLK
// function instantiated with ITERATIONS = NV instead of 8, and only faces 0 and 1 run. Every element it touches goes
// through the same instructions as in the full call, so a live element is bit for bit the full call's.
// In the 32-bit Dest, vector pair p of face f holds rows (f >> 1) * 16 + 4p .. + 3 (faces 0/1: rows 0..15, columns
// 0..15 / 16..31), so the score's rows 0 .. R-1 (R <= 16) are vectors 0 .. NV-1 of faces 0 and 1, NV = 2 ceil(R/4).
// The loop may stop at vector NV because the face step (inc_dst_addr<8> twice: a carriage-return SETRWC, CR_D + 8)
// places the next face from the CR base, not from the advanced dst_reg pointer (qwen38 router_tail exp_live.h).
// The other rows of the packed tile are never read: score_writer.cpp reads rows r < rows of faces 0 and 1 only.
// tests/test_ds3_score_lanes_no_device.py pins the LLK sources these calls mirror.

#pragma once

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/relu.h"

#ifdef TRISC_MATH
namespace ckernel {
namespace sfpu {

template <int NV>
inline void score_relu_live_math(std::uint32_t idst) {
    _llk_math_eltwise_sfpu_start_(idst);
    for (int face = 0; face < 2; face++) {
        _relu_min_<sfpi::vFloat, APPROX, NV, std::uint32_t>(0u);
        _llk_math_eltwise_sfpu_inc_dst_face_addr_();
    }
    _llk_math_eltwise_sfpu_done_();
}

template <int NV>
inline void score_mul_live_math(std::uint32_t in0, std::uint32_t in1, std::uint32_t out) {
    _llk_math_eltwise_sfpu_start_(0);
    for (int face = 0; face < 2; face++) {
        calculate_sfpu_binary_mul<APPROX, BinaryOp::MUL, NV, DST_ACCUM_MODE>(in0, in1, out);
        _llk_math_eltwise_sfpu_inc_dst_face_addr_();
    }
    _llk_math_eltwise_sfpu_done_();
}

template <int NV>
inline void score_add_live_math(std::uint32_t in0, std::uint32_t in1, std::uint32_t out) {
    _llk_math_eltwise_sfpu_start_(0);
    for (int face = 0; face < 2; face++) {
        calculate_sfpu_binary<APPROX, BinaryOp::ADD, NV, DST_ACCUM_MODE, DstRoundingMode::Default>(in0, in1, out);
        _llk_math_eltwise_sfpu_inc_dst_face_addr_();
    }
    _llk_math_eltwise_sfpu_done_();
}

}  // namespace sfpu
}  // namespace ckernel
#endif  // TRISC_MATH

// relu_tile(idst) on rows 0 .. R-1 (NV = 2 ceil(R / 4) vectors of faces 0 and 1)
template <int NV>
ALWI void score_relu_live(uint32_t idst) {
    MATH((ckernel::_sfpu_check_<DST_SYNC_MODE>(idst, VectorMode::RC), ckernel::sfpu::score_relu_live_math<NV>(idst)));
}

// mul_binary_tile(in0, in1, out) on rows 0 .. R-1
template <int NV>
ALWI void score_mul_live(uint32_t in0, uint32_t in1, uint32_t out) {
    MATH((ckernel::_sfpu_binary_check_<DST_SYNC_MODE>(in0, in1, out, VectorMode::RC),
          ckernel::sfpu::score_mul_live_math<NV>(in0, in1, out)));
}

// add_binary_tile(in0, in1, out) on rows 0 .. R-1
template <int NV>
ALWI void score_add_live(uint32_t in0, uint32_t in1, uint32_t out) {
    MATH((ckernel::_sfpu_binary_check_<DST_SYNC_MODE>(in0, in1, out, VectorMode::RC),
          ckernel::sfpu::score_add_live_math<NV>(in0, in1, out)));
}
