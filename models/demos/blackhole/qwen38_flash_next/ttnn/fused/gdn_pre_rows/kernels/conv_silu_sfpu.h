// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// T11: the GDN causal conv + SiLU of one column tile as ONE SFPU pass over DEST, in a 16-bit DEST.
//
// The chain (and compute_qkv.cpp) runs five SFPU ops on this tile, each its own DEST acquire with a bf16 pack and an
// unpack of its result back into DEST for the next op:
//
//   conv = mul_binary_tile(tap0, w0)          calculate_sfpu_binary_mul: in0 * in1, software RNE, 0 * x = +0
//   conv = mac_tile(tap_t, w_t, conv), t=1..3 calculate_mac: SFPMAD a * b + c, convert<vFloat16b>(Nearest)
//   x    = silu_tile(conv)                    calculate_silu: x * _sfpu_sigmoid_prgm_(x), convert<vFloat16b>(Nearest)
//
// Here every step is the same sfpi expression on the same operands, row by row, and each result is stored to DEST and
// loaded back exactly where the op chain stores it (the next op's SFPLOAD reads what this SFPSTORE wrote). The pack ->
// L1 -> unpack -> DEST round trip between the ops is the identity on a 16-bit DEST (bf16 in, bf16 out), so the result
// is the chain's bits; the device test pins it against compute_qkv.cpp.
//
// DEST layout (tile indices; one tile = 32 sfpi rows): 0..2 the shifted taps 0..2, 3 the current rows (tap 3),
// 4..7 the broadcast weights w0..w3. The result lands in tile 0. The caller runs silu_tile_init() first (the
// sigmoid's programmable constants and the SFPU address modes).

#pragma once

#ifdef TRISC_MATH
#include "ckernel_sfpu_silu.h"
#include "ckernel_sfpu_conversions.h"

namespace ckernel::sfpu {

template <int ITERATIONS>
inline void gdn_conv_silu_bf16(const uint, const uint, const uint) {
    constexpr uint32_t tile = 32;  // sfpi rows per DEST tile
    constexpr sfpi::DataLayout dst_fmt = sfpi::DataLayout::FSrcB;  // calculate_mac's 16-bit DEST mode
    // calculate_silu<false>'s constants: c0..c2 hoisted in LRegs, the fp32-only ones as literals.
    HoistedIf<true> c0 = EXP_21F_C0, c1 = EXP_21F_C1, c2 = EXP_21F_C2;
    HoistedIf<false> neg_ln2_hi = EXP_FP32_NEG_LN2_HI, p0 = EXP_FP32_P0;
    constexpr float p1 = EXP_FP32_P1;
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        // mul_binary_tile(0, 4, 0)
        {
            sfpi::vFloat in0 = sfpi::dst_reg[0 * tile];
            sfpi::vFloat in1 = sfpi::dst_reg[4 * tile];
            sfpi::vFloat result = in0 * in1;
            result = float32_to_bf16_rne(result);
            v_if(in0 == 0 || in1 == 0) { result = 0.0f; }
            v_endif;
            sfpi::dst_reg[0 * tile] = result;
        }
        // mac_tile(tap_t, w_t, conv) for t = 1..3, the conv in tile 0
#pragma GCC unroll 3
        for (uint32_t t = 1; t < 4; ++t) {
            sfpi::vFloat a = sfpi::dst_reg[t * tile].mode<dst_fmt>();
            sfpi::vFloat b = sfpi::dst_reg[(4 + t) * tile].mode<dst_fmt>();
            sfpi::vFloat c = sfpi::dst_reg[0 * tile].mode<dst_fmt>();
            sfpi::vFloat result = a * b + c;
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
            sfpi::dst_reg[0 * tile].mode<dst_fmt>() = result;
        }
        // silu_tile(0)
        {
            sfpi::vFloat x = sfpi::dst_reg[0 * tile];
            sfpi::vFloat result = x * _sfpu_sigmoid_prgm_<false>(x, c0, c1, c2, neg_ln2_hi, p0, p1);
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
            sfpi::dst_reg[0 * tile] = result;
        }
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif

namespace ckernel {

// conv + silu of the tile set at DEST 0..7 (see above), result in DEST tile 0. Call silu_tile_init() before.
ALWI void gdn_conv_silu_tile() {
    MATH((_llk_math_eltwise_binary_sfpu_params_(
        ckernel::sfpu::gdn_conv_silu_bf16<8>, 0u, 0u, 0u, VectorMode::RC)));
}

}  // namespace ckernel
