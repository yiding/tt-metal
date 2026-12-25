// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The packed form's SFPU part (packed_compute.cpp). One token in each column of a tile, the numbers of a token in its
// rows. The top-k network, the exponential and the division are tt-metal's (ckernel_sfpu_topk.h, ckernel_sfpu_exp.h,
// ckernel_sfpu_binary.h): the same comparisons in the same order, so that equal logits keep their order, and the same
// arithmetic. Only the loads and stores between them differ. test_router_tail_packed_no_device.py notices when the
// division changes there, test_router_tail_packed_device.py compares all of it with compute_router_tail.cpp.
#pragma once
#include <cstdint>
#include <limits>

namespace tail {
// Bit i: whether place i for 8 columns, the even or odd ones of the left or right half, has a token.
inline uint32_t places(uint32_t columns) {
    uint32_t found = 0;
    for (uint32_t i = 0; i < 4; i++) {
        if (columns & 0x5555u << ((i & 1) + 16 * (i >> 1))) {
            found |= 1 << i;
        }
    }
    return found;
}
}  // namespace tail

#ifdef TRISC_MATH
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_recip.h"
#include "llk_math_eltwise_unary_sfpu.h"
#include "sfpi.h"

namespace tail {
using namespace sfpi;

template <typename F>
__attribute__((noinline)) void each_place(uint32_t tile, uint32_t places, F f) {
    _llk_math_eltwise_sfpu_start_(tile);
    for (uint32_t i = 0; i < 4; i++) {
        if (places >> i & 1) {
            f();
        }
        // Place 1 is one step after place 0, place 2 is in the next face, 8 steps after it.
        if (i == 1) {
            dst_reg += 3;
            dst_reg += 3;
            dst_reg++;
        } else {
            dst_reg++;
        }
    }
    _llk_math_eltwise_sfpu_done_();
}

// Rows row to row + 3 of a tile in dst_reg's units.
constexpr uint32_t at(uint32_t tile, uint32_t row) { return tile * 32 + (row >> 4) * 16 + (row & 15) / 2; }

// A tile in which all of row r is first + r.
inline void numbers(uint32_t tile, uint32_t places, uint32_t first) {
    each_place(tile, places, [first] {
        vInt x = (vConstTileId >> 4) + static_cast<int>(first);
#pragma GCC unroll 8
        for (uint32_t row = 0; row < 32; row += 4) {
            dst_reg[at(0, row)] = x;
            x = x + 4;
        }
    });
}

// The bitonic sort of ckernel_sfpu_topk.h: the same comparisons in the same order. There each phase and step loads and
// stores all numbers, here a group of 16 stays in the registers for all phases that only compare numbers of that group.
// LREG0-3 have values and LREG4-7 their indices, which are swapped along (bit 2 of the SFPU's configuration, set by
// topk_tile_init).
constexpr uint32_t dst_row(uint32_t v) { return v * 4 + v / 4 * 16; }
#define TAIL_LOAD(a, b, c, d)                        \
    TTI_SFPLOAD(0, 0, ADDR_MOD_7, dst_row(a));       \
    TTI_SFPLOAD(1, 0, ADDR_MOD_7, dst_row(b));       \
    TTI_SFPLOAD(2, 0, ADDR_MOD_7, dst_row(c));       \
    TTI_SFPLOAD(3, 0, ADDR_MOD_7, dst_row(d));       \
    TTI_SFPLOAD(4, 4, ADDR_MOD_7, dst_row(a) + 128); \
    TTI_SFPLOAD(5, 4, ADDR_MOD_7, dst_row(b) + 128); \
    TTI_SFPLOAD(6, 4, ADDR_MOD_7, dst_row(c) + 128); \
    TTI_SFPLOAD(7, 4, ADDR_MOD_7, dst_row(d) + 128)
#define TAIL_STORE2(a, b)                             \
    TTI_SFPSTORE(0, 0, ADDR_MOD_7, dst_row(a));       \
    TTI_SFPSTORE(1, 0, ADDR_MOD_7, dst_row(b));       \
    TTI_SFPSTORE(4, 4, ADDR_MOD_7, dst_row(a) + 128); \
    TTI_SFPSTORE(5, 4, ADDR_MOD_7, dst_row(b) + 128)
#define TAIL_STORE(a, b, c, d)                        \
    TAIL_STORE2(a, b);                                \
    TTI_SFPSTORE(2, 0, ADDR_MOD_7, dst_row(c));       \
    TTI_SFPSTORE(3, 0, ADDR_MOD_7, dst_row(d));       \
    TTI_SFPSTORE(6, 4, ADDR_MOD_7, dst_row(c) + 128); \
    TTI_SFPSTORE(7, 4, ADDR_MOD_7, dst_row(d) + 128)

template <uint32_t ROWS>
inline __attribute__((always_inline)) void four() {
    TTI_SFPSWAP(0, 0, 2, ROWS);
    TTI_SFPSWAP(0, 1, 3, ROWS);
    TTI_SFPSWAP(0, 0, 1, ROWS);
    TTI_SFPSWAP(0, 2, 3, ROWS);
}
template <bool DOWN>
inline __attribute__((always_inline)) void last_steps() {
    if constexpr (!DOWN) {
        TTI_SFPCONFIG(0x104, 0xF, 1);
        TTI_SFPNOP;
        TTI_SFPNOP;
    }
    four<p_sfpswap::ALL_ROWS_MAX>();
    TTI_SFPTRANSP(0, 0, 0, 0);
    four<p_sfpswap::ALL_ROWS_MAX>();
    TTI_SFPTRANSP(0, 0, 0, 0);
    if constexpr (!DOWN) {
        TTI_SFPCONFIG(0x004, 0xF, 1);
        TTI_SFPNOP;
        TTI_SFPNOP;
    }
}
template <uint32_t G>
inline __attribute__((always_inline)) void phases_0_to_3() {
    TAIL_LOAD(4 * G, 4 * G + 1, 4 * G + 2, 4 * G + 3);
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPSWAP(0, 0, 1, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, 3, 2, p_sfpswap::ALL_ROWS_MAX);
    four<p_sfpswap::ROWS_02_MAX>();
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPSWAP(0, 0, 1, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, 2, 3, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, 2, 3, p_sfpswap::UNCONDITIONALLY);
    TTI_SFPTRANSP(0, 0, 0, 0);
    four<p_sfpswap::ROWS_01_MAX>();
    TTI_SFPTRANSP(0, 0, 0, 0);
    last_steps<G % 2 == 0>();
    TAIL_STORE(4 * G, 4 * G + 1, 4 * G + 2, 4 * G + 3);
}
// Phase 4, step 5, for vectors V, V + 1, V + 4 and V + 5
template <uint32_t V>
inline __attribute__((always_inline)) void step_5() {
    TAIL_LOAD(V, V + 1, V + 4, V + 5);
    if constexpr (V < 8) {
        TTI_SFPSWAP(0, 0, 2, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, 1, 3, p_sfpswap::ALL_ROWS_MAX);
    } else {
        TTI_SFPSWAP(0, 2, 0, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, 3, 1, p_sfpswap::ALL_ROWS_MAX);
    }
    TAIL_STORE(V, V + 1, V + 4, V + 5);
}
template <uint32_t G, bool DOWN>
inline __attribute__((always_inline)) void steps_4_to_1() {
    TAIL_LOAD(4 * G, 4 * G + 1, 4 * G + 2, 4 * G + 3);
    last_steps<DOWN>();
    TAIL_STORE(4 * G, 4 * G + 1, 4 * G + 2, 4 * G + 3);
}
// Phase 5, steps 6 and 5, only for the larger half
template <uint32_t V>
inline __attribute__((always_inline)) void steps_6_and_5() {
    TAIL_LOAD(V, V + 4, V + 8, V + 12);
    TTI_SFPSWAP(0, 0, 2, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, 1, 3, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, 0, 1, p_sfpswap::ALL_ROWS_MAX);
    TAIL_STORE2(V, V + 4);
}
// Sort tiles 0 and 1 together, with tiles 2 and 3 along: the 32 largest go to tile 0.
inline void sort(uint32_t places) {
    each_place(0, places, [] {
        phases_0_to_3<0>();
        phases_0_to_3<1>();
        phases_0_to_3<2>();
        phases_0_to_3<3>();
        step_5<0>();
        step_5<2>();
        step_5<8>();
        step_5<10>();
        steps_4_to_1<0, true>();
        steps_4_to_1<1, true>();
        steps_4_to_1<2, false>();
        steps_4_to_1<3, false>();
        steps_6_and_5<0>();
        steps_6_and_5<1>();
        steps_6_and_5<2>();
        steps_6_and_5<3>();
        steps_4_to_1<0, true>();
        steps_4_to_1<1, true>();
    });
}

// calculate_sfpu_binary_div in ckernel_sfpu_binary.h, for values in registers.
sfpi_inline vFloat div(vFloat in0, vFloat in1) {
    vFloat ma = setexp(in0, 127);
    vFloat mb = setexp(in1, 127);
    vFloat r = ckernel::sfpu::sfpu_reciprocal_iter<1, true>(mb);
    vFloat q = ma * r;
    vFloat residual = ma - q * mb;
    q = q + residual * r;
    vInt ea = exexp(in0, ExponentMode::Biased);
    vInt eb = exexp(in1);
    vInt exponent = ea - eb + exexp(q, ExponentMode::Biased);
    vInt half = as<vInt>(as<vUInt>(exponent) >> 1);
    vFloat result = setexp(q, half) * setexp(vFloat(1.0f), exponent - half);
    v_if(!(ea >= 1 && ea < 255 && eb >= -126 && eb < 128)) {
        vFloat scale = setman(as<vFloat>(~as<vInt>(in1)), 0);
        vFloat nan_divisor = as<vFloat>(sfpi::mask(setsgn(in1, 0) > std::numeric_limits<float>::infinity()));
        result = nan_divisor - in0 * scale;
    }
    v_endif;
    return result;
}

template <uint32_t ROW>
sfpi_inline void score() {
    vFloat x = dst_reg[at(1, ROW)];
    vFloat sum = dst_reg[at(1, 12)];
    // To bfloat16: to the nearest number, and halfway to the even one.
    vUInt score = as<vUInt>(div(x, sum));
    vUInt odd = (score >> 16) & 1;
    score = (score + 0x7fff + odd) & 0xffff0000;
    vUInt index = dst_reg[at(2, ROW)];
    dst_reg[at(0, ROW)] = score | index;
}

// Tile 0 has the largest logits of 8 tokens, the largest in row 0, and tile 2 which they are. Tile 0 gets both: the
// scores in the upper half. Tile 1 is used on the way.
inline void softmax(uint32_t places) {
    _llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>();
    ckernel::sfpu::sfpu_reciprocal_init<false>();  // vConstFloatPrgm0 = 2
    each_place(0, places, [] {
        {
            // Every row gets row 0.
            vFloat largest = dst_reg[at(0, 0)];
            vConstFloatPrgm1 = largest;
        }
        {
            vFloat x = dst_reg[at(0, 0)];
            dst_reg[at(1, 0)] = ckernel::sfpu::_sfpu_exp_fp32_accurate_(x - vConstFloatPrgm1);
        }
        {
            vFloat x = dst_reg[at(0, 4)];
            dst_reg[at(1, 4)] = ckernel::sfpu::_sfpu_exp_fp32_accurate_(x - vConstFloatPrgm1);
        }
        {
            vFloat x = dst_reg[at(0, 8)];
            x = ckernel::sfpu::_sfpu_exp_fp32_accurate_(x - vConstFloatPrgm1);
            // Logits 10 and 11 don't count.
            v_if((vConstTileId & 32) != 0) { x = 0.0f; }
            v_endif;
            dst_reg[at(1, 8)] = x;
        }
        {
            // Row i: numbers 4 * i to 4 * i + 3. Then pair n of two numbers in row n / 2, and then in all rows.
            vFloat a = dst_reg[at(1, 0)], b = dst_reg[at(1, 4)], c = dst_reg[at(1, 8)], d = 0.0f;
            subvec_transp(a, b, c, d);
            vFloat even = a + b, odd = c + d;
            dst_reg[at(1, 12)] = even;
            dst_reg[at(1, 16)] = odd;
        }
        {
            vFloat a = dst_reg[at(1, 12)], b = dst_reg[at(1, 12)], c = dst_reg[at(1, 12)], d = dst_reg[at(1, 12)];
            vFloat e = dst_reg[at(1, 16)], f = dst_reg[at(1, 16)], g = dst_reg[at(1, 16)], h = dst_reg[at(1, 16)];
            subvec_transp(a, b, c, d, e, f, g, h);
            dst_reg[at(1, 12)] = a;
            dst_reg[at(1, 16)] = e;
            dst_reg[at(1, 20)] = b;
            dst_reg[at(1, 24)] = f;
            dst_reg[at(1, 28)] = c;
        }
        {
            // The sum of the 5 pairs, in the order in which sfpu_reduce adds up the rows of a tile. It depends on the
            // row, which is the column here.
            vFloat p0 = dst_reg[at(1, 12)], p1 = dst_reg[at(1, 16)], p2 = dst_reg[at(1, 20)], p3 = dst_reg[at(1, 24)],
                   p4 = dst_reg[at(1, 28)];
            vFloat x = p0, y = p4 + p3, middle = p2 + p1;
            v_if((vConstTileId & 4) != 0) {
                x = p1 + p0;
                y = p4;
                middle = p2 + p3;
            }
            v_endif;
            v_if((vConstTileId & 8) != 0) {
                vFloat t = x;
                x = y;
                y = t;
            }
            v_endif;
            dst_reg[at(1, 12)] = x + (middle + y);
        }
        score<0>();
        score<4>();
        score<8>();
    });
}
}  // namespace tail
#endif
