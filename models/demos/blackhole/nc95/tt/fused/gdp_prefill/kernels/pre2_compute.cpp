// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 GDP prefill pre rows v2 (N9 #3), compute. Per row tile b of this core's run (one head):
//   gates (h = 0): as pre_compute.cpp;
//   slots: slot_j = Sc_s @ x_b + Sp_s @ x_{b-1} (s = 3 - j; Sw_s @ window at b = 0): 0/1 matmuls, exact (one bf16 term
//          per output element, fp32 DST);
//   conv:  sum_j slot_j * tap_j + x_b * tap_3 (bf16 x bf16 exact in fp32 DST, the composed order), silu, bf16 RNE;
//   interleave: out row tile m = sum_i P_mi @ y_i (row 3t + i <- token t of householder i; q at i = 2 only), exact;
//          the span's last row tile uses P masked to its real tokens (padding rows zero).
//          N34: row tile 0 of a span with front rows uses P masked to its real rows (rows < front zero).
// Named compile-time: heads. Runtime: h, b0, b1, n, front.

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "cbs.h"
#include "span_end.h"

using namespace gdp_pre2;

namespace {
constexpr uint32_t one_bits = 0x3F800000, twenty_bits = 0x41A00000;

ALWI void copy_in(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

ALWI void mm(uint32_t in0, uint32_t i0, uint32_t in1, uint32_t i1) {
    reconfig_data_format<SrcOrder::Reverse>(in0, in1);
    matmul_init(in0, in1);
    matmul_tiles(in0, in1, i0, i1, 0);
}

ALWI void gates() {
    cb_wait_front(cb_db, 2);
    cb_reserve_back(cb_gates, 3);
    pack_reconfig_data_format(cb_gates);
    tile_regs_acquire();
    copy_in(cb_db, 0, 0);
    copy_in(cb_gc, 0, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    softplus_tile_init();
    softplus_tile(0, one_bits, one_bits, twenty_bits);
    copy_in(cb_gc, 1, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_gates);
    tile_regs_release();
    for (uint32_t k = 0; k < 2; ++k) {
        tile_regs_acquire();
        copy_in(cb_db, k, 0);
        sigmoid_tile_init<false>();
        sigmoid_tile<VectorMode::RC, false>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_gates);
        tile_regs_release();
    }
    cb_push_back(cb_gates, 3);
    cb_pop_front(cb_db, 2);
}
}  // namespace

void kernel_main() {
    const uint32_t h = get_arg_val<uint32_t>(0);
    const uint32_t b0 = get_arg_val<uint32_t>(1);
    const uint32_t b1 = get_arg_val<uint32_t>(2);
    const uint32_t n = get_arg_val<uint32_t>(3);
    const uint32_t front = get_arg_val<uint32_t>(4);
    const uint32_t b_last = n ? (n - 1) / 32 : 0;
    const bool masked_last = n - 32 * b_last < 32;
    const uint32_t b_end = clamp_end(b0, b1, n);  // N32: pad tiles are the writer's zeros

    compute_kernel_hw_startup(cb_slot, cb_tap, cb_y);
    cb_wait_front(cb_mat, n_mat);
    cb_wait_front(cb_tap, 4 * conv_tiles);
    if (h == 0) {
        cb_wait_front(cb_gc, 2);
    }
    for (uint32_t b = b0; b < b_end; ++b) {
        if (h == 0) {
            gates();
        }
        const bool first = b == b0;
        const bool odd = (b - b0) & 1;
        const uint32_t cur_cb = odd ? cb_p2 : cb_p;
        const uint32_t prev_cb = first ? cb_prev : (odd ? cb_p : cb_p2);
        cb_wait_front(prev_cb, conv_tiles);
        cb_wait_front(cur_cb, conv_tiles);
        const uint32_t mprev = b == 0 ? mat_sw : mat_sp;

        cb_reserve_back(cb_y, conv_tiles);
        for (uint32_t g = 0; g < conv_tiles; ++g) {
            cb_reserve_back(cb_slot, 3);
            pack_reconfig_data_format(cb_slot);
            for (uint32_t j = 0; j < 3; ++j) {
                const uint32_t s = 3 - j;
                tile_regs_acquire();
                mm(cb_mat, mat_sc + s - 1, cur_cb, g);
                mm(cb_mat, mprev + s - 1, prev_cb, g);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_slot);
                tile_regs_release();
            }
            cb_push_back(cb_slot, 3);
            cb_wait_front(cb_slot, 3);
            tile_regs_acquire();
            reconfig_data_format(cb_slot, cb_tap);
            mul_bcast_rows_init(cb_slot, cb_tap);
            for (uint32_t j = 0; j < 3; ++j) {
                mul_tiles_bcast_rows(cb_slot, cb_tap, j, 4 * g + j, 0);
            }
            reconfig_data_format(cur_cb, cb_tap);
            mul_bcast_rows_init(cur_cb, cb_tap);
            mul_tiles_bcast_rows(cur_cb, cb_tap, g, 4 * g + 3, 0);
            silu_tile_init();
            silu_tile(0);
            typecast_tile_init<0, 5>();
            typecast_tile<0, 5>(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_y);
            pack_tile(0, cb_y);
            tile_regs_release();
            cb_pop_front(cb_slot, 3);
        }
        cb_push_back(cb_y, conv_tiles);
        cb_pop_front(prev_cb, conv_tiles);  // the previous row tile; the current one stays for b + 1

        // interleave into the 3T layout: per m, q 4 | k 4 | v 2 tiles
        cb_wait_front(cb_y, conv_tiles);
        const uint32_t pm = (b == 0 && front > 0) ? mat_pf : (b == b_last && masked_last) ? mat_pl : mat_p;
        cb_reserve_back(cb_out, 30);
        pack_reconfig_data_format(cb_out);
        for (uint32_t m = 0; m < 3; ++m) {
            for (uint32_t c = 0; c < 4; ++c) {
                tile_regs_acquire();
                mm(cb_mat, pm + 3 * m + 2, cb_y, c);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_out);
                tile_regs_release();
            }
            for (uint32_t c = 0; c < 4; ++c) {
                tile_regs_acquire();
                for (uint32_t i = 0; i < 3; ++i) {
                    mm(cb_mat, pm + 3 * m + i, cb_y, q_tiles + 4 * i + c);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_out);
                tile_regs_release();
            }
            for (uint32_t c = 0; c < 2; ++c) {
                tile_regs_acquire();
                for (uint32_t i = 0; i < 3; ++i) {
                    mm(cb_mat, pm + 3 * m + i, cb_y, q_tiles + k_tiles + 2 * i + c);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_out);
                tile_regs_release();
            }
        }
        cb_push_back(cb_out, 30);
        cb_pop_front(cb_y, conv_tiles);
    }
    if (b_end > b0) {
        cb_pop_front(((b_end - 1 - b0) & 1) ? cb_p2 : cb_p, conv_tiles);
    }
}
