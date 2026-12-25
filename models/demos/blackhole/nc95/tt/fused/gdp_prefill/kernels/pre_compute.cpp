// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 GDP prefill pre rows, compute. Per unit (32 tokens, one head):
//   gates (h == 0): log decay = softplus(decay + dt_bias) * -A (the composed logg_all ops, fp32 SFPU), and
//                   sigmoid(db tiles 0, 1) (the beta logits) -> cb_gates;
//   conv:  per q|k|v column tile: sum_j slot_j * tap_j + x * tap_3 (bf16 x bf16 products exact in fp32 Dest, the
//          composed order j = 0..3), silu, rounded to bf16 (nearest even, as the chunk op's bf16 cast) -> cb_y.

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "cbs.h"

using namespace gdp_pre;

namespace {
constexpr uint32_t heads = get_named_compile_time_arg_val("heads");
constexpr uint32_t one_bits = 0x3F800000, twenty_bits = 0x41A00000;

ALWI void copy_in(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

ALWI void gates() {
    cb_wait_front(cb_db, 2);
    cb_wait_front(cb_gc, 2);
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
    cb_pop_front(cb_gc, 2);
}

ALWI void conv() {
    cb_wait_front(cb_p, conv_tiles);
    cb_wait_front(cb_slot, 3 * conv_tiles);
    cb_wait_front(cb_tap, 4 * conv_tiles);
    cb_reserve_back(cb_y, conv_tiles);
    pack_reconfig_data_format(cb_y);
    for (uint32_t g = 0; g < conv_tiles; ++g) {
        tile_regs_acquire();
        reconfig_data_format(cb_slot, cb_tap);
        mul_bcast_rows_init(cb_slot, cb_tap);
        for (uint32_t j = 0; j < 3; ++j) {
            mul_tiles_bcast_rows(cb_slot, cb_tap, 3 * g + j, 4 * g + j, 0);
        }
        reconfig_data_format(cb_p, cb_tap);
        mul_bcast_rows_init(cb_p, cb_tap);
        mul_tiles_bcast_rows(cb_p, cb_tap, g, 4 * g + 3, 0);
        silu_tile_init();
        silu_tile(0);
        typecast_tile_init<0, 5>();
        typecast_tile<0, 5>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_y);
        tile_regs_release();
    }
    cb_push_back(cb_y, conv_tiles);
    cb_pop_front(cb_p, conv_tiles);
    cb_pop_front(cb_slot, 3 * conv_tiles);
    cb_pop_front(cb_tap, 4 * conv_tiles);
}
}  // namespace

void kernel_main() {
    const uint32_t me = get_arg_val<uint32_t>(0);
    const uint32_t ncores = get_arg_val<uint32_t>(1);
    const uint32_t nunits = get_arg_val<uint32_t>(2);
    compute_kernel_hw_startup(cb_slot, cb_tap, cb_y);
    for (uint32_t u = me; u < nunits; u += ncores) {
        if (u % heads == 0) {
            gates();
        }
        conv();
    }
}
