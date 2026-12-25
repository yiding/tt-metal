// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 moe_grouped combine, compute. Per group of 4 tokens and page p (0..2): the top_k slots' pages (the weighted
// expert rows, zeros for slots of the other card) summed in slot order 0, 1, ..., top_k - 1 on the SFPU in fp32
// (unpacked to Dest as exact fp32; elementwise, so the ROW_MAJOR page layout is kept) -> cb_cout.

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

namespace {
constexpr uint32_t cb_slots = 0;
constexpr uint32_t cb_cout = 1;
constexpr uint32_t cb_cctl = 2;
constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k");
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(cb_slots, cb_cout);
    cb_wait_front(cb_cctl, 1);
    const uint32_t groups = read_tile_value(cb_cctl, 0, 0);
    cb_pop_front(cb_cctl, 1);
    for (uint32_t g = 0; g < groups; ++g) {
        cb_wait_front(cb_slots, 3 * top_k);
        for (uint32_t p = 0; p < 3; ++p) {
            tile_regs_acquire();
            copy_init(cb_slots);
            copy_tile(cb_slots, p, 0);
            uint32_t j = 1;
            while (j < top_k) {
                const uint32_t n = top_k - j < 3 ? top_k - j : 3;
                copy_init(cb_slots);
                for (uint32_t q = 0; q < n; ++q) {
                    copy_tile(cb_slots, (j + q) * 3 + p, 1 + q);
                }
                add_binary_tile_init();
                for (uint32_t q = 0; q < n; ++q) {
                    add_binary_tile(0, 1 + q, 0);
                }
                j += n;
            }
            tile_regs_commit();
            cb_reserve_back(cb_cout, 1);
            tile_regs_wait();
            pack_tile(0, cb_cout);
            tile_regs_release();
            cb_push_back(cb_cout, 1);
        }
        cb_pop_front(cb_slots, 3 * top_k);
    }
}
