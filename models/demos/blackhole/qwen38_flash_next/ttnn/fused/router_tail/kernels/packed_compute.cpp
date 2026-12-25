// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Router tail, compute, packed form (router_tail.PACKED_ENV): bf16 logits, the tree of compute_router_tail.cpp with its
// bits, ties included. What is different:
//   - the unpacker transposes the bf16 logits directly into DST, the SFPU makes the index tiles;
//   - the sort keeps 16 numbers in its registers for all steps that stay inside them (packed_sfpu.h);
//   - the softmax over the first 10 follows the last merge in DST, one token in each column as the sort leaves them;
//   - a word of the result has the bf16 score in its upper half and the index in its lower one.
// The LaneConfig bit for index tracking is set back at the end, also on the leaves (compute_router_tail.cpp leaves it
// set there). An infinite largest logit gives NaN scores here and infinite ones there, with the same indices. Runtime
// args: first logits tile, token_mask, leaf (0 merges).

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/topk.h"
#include "api/compute/transpose.h"
#include "packed_sfpu.h"

void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t tokens = get_arg_val<uint32_t>(1);
    const uint32_t leaf = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_first = get_named_compile_time_arg_val("cb_first");
    constexpr uint32_t cb_second = get_named_compile_time_arg_val("cb_second");
    constexpr uint32_t cb_sorted = get_named_compile_time_arg_val("cb_sorted");
    constexpr uint32_t cb_others = get_named_compile_time_arg_val("cb_others");
    constexpr uint32_t cb_top = get_named_compile_time_arg_val("cb_top");
    constexpr uint32_t cb_top2 = get_named_compile_time_arg_val("cb_top2");
    constexpr uint32_t half = get_named_compile_time_arg_val("half");
    constexpr uint32_t others = get_named_compile_time_arg_val("others");
    const uint32_t places = tail::places(tokens);

    compute_kernel_hw_startup(cb_first, cb_sorted);
    cb_wait_front(cb_first, half);
    cb_wait_front(cb_second, half);
    // Dst: 0 the largest logits so far, 1 the next ones, 2 and 3 the index of each.
    tile_regs_acquire();
    ckernel::topk_tile_init();
    transpose_init(cb_first);
    for (uint32_t t = 0; t < 2 * half; t++) {
        transpose_tile(t < half ? cb_first : cb_second, t % half, t == 0 ? 0 : 1);
        MATH((tail::numbers(t == 0 ? 2 : 3, places, 32 * (first + t))));
        if (t != 0) {
            MATH((tail::sort(places)));
        }
    }
    if (leaf == 0) {
        cb_wait_front(cb_others, 2 * others);
        reconfig_data_format_srca(cb_others);
        copy_init(cb_others);
        for (uint32_t n = 0; n < others; n++) {
            copy_tile(cb_others, 2 * n, 1);
            copy_tile(cb_others, 2 * n + 1, 3);
            MATH((tail::sort(places)));
        }
        cb_pop_front(cb_others, 2 * others);
    }
    MATH((ckernel::sfpu::_init_sfpu_config_reg()));
    if (leaf == 0) {
        MATH((tail::softmax(places)));
    }
    tile_regs_commit();
    cb_pop_front(cb_first, half);
    cb_pop_front(cb_second, half);
    tile_regs_wait();
    if (leaf == 0) {
        pack_reconfig_data_format(cb_top);
        cb_reserve_back(cb_top, 1);
        pack_tile(0, cb_top);
        cb_push_back(cb_top, 1);
        // The same memory for the writer: each number has its own counters.
        cb_push_back(cb_top2, 1);
    } else {
        pack_reconfig_data_format(cb_sorted);
        cb_reserve_back(cb_sorted, 2);
        pack_tile(0, cb_sorted);
        pack_tile(2, cb_sorted);
        cb_push_back(cb_sorted, 2);
    }
    tile_regs_release();
}
