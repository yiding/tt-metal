// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 DSA prefill glue (N26), pack compute: per real unit two 8-tile blocks untilized side by side into 32 rows of
// 16 tiles' width (1 KB bf16 rows): mode 0 [zero tiles | q tiles], mode 1 [v tiles | k tiles]. Exact copies.
// Compile-time arg 0: real units of this core.

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack_untilize.h"

void kernel_main() {
    constexpr uint32_t n = get_compile_time_arg_val(0);
    constexpr uint32_t mode = get_named_compile_time_arg_val("mode");
    constexpr uint32_t cb_in = 0, cb_out = 16, cb_zero = 2;
    if constexpr (n == 0) {
        return;
    }
    compute_kernel_hw_startup(cb_in, cb_out);
    pack_untilize_init<8, 16>(cb_in, cb_out);
    if constexpr (mode == 0) {
        cb_wait_front(cb_zero, 8);
    }
    for (uint32_t u = 0; u < n; ++u) {
        cb_reserve_back(cb_out, 16);
        if constexpr (mode == 0) {
            pack_untilize_block<8, 16>(cb_zero, 1, cb_out, 0);
        } else {
            cb_wait_front(cb_in, 8);
            pack_untilize_block<8, 16>(cb_in, 1, cb_out, 0);
            cb_pop_front(cb_in, 8);
        }
        cb_wait_front(cb_in, 8);
        pack_untilize_block<8, 16>(cb_in, 1, cb_out, 1);
        cb_pop_front(cb_in, 8);
        cb_push_back(cb_out, 16);
    }
    pack_untilize_uninit(cb_out);
}
