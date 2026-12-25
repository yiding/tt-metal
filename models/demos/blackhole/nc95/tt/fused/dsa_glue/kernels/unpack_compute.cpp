// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 DSA prefill glue (N26), unpack compute: tilize each unit's 32 x 256 row-major block into 8 tiles (exact copy).
// Compile-time arg 0: units of this core.

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/tilize.h"

void kernel_main() {
    constexpr uint32_t n = get_compile_time_arg_val(0);
    constexpr uint32_t cb_in = 0, cb_out = 16;
    if constexpr (n == 0) {
        return;
    }
    compute_kernel_hw_startup(cb_in, cb_out);
    tilize_init(cb_in, 8, cb_out);
    for (uint32_t u = 0; u < n; ++u) {
        cb_wait_front(cb_in, 8);
        cb_reserve_back(cb_out, 8);
        tilize_block(cb_in, 8, cb_out);
        cb_push_back(cb_out, 8);
        cb_pop_front(cb_in, 8);
    }
    tilize_uninit(cb_in, cb_out);
}
