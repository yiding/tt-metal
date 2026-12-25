// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 dsa_gather v2, hardware-tilize variant (N30 A/B only): compute. Tilizes each unit's 32 x 512 row-major block
// (cb_in) into 16 tiles (cb_out). Not a copy (unpacker / packer flush denormals and -0, NaN -> inf); measured only.
// Compile-time arg 0: units of this core. Named: cb_in, cb_out.

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/tilize.h"

void kernel_main() {
    constexpr uint32_t n = get_compile_time_arg_val(0);
    constexpr uint32_t cb_in = get_named_compile_time_arg_val("cb_in");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    if constexpr (n == 0) {
        return;
    }
    compute_kernel_hw_startup(cb_in, cb_out);
    tilize_init(cb_in, 16, cb_out);
    for (uint32_t u = 0; u < n; ++u) {
        cb_wait_front(cb_in, 16);
        cb_reserve_back(cb_out, 16);
        tilize_block(cb_in, 16, cb_out);
        cb_push_back(cb_out, 16);
        cb_pop_front(cb_in, 16);
    }
    tilize_uninit(cb_in, cb_out);
}
