// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 indexed-experts slot sum, compute: acc = sum_j P_j * W_j (fp32 SFPU, j = 0..k-1 in order) per column tile.
// Compile-time args: 0 k, 1 column tiles of this core.

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"

using namespace ckernel;

void kernel_main() {
    constexpr uint32_t KK = get_compile_time_arg_val(0);
    constexpr uint32_t nc = get_compile_time_arg_val(1);
    constexpr uint32_t cb_p = 0, cb_w = 1, cb_out = 16;
    compute_kernel_hw_startup(cb_p, cb_out);
    CircularBuffer(cb_w).wait_front(KK);
    for (uint32_t c = 0; c < nc; ++c) {
        CircularBuffer(cb_p).wait_front(KK);
        CircularBuffer(cb_out).reserve_back(1);
        tile_regs_acquire();
        for (uint32_t j = 0; j < KK; ++j) {
            const uint32_t d = j == 0 ? 0 : 1;
            copy_init(cb_p);
            copy_tile(cb_p, j, d);
            copy_init(cb_w);
            copy_tile(cb_w, j, 2);
            mul_binary_tile_init();
            mul_binary_tile(d, 2, d);
            if (j > 0) {
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        CircularBuffer(cb_p).pop_front(KK);
        CircularBuffer(cb_out).push_back(1);
    }
    CircularBuffer(cb_w).pop_front(KK);
}
