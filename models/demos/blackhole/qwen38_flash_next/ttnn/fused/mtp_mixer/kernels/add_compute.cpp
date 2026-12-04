// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// mtp_mixer P2 add core: per output column, each branch's projected hidden tile + the projected embedding tile on the
// FPU (add_tiles, binary_ng's bf16 add: all CBs bf16, the 16-bit dest), packed bf16.
// CBs: 26 h (bf16, columns * branches: column-major), 27 e (bf16, columns), 16 out (bf16, same order as h).
// Compile-time args: 0 columns, 1 branches.

#include <cstdint>

#include "api/compute/eltwise_binary.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    constexpr uint32_t columns = get_compile_time_arg_val(0);
    constexpr uint32_t branches = get_compile_time_arg_val(1);
    constexpr uint32_t c_h = 26, c_e = 27, c_out = 16;
    compute_kernel_hw_startup(c_h, c_e, c_out);
    add_init(c_h, c_e);
    DataflowBuffer h(c_h);
    DataflowBuffer e(c_e);
    DataflowBuffer out(c_out);
    h.wait_front(columns * branches);
    e.wait_front(columns);
    for (uint32_t c = 0; c < columns; ++c) {
        out.reserve_back(branches);
        tile_regs_acquire();
        for (uint32_t b = 0; b < branches; ++b) {
            add_tiles(c_h, c_e, c * branches + b, c, b);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t b = 0; b < branches; ++b) {
            pack_tile(b, c_out);
        }
        tile_regs_release();
        out.push_back(branches);
    }
    h.pop_front(columns * branches);
    e.pop_front(columns);
}
