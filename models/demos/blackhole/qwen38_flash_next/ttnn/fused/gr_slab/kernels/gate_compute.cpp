// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_slab gate compute: gr_read's gate_compute.cpp phases 2-4 per unit (see gate_reader.cpp), the same LLK calls: the
// sigmoid of the four branches' up tiles (32-bit dest, packed bf16), the SFPU product with the branch's normalized
// tile (packed bf16), the branch sum with the zero tile in branch order as reduce_nc.cpp does (packed bf16).
// CBs (gr_read's numbering): 10 normalized, 11 zero, 12 up, 13 gate, 14 gated, 18 block. Compiled with a 32-bit dest
// and CBs 10, 12, 13 unpacked to it as fp32 (gr_read's). Named compile-time args: branches. Runtime args: 0 units.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t units = get_arg_val<uint32_t>(0);
    constexpr uint32_t branches = get_named_compile_time_arg_val("branches");
    static_assert(branches % 2 == 0 && branches <= 4, "pairs of branches in one 32-bit dest half");
    constexpr uint32_t c_nws = 10;
    constexpr uint32_t c_zero = 11;
    constexpr uint32_t c_up = 12;
    constexpr uint32_t c_gate = 13;
    constexpr uint32_t c_gated = 14;
    constexpr uint32_t c_out = 18;

    compute_kernel_hw_startup(c_gated, c_zero, c_out);
    DataflowBuffer nws(c_nws);
    DataflowBuffer zero(c_zero);
    DataflowBuffer up(c_up);
    DataflowBuffer gate(c_gate);
    DataflowBuffer gated(c_gated);
    DataflowBuffer out(c_out);

    zero.wait_front(1);
    for (uint32_t u = 0; u < units; ++u) {
        {
            up.wait_front(branches);
            reconfig_data_format_srca(c_up);
            copy_init(c_up);
            pack_reconfig_data_format(c_gate);
            sigmoid_tile_init<false>();
            tile_regs_acquire();
            for (uint32_t b = 0; b < branches; ++b) {
                copy_tile(c_up, b, b);
                sigmoid_tile<VectorMode::RC, false, false>(b);
            }
            tile_regs_commit();
            gate.reserve_back(branches);
            tile_regs_wait();
            for (uint32_t b = 0; b < branches; ++b) {
                pack_tile(b, c_gate);
            }
            tile_regs_release();
            gate.push_back(branches);
            up.pop_front(branches);
        }
        {
            gate.wait_front(branches);
            nws.wait_front(branches);
            pack_reconfig_data_format(c_gated);
            mul_binary_tile_init();
            for (uint32_t b = 0; b < branches; b += 2) {
                gated.reserve_back(2);
                tile_regs_acquire();
                reconfig_data_format_srca(c_nws);
                copy_init(c_nws);
                copy_tile(c_nws, b, 0);
                copy_tile(c_nws, b + 1, 2);
                reconfig_data_format_srca(c_gate);
                copy_init(c_gate);
                copy_tile(c_gate, b, 1);
                mul_binary_tile<false>(0, 1, 0);
                copy_tile(c_gate, b + 1, 3);
                mul_binary_tile<false>(2, 3, 2);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, c_gated);
                pack_tile(2, c_gated);
                tile_regs_release();
                gated.push_back(2);
            }
            gate.pop_front(branches);
            nws.pop_front(branches);
        }
        {
            gated.wait_front(branches);
            add_init(c_gated, c_zero, true);
            reconfig_data_format(c_gated, c_zero);
            pack_reconfig_data_format(c_out);
            tile_regs_acquire();
            for (uint32_t b = 0; b < branches; ++b) {
                add_tiles(c_gated, c_zero, b, 0, 0);
            }
            tile_regs_commit();
            out.reserve_back(1);
            tile_regs_wait();
            pack_tile(0, c_out);
            tile_regs_release();
            out.push_back(1);
            gated.pop_front(branches);
        }
    }
    zero.pop_front(1);
}
