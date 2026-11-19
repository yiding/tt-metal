// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The branch worker of ttnn/fused/gr_recip_last's split front (TP2): down_streams_compute.cpp with its four branches
// spread over four cores, one output column tile each.  Per core:
//   1. matmul: the branch's u row (k_tiles tiles) times the core's weight column (the branch's K rows), accumulated
//      into dest tile 0 in K order (fp32 dest, no spill): down_streams_compute.cpp's dest tile b, bit for bit.
//   2. scale: P_b * recip_b on the FPU (mul_tiles_bcast_cols, recip_b column 0 broadcast), packed fp32 into c_prod.
//   3. fold (the branch-0 worker only, `fold`): the own product (c_prod) and the other branches' (c_remote, in branch
//      order) summed with the zero tile in branch order (down_streams_compute.cpp's fold), packed fp32 into c_out.
// The other branches' workers hand c_prod to their writer, which writes it into the fold worker's c_remote.
// Compile-time args: 0 k_tiles, 1 block_tiles (weight tiles per push, divides k_tiles), 2 c_in0, 3 c_in1, 4 c_interm,
//   5 c_recip, 6 c_prod, 7 c_remote, 8 c_zero, 9 c_out, 10 fold (0 / 1), 11 remote tiles (branches - 1).

#include <cstdint>

#define BCAST_LLKOP EltwiseBinaryType::ELWMUL
#define BCAST_DIM BroadcastType::COL

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    constexpr uint32_t k_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t c_in0 = get_compile_time_arg_val(2);
    constexpr uint32_t c_in1 = get_compile_time_arg_val(3);
    constexpr uint32_t c_interm = get_compile_time_arg_val(4);
    constexpr uint32_t c_recip = get_compile_time_arg_val(5);
    constexpr uint32_t c_prod = get_compile_time_arg_val(6);
    constexpr uint32_t c_remote = get_compile_time_arg_val(7);
    constexpr uint32_t c_zero = get_compile_time_arg_val(8);
    constexpr uint32_t c_out = get_compile_time_arg_val(9);
    constexpr uint32_t fold = get_compile_time_arg_val(10);
    constexpr uint32_t remote_tiles = get_compile_time_arg_val(11);
    static_assert(k_tiles % block_tiles == 0, "the weight column is pushed block_tiles at a time");

    compute_kernel_hw_startup<SrcOrder::Reverse>(c_in0, c_in1, c_interm);
    matmul_block_init(c_in0, c_in1, 0, 1, 1, 1);
    DataflowBuffer in0(c_in0);
    DataflowBuffer in1(c_in1);
    DataflowBuffer interm(c_interm);
    DataflowBuffer recip(c_recip);
    DataflowBuffer prod(c_prod);

    {
        in0.wait_front(k_tiles);
        tile_regs_acquire();
        for (uint32_t k = 0; k < k_tiles; k += block_tiles) {
            in1.wait_front(block_tiles);
            for (uint32_t kk = 0; kk < block_tiles; ++kk) {
                matmul_block(c_in0, c_in1, k + kk, kk, 0, 0, 1, 1, 1);
            }
            in1.pop_front(block_tiles);
        }
        tile_regs_commit();
        interm.reserve_back(1);
        tile_regs_wait();
        pack_reconfig_data_format(c_interm);
        pack_tile(0, c_interm);
        tile_regs_release();
        interm.push_back(1);
        in0.pop_front(k_tiles);
    }
    {
        recip.wait_front(1);
        interm.wait_front(1);
        reconfig_data_format(c_interm, c_recip);
        pack_reconfig_data_format(c_prod);
        mul_bcast_cols_init(c_interm, c_recip);
        tile_regs_acquire();
        mul_tiles_bcast_cols(c_interm, c_recip, 0, 0, 0);
        tile_regs_commit();
        prod.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, c_prod);
        tile_regs_release();
        prod.push_back(1);
        interm.pop_front(1);
        recip.pop_front(1);
    }
    if constexpr (fold) {
        DataflowBuffer remote(c_remote);
        DataflowBuffer zero(c_zero);
        DataflowBuffer out(c_out);
        prod.wait_front(1);
        remote.wait_front(remote_tiles);
        zero.wait_front(1);
        add_init(c_prod, c_zero, true);
        reconfig_data_format(c_prod, c_zero);
        pack_reconfig_data_format(c_out);
        tile_regs_acquire();
        add_tiles(c_prod, c_zero, 0, 0, 0);
        for (uint32_t b = 0; b < remote_tiles; ++b) {
            add_tiles(c_remote, c_zero, b, 0, 0);
        }
        tile_regs_commit();
        out.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, c_out);
        tile_regs_release();
        out.push_back(1);
        prod.pop_front(1);
        remote.pop_front(remote_tiles);
        zero.pop_front(1);
    }
}
