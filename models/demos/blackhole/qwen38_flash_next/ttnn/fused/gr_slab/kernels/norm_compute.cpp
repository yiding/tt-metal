// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_slab norm compute: gr_read's norm_compute.cpp (rmsnorm_post_allgather_metal2.cpp without gamma, then the SFPU
// product with the fp32 gamma/4 packed bf16) per slab unit (see norm_reader.cpp), the same LLK calls on every tile:
// the stats reduced against the AVG scaler, + eps, rsqrt; x * rsqrt packed bf16 in blocks of `block`, each block then
// multiplied by its gamma tiles. The gamma tiles stay in their CB for a core's run of units on one (branch, column
// block). CBs: 0 residual, 1 stats, 2 scaler, 3 eps (bf16), 4 gamma (fp32, col_tiles), 5 var, 6 rsqrt (fp32), 7 unit
// (bf16, block), 16 normalized (bf16). Compiled with a 32-bit dest and CBs 4 and 7 unpacked to it as fp32 (gr_read's).
// Runtime args: 0 first unit, 1 units.

#include <cstdint>

#define BCAST_LLKOP EltwiseBinaryType::ELWMUL
#define BCAST_DIM BroadcastType::COL

#include "api/compile_time_args.h"
#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/layernorm.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"

void kernel_main() {
    const uint32_t first_unit = get_arg_val<uint32_t>(0);
    const uint32_t units = get_arg_val<uint32_t>(1);
    constexpr uint32_t stats_tiles = get_named_compile_time_arg_val("stats_tiles");
    constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
    constexpr uint32_t col_tiles = get_named_compile_time_arg_val("col_tiles");
    constexpr uint32_t block = get_named_compile_time_arg_val("block");
    static_assert(block % 2 == 0 && col_tiles % block == 0, "pairs of tiles in blocks dividing the column block");
    constexpr uint32_t c_res = 0;
    constexpr uint32_t c_stats = 1;
    constexpr uint32_t c_scaler = 2;
    constexpr uint32_t c_eps = 3;
    constexpr uint32_t c_gamma = 4;
    constexpr uint32_t c_var = 5;
    constexpr uint32_t c_recip = 6;
    constexpr uint32_t c_unit = 7;
    constexpr uint32_t c_out = 16;

    compute_kernel_hw_startup(c_res, c_res, c_var);
    DataflowBuffer res(c_res);
    DataflowBuffer scaler(c_scaler);
    DataflowBuffer eps(c_eps);
    DataflowBuffer gamma(c_gamma);
    DataflowBuffer var(c_var);
    DataflowBuffer recip(c_recip);
    DataflowBuffer unit(c_unit);
    DataflowBuffer out(c_out);

    scaler.wait_front(1);
    eps.wait_front(1);
    uint32_t gamma_block = 0xFFFFFFFF;
    for (uint32_t u = first_unit; u < first_unit + units; ++u) {
        const uint32_t branch_block = u / row_tiles;
        if (branch_block != gamma_block) {
            if (gamma_block != 0xFFFFFFFF) {
                gamma.pop_front(col_tiles);
            }
            gamma.wait_front(col_tiles);
            gamma_block = branch_block;
        }

        compute_kernel_lib::reduce<PoolType::AVG, ReduceDim::REDUCE_ROW, c_stats, c_scaler, c_var>(
            compute_kernel_lib::ReduceInputBlockShape::row(stats_tiles));

        var.wait_front(1);
        recip.reserve_back(1);
        reconfig_data_format(c_var, c_eps);
        pack_reconfig_data_format(c_recip);
        add_init(c_var, c_eps);
        tile_regs_acquire();
        tile_regs_wait();
        add_tiles(c_var, c_eps, 0, 0, 0);
        rsqrt_tile_init();
        rsqrt_tile(0);
        pack_tile(0, c_recip);
        tile_regs_commit();
        tile_regs_release();
        recip.push_back(1);
        var.pop_front(1);

        recip.wait_front(1);
        for (uint32_t wt = 0; wt < col_tiles; wt += block) {
            reconfig_data_format(c_res, c_recip);
            pack_reconfig_data_format(c_unit);
            mul_bcast_cols_init(c_res, c_recip);
            res.wait_front(block);
            unit.reserve_back(block);
            tile_regs_acquire();
            tile_regs_wait();
            for (uint32_t i = 0; i < block; ++i) {
                mul_tiles_bcast_cols(c_res, c_recip, i, 0, i);
                pack_tile(i, c_unit);
            }
            tile_regs_commit();
            tile_regs_release();
            unit.push_back(block);
            res.pop_front(block);

            // unit (bf16) * gamma/4 (fp32) on the SFPU, both unpacked to the 32-bit dest, packed bf16.
            unit.wait_front(block);
            pack_reconfig_data_format(c_out);
            mul_binary_tile_init();
            for (uint32_t i = 0; i < block; i += 2) {
                out.reserve_back(2);
                tile_regs_acquire();
                reconfig_data_format_srca(c_unit);
                copy_init(c_unit);
                copy_tile(c_unit, i, 0);
                copy_tile(c_unit, i + 1, 2);
                reconfig_data_format_srca(c_gamma);
                copy_init(c_gamma);
                copy_tile(c_gamma, wt + i, 1);
                mul_binary_tile<true>(0, 1, 0);
                copy_tile(c_gamma, wt + i + 1, 3);
                mul_binary_tile<true>(2, 3, 2);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, c_out);
                pack_tile(2, c_out);
                tile_regs_release();
                out.push_back(2);
            }
            unit.pop_front(block);
        }
        recip.pop_front(1);
    }
    if (gamma_block != 0xFFFFFFFF) {
        gamma.pop_front(col_tiles);
    }
    scaler.pop_front(1);
    eps.pop_front(1);
}
