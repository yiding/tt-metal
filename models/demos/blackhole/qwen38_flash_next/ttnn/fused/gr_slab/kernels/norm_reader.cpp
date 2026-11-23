// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_slab norm reader. Unit u of the slab: row tile r = u % row_tiles of branch b = (u / row_tiles) / col_blocks,
// columns [k * col_tiles, (k + 1) * col_tiles) with k = (u / row_tiles) % col_blocks. Per unit: the branch's gathered
// stats tiles (stats_tiles, one push), then the residual tiles in pushes of `block`; the gamma/4 tiles of (b, k) are read
// (one push of col_tiles) whenever a core's run enters a new (b, k). The AVG scaler (bf16, row 0 of every face) and the
// eps column scalar are generated once, as gr_read's reader does.
// Named compile-time args: cb_res, cb_stats, cb_scaler, cb_eps, cb_gamma, hidden_tiles, stats_tiles, row_tiles,
// col_tiles, col_blocks, block. Compile-time args: TensorAccessorArgs of stats, residual, gamma, chained from 0.
// Runtime args: 0 stats addr, 1 residual addr, 2 gamma addr, 3 first unit, 4 units, 5 scaler bits, 6 eps bits.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "ttnn/kernel/dataflow/generate_bcast_scalar.hpp"

void kernel_main() {
    const uint32_t stats_addr = get_arg_val<uint32_t>(0);
    const uint32_t residual_addr = get_arg_val<uint32_t>(1);
    const uint32_t gamma_addr = get_arg_val<uint32_t>(2);
    const uint32_t first_unit = get_arg_val<uint32_t>(3);
    const uint32_t units = get_arg_val<uint32_t>(4);
    const uint32_t scaler_bits = get_arg_val<uint32_t>(5);
    const uint32_t eps_bits = get_arg_val<uint32_t>(6);

    constexpr uint32_t cb_res = get_named_compile_time_arg_val("cb_res");
    constexpr uint32_t cb_stats = get_named_compile_time_arg_val("cb_stats");
    constexpr uint32_t cb_scaler = get_named_compile_time_arg_val("cb_scaler");
    constexpr uint32_t cb_eps = get_named_compile_time_arg_val("cb_eps");
    constexpr uint32_t cb_gamma = get_named_compile_time_arg_val("cb_gamma");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t stats_tiles = get_named_compile_time_arg_val("stats_tiles");
    constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
    constexpr uint32_t col_tiles = get_named_compile_time_arg_val("col_tiles");
    constexpr uint32_t col_blocks = get_named_compile_time_arg_val("col_blocks");
    constexpr uint32_t block = get_named_compile_time_arg_val("block");
    static_assert(col_tiles % block == 0, "the residual pushes divide the column block");

    dataflow_kernel_lib::prepare_reduce_scaler<cb_scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(
        __builtin_bit_cast(float, scaler_bits));
    generate_bcast_col_scalar(CircularBuffer(cb_eps), eps_bits);

    constexpr auto stats_args = TensorAccessorArgs<0>();
    constexpr auto residual_args = TensorAccessorArgs<stats_args.next_compile_time_args_offset()>();
    constexpr auto gamma_args = TensorAccessorArgs<residual_args.next_compile_time_args_offset()>();
    const auto stats = TensorAccessor(stats_args, stats_addr);
    const auto residual = TensorAccessor(residual_args, residual_addr);
    const auto gamma = TensorAccessor(gamma_args, gamma_addr);
    const uint32_t res_bytes = get_tile_size(cb_res);
    const uint32_t stats_bytes = get_tile_size(cb_stats);
    const uint32_t gamma_bytes = get_tile_size(cb_gamma);
    const Noc noc;
    DataflowBuffer res_cb(cb_res);
    DataflowBuffer stats_cb(cb_stats);
    DataflowBuffer gamma_cb(cb_gamma);

    uint32_t gamma_block = 0xFFFFFFFF;
    for (uint32_t u = first_unit; u < first_unit + units; ++u) {
        const uint32_t row = u % row_tiles;
        const uint32_t branch_block = u / row_tiles;
        const uint32_t branch = branch_block / col_blocks;
        const uint32_t col0 = (branch_block % col_blocks) * col_tiles;
        if (branch_block != gamma_block) {
            gamma_cb.reserve_back(col_tiles);
            for (uint32_t i = 0; i < col_tiles; ++i) {
                noc.async_read(
                    gamma,
                    gamma_cb,
                    gamma_bytes,
                    {.page_id = branch * hidden_tiles + col0 + i},
                    {.offset_bytes = i * gamma_bytes});
            }
            noc.async_read_barrier();
            gamma_cb.push_back(col_tiles);
            gamma_block = branch_block;
        }
        const uint32_t branch_row = branch * row_tiles + row;
        stats_cb.reserve_back(stats_tiles);
        for (uint32_t s = 0; s < stats_tiles; ++s) {
            noc.async_read(
                stats, stats_cb, stats_bytes, {.page_id = branch_row * stats_tiles + s}, {.offset_bytes = s * stats_bytes});
        }
        noc.async_read_barrier();
        stats_cb.push_back(stats_tiles);
        for (uint32_t c = 0; c < col_tiles; c += block) {
            res_cb.reserve_back(block);
            for (uint32_t i = 0; i < block; ++i) {
                noc.async_read(
                    residual,
                    res_cb,
                    res_bytes,
                    {.page_id = branch_row * hidden_tiles + col0 + c + i},
                    {.offset_bytes = i * res_bytes});
            }
            noc.async_read_barrier();
            res_cb.push_back(block);
        }
    }
}
