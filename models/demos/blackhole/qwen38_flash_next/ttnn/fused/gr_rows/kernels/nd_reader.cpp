// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_rows norm_down reader (P2). A core runs row tiles [first, first + rows) in sub-blocks of up to `mb` row tiles.
// Per sub-block: the gathered statistics of every (row, branch) (stats_tiles per push, row-major then branch), then
// per K block kb (k_block tiles of one branch b = kb / blocks_per_branch, columns c0 = (kb % blocks_per_branch) *
// k_block): the K block's weight rows (k_block x n_tiles tiles, one push; issued first so they land while the compute
// normalizes), the gamma/4 tiles of (b, c0..), and each row's residual tiles (b, r, c0..) in pushes of k_block.
// The AVG scaler (bf16 1/H) and the eps column scalar are generated once (gr_slab.norm's reader).
// Named compile-time args: cb_res, cb_stats, cb_scaler, cb_eps, cb_gamma, cb_w, hidden_tiles, stats_tiles, row_tiles,
// k_block, n_tiles, branches, mb. Compile-time args: TensorAccessorArgs of stats, residual, gamma, weight, chained.
// Runtime args: 0 stats addr, 1 residual addr, 2 gamma addr, 3 weight addr, 4 first row tile, 5 row tiles,
// 6 scaler bits, 7 eps bits.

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
    const uint32_t weight_addr = get_arg_val<uint32_t>(3);
    const uint32_t first_row = get_arg_val<uint32_t>(4);
    const uint32_t rows = get_arg_val<uint32_t>(5);
    const uint32_t scaler_bits = get_arg_val<uint32_t>(6);
    const uint32_t eps_bits = get_arg_val<uint32_t>(7);

    constexpr uint32_t cb_res = get_named_compile_time_arg_val("cb_res");
    constexpr uint32_t cb_stats = get_named_compile_time_arg_val("cb_stats");
    constexpr uint32_t cb_scaler = get_named_compile_time_arg_val("cb_scaler");
    constexpr uint32_t cb_eps = get_named_compile_time_arg_val("cb_eps");
    constexpr uint32_t cb_gamma = get_named_compile_time_arg_val("cb_gamma");
    constexpr uint32_t cb_w = get_named_compile_time_arg_val("cb_w");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t stats_tiles = get_named_compile_time_arg_val("stats_tiles");
    constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
    constexpr uint32_t k_block = get_named_compile_time_arg_val("k_block");
    constexpr uint32_t n_tiles = get_named_compile_time_arg_val("n_tiles");
    constexpr uint32_t branches = get_named_compile_time_arg_val("branches");
    constexpr uint32_t mb = get_named_compile_time_arg_val("mb");
    constexpr uint32_t blocks_per_branch = hidden_tiles / k_block;
    constexpr uint32_t k_blocks = branches * blocks_per_branch;
    static_assert(hidden_tiles % k_block == 0, "K blocks stay inside one branch");

    dataflow_kernel_lib::prepare_reduce_scaler<cb_scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(
        __builtin_bit_cast(float, scaler_bits));
    generate_bcast_col_scalar(CircularBuffer(cb_eps), eps_bits);

    constexpr auto stats_args = TensorAccessorArgs<0>();
    constexpr auto residual_args = TensorAccessorArgs<stats_args.next_compile_time_args_offset()>();
    constexpr auto gamma_args = TensorAccessorArgs<residual_args.next_compile_time_args_offset()>();
    constexpr auto weight_args = TensorAccessorArgs<gamma_args.next_compile_time_args_offset()>();
    const auto stats = TensorAccessor(stats_args, stats_addr);
    const auto residual = TensorAccessor(residual_args, residual_addr);
    const auto gamma = TensorAccessor(gamma_args, gamma_addr);
    const auto weight = TensorAccessor(weight_args, weight_addr);
    const uint32_t res_bytes = get_tile_size(cb_res);
    const uint32_t stats_bytes = get_tile_size(cb_stats);
    const uint32_t gamma_bytes = get_tile_size(cb_gamma);
    const uint32_t w_bytes = get_tile_size(cb_w);
    const Noc noc;
    DataflowBuffer res_cb(cb_res);
    DataflowBuffer stats_cb(cb_stats);
    DataflowBuffer gamma_cb(cb_gamma);
    DataflowBuffer w_cb(cb_w);

    for (uint32_t r0 = first_row; r0 < first_row + rows; r0 += mb) {
        const uint32_t m = (first_row + rows - r0) < mb ? (first_row + rows - r0) : mb;
        for (uint32_t i = 0; i < m; ++i) {
            for (uint32_t b = 0; b < branches; ++b) {
                stats_cb.reserve_back(stats_tiles);
                for (uint32_t s = 0; s < stats_tiles; ++s) {
                    noc.async_read(
                        stats,
                        stats_cb,
                        stats_bytes,
                        {.page_id = (b * row_tiles + r0 + i) * stats_tiles + s},
                        {.offset_bytes = s * stats_bytes});
                }
                noc.async_read_barrier();
                stats_cb.push_back(stats_tiles);
            }
        }
        for (uint32_t kb = 0; kb < k_blocks; ++kb) {
            const uint32_t b = kb / blocks_per_branch;
            const uint32_t c0 = (kb % blocks_per_branch) * k_block;
            w_cb.reserve_back(k_block * n_tiles);
            for (uint32_t k = 0; k < k_block; ++k) {
                for (uint32_t n = 0; n < n_tiles; ++n) {
                    noc.async_read(
                        weight,
                        w_cb,
                        w_bytes,
                        {.page_id = (kb * k_block + k) * n_tiles + n},
                        {.offset_bytes = (k * n_tiles + n) * w_bytes});
                }
            }
            gamma_cb.reserve_back(k_block);
            for (uint32_t i = 0; i < k_block; ++i) {
                noc.async_read(
                    gamma, gamma_cb, gamma_bytes, {.page_id = b * hidden_tiles + c0 + i}, {.offset_bytes = i * gamma_bytes});
            }
            noc.async_read_barrier();
            w_cb.push_back(k_block * n_tiles);
            gamma_cb.push_back(k_block);
            for (uint32_t i = 0; i < m; ++i) {
                res_cb.reserve_back(k_block);
                const uint32_t first_page = (b * row_tiles + r0 + i) * hidden_tiles + c0;
                for (uint32_t t = 0; t < k_block; ++t) {
                    noc.async_read(residual, res_cb, res_bytes, {.page_id = first_page + t}, {.offset_bytes = t * res_bytes});
                }
                noc.async_read_barrier();
                res_cb.push_back(k_block);
            }
        }
    }
}
