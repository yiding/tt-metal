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
// k_block, n_tiles, branches, mb, sub_blocks, column_cores, sem_free, sem_landed. Compile-time args: TensorAccessorArgs of stats, residual, gamma, weight, chained.
// Runtime args: 0 stats addr, 1 residual addr, 2 gamma addr, 3 weight addr, 4 first row tile, 5 row tiles,
// 6 scaler bits, 7 eps bits, 8.. the column (column.h). Every core runs sub_blocks sub-blocks (empty ones too): the
// weight blocks are shared over the grid column (column.h), each core reading 1/column_cores of every block.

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
#include "column.h"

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
    constexpr uint32_t sub_blocks = get_named_compile_time_arg_val("sub_blocks");
    constexpr uint32_t column_cores = get_named_compile_time_arg_val("column_cores");
    constexpr uint32_t w_block = k_block * n_tiles;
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
    GrColumn<column_cores> column;
    column.load(8, get_named_compile_time_arg_val("sem_free"), get_named_compile_time_arg_val("sem_landed"));
    const uint32_t piece_first = GrColumn<column_cores>::piece_first(column.self, w_block);
    const uint32_t piece_end = GrColumn<column_cores>::piece_first(column.self + 1, w_block);
    DataflowBuffer res_cb(cb_res);
    DataflowBuffer stats_cb(cb_stats);
    DataflowBuffer gamma_cb(cb_gamma);
    DataflowBuffer w_cb(cb_w);

    for (uint32_t s = 0; s < sub_blocks; ++s) {
        const uint32_t r0 = first_row + s * mb;
        const uint32_t m = s * mb >= rows ? 0 : (rows - s * mb < mb ? rows - s * mb : mb);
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
            // the column's weight block: this core's piece from DRAM, multicast to the column
            w_cb.reserve_back(w_block);
            column.slot_reserved();
            const uint32_t slot_l1 = get_write_ptr(cb_w);
            for (uint32_t t = piece_first; t < piece_end; ++t) {
                noc.async_read(
                    weight,
                    w_cb,
                    w_bytes,
                    {.page_id = (kb * k_block + t / n_tiles) * n_tiles + t % n_tiles},
                    {.offset_bytes = t * w_bytes});
            }
            gamma_cb.reserve_back(k_block);
            for (uint32_t i = 0; i < k_block; ++i) {
                noc.async_read(
                    gamma, gamma_cb, gamma_bytes, {.page_id = b * hidden_tiles + c0 + i}, {.offset_bytes = i * gamma_bytes});
            }
            // every row's residual tiles of the block in one push (padded to mb rows: the ring stays block-aligned)
            res_cb.reserve_back(mb * k_block);
            for (uint32_t i = 0; i < m; ++i) {
                const uint32_t first_page = (b * row_tiles + r0 + i) * hidden_tiles + c0;
                for (uint32_t t = 0; t < k_block; ++t) {
                    noc.async_read(
                        residual, res_cb, res_bytes, {.page_id = first_page + t}, {.offset_bytes = (i * k_block + t) * res_bytes});
                }
            }
            noc.async_read_barrier();
            column.share(slot_l1 + piece_first * w_bytes, (piece_end - piece_first) * w_bytes);
            w_cb.push_back(w_block);
            gamma_cb.push_back(k_block);
            res_cb.push_back(mb * k_block);
        }
    }
    column.finish();
}
