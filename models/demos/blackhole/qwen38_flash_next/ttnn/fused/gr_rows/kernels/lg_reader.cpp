// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_rows lowrank_gate reader (P3). A core runs row tiles [first, first + rows) in sub-blocks of up to `mb` row tiles.
// Per sub-block: each row's gathered fp32 partials (devices x n_tiles, pages (d * row_tiles + r) * n_tiles + n of the
// [devices, 1, rows, n_tiles * 32] gather, one push per row, device-minor: CB tile n * devices + d); then per column
// group g (output columns c0 = g * group .. c0 + group): per branch b the up weight block (k_tiles x group tiles,
// pages k * flat_tiles + b * hidden_tiles + c0 + j, one push), then the sub-block's normalized tiles of the group
// (pages r * flat_tiles + b * hidden_tiles + c0 + j, CB tile (i * branches + b) * group + j, one push). The zero tile
// is generated once.
// Named compile-time args: cb_pg, cb_w, cb_nws, cb_zero, hidden_tiles, n_tiles, k_tiles, branches, row_tiles, group,
// mb, devices, sub_blocks, column_cores, sem_free, sem_landed. Compile-time args: TensorAccessorArgs of gathered partials, up weight, normalized, chained.
// Runtime args: 0 partials addr, 1 weight addr, 2 normalized addr, 3 first row tile, 4 row tiles, 5.. the column
// (column.h). Every core runs sub_blocks sub-blocks (empty ones too): the weight blocks are shared over the grid
// column, each core reading 1/column_cores of every block.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "column.h"

void kernel_main() {
    const uint32_t pg_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t nws_addr = get_arg_val<uint32_t>(2);
    const uint32_t first_row = get_arg_val<uint32_t>(3);
    const uint32_t rows = get_arg_val<uint32_t>(4);
    constexpr uint32_t cb_pg = get_named_compile_time_arg_val("cb_pg");
    constexpr uint32_t cb_w = get_named_compile_time_arg_val("cb_w");
    constexpr uint32_t cb_nws = get_named_compile_time_arg_val("cb_nws");
    constexpr uint32_t cb_zero = get_named_compile_time_arg_val("cb_zero");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t n_tiles = get_named_compile_time_arg_val("n_tiles");
    constexpr uint32_t k_tiles = get_named_compile_time_arg_val("k_tiles");
    constexpr uint32_t branches = get_named_compile_time_arg_val("branches");
    constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
    constexpr uint32_t group = get_named_compile_time_arg_val("group");
    constexpr uint32_t mb = get_named_compile_time_arg_val("mb");
    constexpr uint32_t devices = get_named_compile_time_arg_val("devices");
    constexpr uint32_t sub_blocks = get_named_compile_time_arg_val("sub_blocks");
    constexpr uint32_t column_cores = get_named_compile_time_arg_val("column_cores");
    constexpr uint32_t w_block = k_tiles * group;
    constexpr uint32_t flat_tiles = branches * hidden_tiles;
    constexpr uint32_t groups = hidden_tiles / group;
    static_assert(hidden_tiles % group == 0, "whole column groups");

    dataflow_kernel_lib::prepare_zero_tile<cb_zero>();

    constexpr auto pg_args = TensorAccessorArgs<0>();
    constexpr auto w_args = TensorAccessorArgs<pg_args.next_compile_time_args_offset()>();
    constexpr auto nws_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    const auto pg = TensorAccessor(pg_args, pg_addr);
    const auto weight = TensorAccessor(w_args, w_addr);
    const auto nws = TensorAccessor(nws_args, nws_addr);
    const uint32_t pg_bytes = get_tile_size(cb_pg);
    const uint32_t w_bytes = get_tile_size(cb_w);
    const uint32_t nws_bytes = get_tile_size(cb_nws);
    const Noc noc;
    GrColumn<column_cores> column;
    column.load(5, get_named_compile_time_arg_val("sem_free"), get_named_compile_time_arg_val("sem_landed"));
    const uint32_t piece_first = GrColumn<column_cores>::piece_first(column.self, w_block);
    const uint32_t piece_end = GrColumn<column_cores>::piece_first(column.self + 1, w_block);
    DataflowBuffer pg_cb(cb_pg);
    DataflowBuffer w_cb(cb_w);
    DataflowBuffer nws_cb(cb_nws);

    for (uint32_t s = 0; s < sub_blocks; ++s) {
        const uint32_t r0 = first_row + s * mb;
        const uint32_t m = s * mb >= rows ? 0 : (rows - s * mb < mb ? rows - s * mb : mb);
        for (uint32_t i = 0; i < m; ++i) {
            pg_cb.reserve_back(devices * n_tiles);
            for (uint32_t d = 0; d < devices; ++d) {
                for (uint32_t n = 0; n < n_tiles; ++n) {
                    noc.async_read(
                        pg,
                        pg_cb,
                        pg_bytes,
                        {.page_id = (d * row_tiles + r0 + i) * n_tiles + n},
                        {.offset_bytes = (n * devices + d) * pg_bytes});
                }
            }
            noc.async_read_barrier();
            pg_cb.push_back(devices * n_tiles);
        }
        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t c0 = g * group;
            for (uint32_t b = 0; b < branches; ++b) {
                w_cb.reserve_back(w_block);
                column.slot_reserved();
                const uint32_t slot_l1 = get_write_ptr(cb_w);
                for (uint32_t t = piece_first; t < piece_end; ++t) {
                    noc.async_read(
                        weight,
                        w_cb,
                        w_bytes,
                        {.page_id = (t / group) * flat_tiles + b * hidden_tiles + c0 + t % group},
                        {.offset_bytes = t * w_bytes});
                }
                noc.async_read_barrier();
                column.share(slot_l1 + piece_first * w_bytes, (piece_end - piece_first) * w_bytes);
                w_cb.push_back(w_block);
            }
            nws_cb.reserve_back(mb * branches * group);  // padded to the full block
            for (uint32_t i = 0; i < m; ++i) {
                for (uint32_t b = 0; b < branches; ++b) {
                    for (uint32_t j = 0; j < group; ++j) {
                        noc.async_read(
                            nws,
                            nws_cb,
                            nws_bytes,
                            {.page_id = (r0 + i) * flat_tiles + b * hidden_tiles + c0 + j},
                            {.offset_bytes = ((i * branches + b) * group + j) * nws_bytes});
                    }
                }
            }
            noc.async_read_barrier();
            nws_cb.push_back(mb * branches * group);
        }
    }
    column.finish();
}
