// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The packed form (QWEN38_GR_WRITE_PACKED=1, at most 16 live rows): a core computes one tile that holds rows 0..15 of
// two branches of one column (the first branch in rows 0..15 of the tile, the next one in rows 16..31). Pushes that
// tile of the block (the same half twice) and of the residual, and the coefficients in column 0. Of the injection only
// the first injection_rows (8 or 16) rows of face 0 are read: the branches' columns of the rows the product runs over.
// Coefficients of rows injection_rows..15 are 0; the compute does not multiply those rows.
// Named compile-time args: cb_block, cb_res, cb_coef, cb_injection, hidden_tiles, branches, injection_rows.
// Compile-time args: TensorAccessorArgs for block, residual, injection, chained from 0.
// Runtime args: 0 block addr, 1 residual addr, 2 injection addr, 3 unit = (column unit / pairs, pair unit % pairs).

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t half_tile = 1024;  // faces 0 and 1 of a bf16 tile: rows 0..15

void kernel_main() {
    const uint32_t unit = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_block = get_named_compile_time_arg_val("cb_block");
    constexpr uint32_t cb_res = get_named_compile_time_arg_val("cb_res");
    constexpr uint32_t cb_coef = get_named_compile_time_arg_val("cb_coef");
    constexpr uint32_t cb_injection = get_named_compile_time_arg_val("cb_injection");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t branches = get_named_compile_time_arg_val("branches");
    constexpr uint32_t pairs = branches / 2;
    constexpr uint32_t rows = get_named_compile_time_arg_val("injection_rows");
    static_assert(branches % 2 == 0 && branches <= 16, "pairs of branches, whose columns sit in face 0");
    static_assert(rows == 8 || rows == 16, "whole DRAM bursts of face 0");
    constexpr auto block_args = TensorAccessorArgs<0>();
    constexpr auto residual_args = TensorAccessorArgs<block_args.next_compile_time_args_offset()>();
    constexpr auto injection_args = TensorAccessorArgs<residual_args.next_compile_time_args_offset()>();
    const auto block = TensorAccessor(block_args, get_arg_val<uint32_t>(0));
    const auto residual = TensorAccessor(residual_args, get_arg_val<uint32_t>(1));
    const auto injection = TensorAccessor(injection_args, get_arg_val<uint32_t>(2));
    const uint32_t branch = unit % pairs * 2, column = unit / pairs;

    const Noc noc;
    DataflowBuffer block_tile(cb_block), residual_tile(cb_res), coefficient(cb_coef), staged(cb_injection);
    block_tile.reserve_back(1);
    residual_tile.reserve_back(1);
    coefficient.reserve_back(1);
    staged.reserve_back(1);  // scratch: never pushed
    for (uint32_t i = 0; i < 2; ++i) {
        noc.async_read(block, block_tile, half_tile, {.page_id = column}, {.offset_bytes = i * half_tile});
    }
    for (uint32_t i = 0; i < 2; ++i) {
        noc.async_read(
            residual,
            residual_tile,
            half_tile,
            {.page_id = hidden_tiles * (branch + i) + column},
            {.offset_bytes = i * half_tile});
    }
    noc.async_read(injection, staged, rows * 32, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    block_tile.push_back(1);
    residual_tile.push_back(1);
    invalidate_l1_cache();
    const CoreLocalMem<volatile uint16_t> from(staged.get_write_ptr());
    const CoreLocalMem<volatile uint16_t> to(coefficient.get_write_ptr());
    // bf16 tile element (r, c < 16) is 16-bit word (r >> 4) * 512 + (r & 15) * 16 + c
    for (uint32_t i = 0; i < 2; ++i) {
#pragma GCC unroll 16
        for (uint32_t r = 0; r < 16; ++r) {
            to[i * 512 + r * 16] = r < rows ? from[r * 16 + branch + i] : 0;
        }
    }
    coefficient.push_back(1);
}
