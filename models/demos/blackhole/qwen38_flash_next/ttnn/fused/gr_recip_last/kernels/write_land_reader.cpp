// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The write cores' reader of ttnn/fused/gr_recip_last's gr_write_front form (D4): ttnn/fused/gr_write's staged reader
// (one-row form) with every unit's reads issued at once behind one barrier. Unit u (first..first+units) is (column
// u / branches, branch u % branches); page i of cb_block / cb_res / cb_coef is unit first + i: the block tile
// `column`, the residual tile hidden_tiles * branch + column, and the injection tile (read once into cb_injection,
// copied whole) with its column `branch` copied into column 0 (rows 0..31). Every page holds the bytes gr_write's
// reader gives that unit (its later coefficient pages only rewrite column 0 over a whole copy), so the compute's
// output is bitwise gr_write's. Each CB must hold `units` pages.
// Named compile-time args: cb_block, cb_res, cb_coef, cb_injection, hidden_tiles, branches.
// Compile-time args: TensorAccessorArgs for block, residual, injection, chained from 0.
// Runtime args: 0 block addr, 1 residual addr, 2 injection addr, 3 first unit, 4 units.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t block_addr = get_arg_val<uint32_t>(0);
    const uint32_t residual_addr = get_arg_val<uint32_t>(1);
    const uint32_t injection_addr = get_arg_val<uint32_t>(2);
    const uint32_t first_unit = get_arg_val<uint32_t>(3);
    const uint32_t units = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_block = get_named_compile_time_arg_val("cb_block");
    constexpr uint32_t cb_res = get_named_compile_time_arg_val("cb_res");
    constexpr uint32_t cb_coef = get_named_compile_time_arg_val("cb_coef");
    constexpr uint32_t cb_injection = get_named_compile_time_arg_val("cb_injection");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t branches = get_named_compile_time_arg_val("branches");
    constexpr auto block_args = TensorAccessorArgs<0>();
    constexpr auto residual_args = TensorAccessorArgs<block_args.next_compile_time_args_offset()>();
    constexpr auto injection_args = TensorAccessorArgs<residual_args.next_compile_time_args_offset()>();

    const auto block = TensorAccessor(block_args, block_addr);
    const auto residual = TensorAccessor(residual_args, residual_addr);
    const auto injection = TensorAccessor(injection_args, injection_addr);
    const uint32_t tile_bytes = get_tile_size(cb_block);
    const Noc noc;
    DataflowBuffer block_tile(cb_block);
    DataflowBuffer residual_tile(cb_res);
    DataflowBuffer injection_tile(cb_coef);
    DataflowBuffer staged_tile(cb_injection);

    staged_tile.reserve_back(1);  // scratch for the whole program: never pushed
    const uint32_t staged_addr = staged_tile.get_write_ptr();
    block_tile.reserve_back(units);
    residual_tile.reserve_back(units);
    injection_tile.reserve_back(units);
    noc.async_read(injection, staged_tile, tile_bytes, {.page_id = 0}, {.offset_bytes = 0});
    for (uint32_t i = 0; i < units; ++i) {
        const uint32_t u = first_unit + i;
        const uint32_t branch = u % branches, column = u / branches;
        noc.async_read(block, block_tile, tile_bytes, {.page_id = column}, {.offset_bytes = i * tile_bytes});
        noc.async_read(
            residual,
            residual_tile,
            tile_bytes,
            {.page_id = hidden_tiles * branch + column},
            {.offset_bytes = i * tile_bytes});
    }
    noc.async_read_barrier();
    const uint32_t coef_base = injection_tile.get_write_ptr();
    for (uint32_t i = 0; i < units; ++i) {
        const CoreLocalMem<uint32_t> page(coef_base + i * tile_bytes);
        noc.async_read(CoreLocalMem<uint32_t>(staged_addr), page, tile_bytes, {}, {});
    }
    noc.async_read_barrier();
    const CoreLocalMem<volatile uint16_t> source_words(staged_addr);
    for (uint32_t i = 0; i < units; ++i) {
        const uint32_t branch = (first_unit + i) % branches;
        // bf16 tile element (r, c) is 16-bit word (r >> 4) * 512 + (c >> 4) * 256 + (r & 15) * 16 + (c & 15)
        const CoreLocalMem<volatile uint16_t> injection_words(coef_base + i * tile_bytes);
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t row_start = (r >> 4) * 512 + (r & 15) * 16;
            injection_words[row_start] = source_words[row_start + branch];
        }
    }
    block_tile.push_back(units);
    residual_tile.push_back(units);
    injection_tile.push_back(units);
}
