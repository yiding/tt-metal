// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Per output tile (branch, column): the block tile `column`, the residual tile hidden_tiles * branch + column and the
// injection tile with its column `branch` copied into column 0 (rows 0..31), which the compute column-broadcasts.
// GR_WRITE_STAGED_INJECTION (set when a core has more than one unit: TP2 / TP1): the injection tile is read from DRAM
// once per core into cb_injection, copied whole into each of the coef_pages coefficient pages on their first use, and
// each unit then only writes column 0; the pages hold the same bytes as the per-unit read. Every core reading DRAM page
// 0 once per unit queued on one bank (lab note "q38fn fused dense"). Unset (TP4, one unit per core): one read per unit.
// Named compile-time args: cb_block, cb_res, cb_coef, hidden_tiles, branches (+ cb_injection, coef_pages when staged).
// Compile-time args: TensorAccessorArgs for block, residual, injection, chained from 0.
// Runtime args: 0 block addr, 1 residual addr, 2 injection addr, 3 first unit, 4 units; unit u = (column u / branches,
// branch u % branches).
// GR_WRITE_ROWS (more than one tile row: the 128-row chunk and the prefill slabs; named row_tiles, staged): unit u is
// tile row u / (branches * hidden_tiles) of the one-row unit u % (branches * hidden_tiles); the block page is
// row * hidden_tiles + column, the residual page (branch * row_tiles + row) * hidden_tiles + column and the injection
// page the row. The staged injection tile is re-read whenever a core's run crosses into the next tile row, and the
// coefficient pages are re-copied from it, so every unit sees the bytes the one-row program's read would give it.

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

#ifdef GR_WRITE_STAGED_INJECTION
    constexpr uint32_t cb_injection = get_named_compile_time_arg_val("cb_injection");
    constexpr uint32_t coef_pages = get_named_compile_time_arg_val("coef_pages");
    DataflowBuffer staged_tile(cb_injection);
    staged_tile.reserve_back(1);  // scratch for the whole program: never pushed
    const uint32_t staged_addr = staged_tile.get_write_ptr();
#ifdef GR_WRITE_ROWS
    noc.async_read(
        injection,
        staged_tile,
        tile_bytes,
        {.page_id = first_unit / (branches * hidden_tiles)},
        {.offset_bytes = 0});
#else
    noc.async_read(injection, staged_tile, tile_bytes, {.page_id = 0}, {.offset_bytes = 0});
#endif
    noc.async_read_barrier();
    const CoreLocalMem<volatile uint16_t> source_words(staged_addr);
#endif
#ifdef GR_WRITE_ROWS
    constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
    constexpr uint32_t row_units = branches * hidden_tiles;
    uint32_t staged_row = first_unit / row_units;
    uint32_t row_first_unit = first_unit;  // the first unit of this core's run in the staged row
#endif
    for (uint32_t u = first_unit; u < first_unit + units; ++u) {
#ifdef GR_WRITE_ROWS
        const uint32_t row = u / row_units;
        const uint32_t branch = (u % row_units) % branches;
        const uint32_t column = (u % row_units) / branches;
        if (row != staged_row) {
            noc.async_read(injection, staged_tile, tile_bytes, {.page_id = row}, {.offset_bytes = 0});
            noc.async_read_barrier();
            staged_row = row;
            row_first_unit = u;
        }
        const uint32_t block_page = row * hidden_tiles + column;
        const uint32_t residual_page = (branch * row_tiles + row) * hidden_tiles + column;
        const uint32_t fresh_unit = u - row_first_unit;
#else
        const uint32_t branch = u % branches;
        const uint32_t column = u / branches;
        const uint32_t block_page = column;
        const uint32_t residual_page = hidden_tiles * branch + column;
        const uint32_t fresh_unit = u - first_unit;
#endif
        block_tile.reserve_back(1);
        residual_tile.reserve_back(1);
        injection_tile.reserve_back(1);
        noc.async_read(block, block_tile, tile_bytes, {.page_id = block_page}, {.offset_bytes = 0});
        noc.async_read(residual, residual_tile, tile_bytes, {.page_id = residual_page}, {.offset_bytes = 0});
#ifdef GR_WRITE_STAGED_INJECTION
        if (fresh_unit < coef_pages) {  // each page of the coefficient CB once; later units rewrite column 0 only
            noc.async_read(
                CoreLocalMem<uint32_t>(staged_addr),
                CoreLocalMem<uint32_t>(injection_tile.get_write_ptr()),
                tile_bytes,
                {},
                {});
        }
#else
        noc.async_read(injection, injection_tile, tile_bytes, {.page_id = 0}, {.offset_bytes = 0});
#endif
        noc.async_read_barrier();
        // bf16 tile element (r, c) is 16-bit word (r >> 4) * 512 + (c >> 4) * 256 + (r & 15) * 16 + (c & 15)
        const CoreLocalMem<volatile uint16_t> injection_words(injection_tile.get_write_ptr());
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t row_start = (r >> 4) * 512 + (r & 15) * 16;
#ifdef GR_WRITE_STAGED_INJECTION
            injection_words[row_start] = source_words[row_start + branch];
#else
            injection_words[row_start] = injection_words[row_start + branch];
#endif
        }
        block_tile.push_back(1);
        residual_tile.push_back(1);
        injection_tile.push_back(1);
    }
}
