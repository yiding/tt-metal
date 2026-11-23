// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_slab norm writer: unit u's normalized tiles (see norm_reader.cpp), two per push, to the flat [1, 1, rows,
// branches * hidden] output: page row * flat_tiles + branch * hidden_tiles + column.
// Named compile-time args: cb_out, hidden_tiles, flat_tiles, row_tiles, col_tiles, col_blocks. Compile-time args:
// TensorAccessorArgs of the output. Runtime args: 0 out addr, 1 first unit, 2 units.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t first_unit = get_arg_val<uint32_t>(1);
    const uint32_t units = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t flat_tiles = get_named_compile_time_arg_val("flat_tiles");
    constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
    constexpr uint32_t col_tiles = get_named_compile_time_arg_val("col_tiles");
    constexpr uint32_t col_blocks = get_named_compile_time_arg_val("col_blocks");
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, out_addr);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    const Noc noc;
    DataflowBuffer out_cb(cb_out);
    for (uint32_t u = first_unit; u < first_unit + units; ++u) {
        const uint32_t row = u % row_tiles;
        const uint32_t branch_block = u / row_tiles;
        const uint32_t first_page =
            row * flat_tiles + (branch_block / col_blocks) * hidden_tiles + (branch_block % col_blocks) * col_tiles;
        for (uint32_t c = 0; c < col_tiles; c += 2) {
            out_cb.wait_front(2);
            noc.async_write(out_cb, out, tile_bytes, {.offset_bytes = 0}, {.page_id = first_page + c});
            noc.async_write(out_cb, out, tile_bytes, {.offset_bytes = tile_bytes}, {.page_id = first_page + c + 1});
            noc.async_writes_flushed();
            out_cb.pop_front(2);
        }
    }
    noc.async_write_barrier();
}
