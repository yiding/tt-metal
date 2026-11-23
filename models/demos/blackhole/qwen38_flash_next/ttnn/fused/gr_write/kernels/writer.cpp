// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Output tile of unit u (branch u % branches, column u / branches) -> page hidden_tiles * branch + column.
// Named compile-time args: cb_out, hidden_tiles, branches.  Compile-time args: TensorAccessorArgs(output) from 0.
// Runtime args: 0 output addr, 1 first unit, 2 units.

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
    constexpr uint32_t branches = get_named_compile_time_arg_val("branches");
    constexpr auto out_args = TensorAccessorArgs<0>();

    const auto out = TensorAccessor(out_args, out_addr);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    const Noc noc;
    DataflowBuffer out_tile(cb_out);
#ifdef GR_WRITE_ROWS
    // GR_WRITE_ROWS: unit u is tile row u / (branches * hidden_tiles) (see the reader); page (branch * row_tiles + row)
    // * hidden_tiles + column of the [1, branches, 32 row_tiles, hidden] output.
    constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
    constexpr uint32_t row_units = branches * hidden_tiles;
#endif
    for (uint32_t u = first_unit; u < first_unit + units; ++u) {
        out_tile.wait_front(1);
#ifdef GR_WRITE_ROWS
        const uint32_t row = u / row_units, unit = u % row_units;
        const uint32_t page = ((unit % branches) * row_tiles + row) * hidden_tiles + unit / branches;
#else
        const uint32_t page = hidden_tiles * (u % branches) + u / branches;
#endif
        noc.async_write(out_tile, out, tile_bytes, {.offset_bytes = 0}, {.page_id = page});
        noc.async_write_barrier();
        out_tile.pop_front(1);
    }
}
