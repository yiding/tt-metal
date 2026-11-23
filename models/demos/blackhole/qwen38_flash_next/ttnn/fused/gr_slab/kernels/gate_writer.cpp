// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_slab gate writer: unit u's block tile to page u of the [1, 1, rows, hidden] block rows (unit u = (row tile
// u / hidden_tiles, column u % hidden_tiles): the page order). Named compile-time args: cb_out. Compile-time args:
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
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, out_addr);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    const Noc noc;
    DataflowBuffer out_cb(cb_out);
    for (uint32_t u = first_unit; u < first_unit + units; ++u) {
        out_cb.wait_front(1);
        noc.async_write(out_cb, out, tile_bytes, {.offset_bytes = 0}, {.page_id = u});
        noc.async_writes_flushed();
        out_cb.pop_front(1);
    }
    noc.async_write_barrier();
}
