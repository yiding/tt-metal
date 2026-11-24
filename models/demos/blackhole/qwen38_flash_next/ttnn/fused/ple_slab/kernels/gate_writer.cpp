// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// ple_slab gate writer: unit u's local_tiles gated tiles (CB 16, bf16) to pages u * local_tiles + c of the branch-major
// gated rows [1, 4, rows, 2560 / TP] (unit u = branch-major tile row u). Named compile-time args: local_tiles.
// Compile-time args: TensorAccessorArgs of the output. Runtime args: 0 out addr, 1 first unit, 2 units.
#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t local_tiles = get_named_compile_time_arg_val("local_tiles");
    constexpr uint32_t cb_out = 16, bf16_tile_bytes = 2048;
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0));
    const uint32_t first_unit = get_arg_val<uint32_t>(1);
    const uint32_t units = get_arg_val<uint32_t>(2);
    const Noc noc;
    DataflowBuffer out_cb(cb_out);
    for (uint32_t u = first_unit; u < first_unit + units; ++u) {
        for (uint32_t c = 0; c < local_tiles; ++c) {
            out_cb.wait_front(1);
            noc.async_write(out_cb, out, bf16_tile_bytes, {.offset_bytes = 0}, {.page_id = u * local_tiles + c});
            noc.async_writes_flushed();
            out_cb.pop_front(1);
        }
    }
    noc.async_write_barrier();
}
