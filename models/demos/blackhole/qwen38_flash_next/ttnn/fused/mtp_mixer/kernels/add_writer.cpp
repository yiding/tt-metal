// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// mtp_mixer P2 add core writer: the output tiles (column-major: column c, branch b) to pages b * stride + first + c of
// the output TILE tensor ([1, branches, rows, N]: tile b * N/32 + n).
// Compile-time args: 0 out cb, 1 columns, 2 branches, 3 stride, 4.. TensorAccessorArgs of the output.
// Runtime args: 0 output addr, 1 first column.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t columns = get_compile_time_arg_val(1);
    constexpr uint32_t branches = get_compile_time_arg_val(2);
    constexpr uint32_t stride = get_compile_time_arg_val(3);
    constexpr auto args = TensorAccessorArgs<4>();
    const auto output = TensorAccessor(args, get_arg_val<uint32_t>(0));
    const uint32_t first = get_arg_val<uint32_t>(1);
    const Noc noc;
    DataflowBuffer out(cb_out);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    for (uint32_t c = 0; c < columns; ++c) {
        out.wait_front(branches);
        for (uint32_t b = 0; b < branches; ++b) {
            noc.async_write(out, output, tile_bytes, {.offset_bytes = b * tile_bytes}, {.page_id = b * stride + first + c});
        }
        noc.async_write_barrier();
        out.pop_front(branches);
    }
}
