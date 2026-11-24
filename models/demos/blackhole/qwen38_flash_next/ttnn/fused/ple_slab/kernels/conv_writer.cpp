// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// ple_slab conv writer: unit u (see conv_reader.cpp) -> page (b * row_tiles + m) * local_tiles + c of the injected
// branch-major slab. Injected units (m < inject_tiles) take the compute's tile (CB 20); the others (a padded slab's
// row blocks past its real rows, which the chain does not inject) copy the residual tile through CB 21.
// Named compile-time args: local_tiles, row_tiles. Compile-time args: TensorAccessorArgs of out, residual.
// Runtime args: 0 out, 1 residual addresses, 2 first unit, 3 units, 4 inject_tiles.
#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t local_tiles = get_named_compile_time_arg_val("local_tiles");
    constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
    constexpr uint32_t cb_out = 20, cb_pass = 21, bf16_tile_bytes = 2048;
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr auto residual_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0));
    const auto residual = TensorAccessor(residual_args, get_arg_val<uint32_t>(1));
    const uint32_t first_unit = get_arg_val<uint32_t>(2);
    const uint32_t units = get_arg_val<uint32_t>(3);
    const uint32_t inject_tiles = get_arg_val<uint32_t>(4);
    const Noc noc;
    DataflowBuffer out_cb(cb_out), pass_cb(cb_pass);
    for (uint32_t u = first_unit; u < first_unit + units; ++u) {
        const uint32_t m = u % row_tiles;
        const uint32_t bc = u / row_tiles;
        const uint32_t b = bc / local_tiles, c = bc % local_tiles;
        const uint32_t page = (b * row_tiles + m) * local_tiles + c;
        if (m < inject_tiles) {
            out_cb.wait_front(1);
            noc.async_write(out_cb, out, bf16_tile_bytes, {.offset_bytes = 0}, {.page_id = page});
            noc.async_writes_flushed();
            out_cb.pop_front(1);
        } else {
            pass_cb.reserve_back(1);
            noc.async_read(residual, pass_cb, bf16_tile_bytes, {.page_id = page, .offset_bytes = 0}, {.offset_bytes = 0});
            noc.async_read_barrier();
            noc.async_write(pass_cb, out, bf16_tile_bytes, {.offset_bytes = 0}, {.page_id = page});
            noc.async_write_barrier();
        }
    }
    noc.async_write_barrier();
}
