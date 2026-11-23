// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_slab gate reader. Unit u = (row tile u / hidden_tiles, column u % hidden_tiles): the four branches' up tiles
// (page row * flat_tiles + branch * hidden_tiles + column of the flat [1, 1, rows, branches * hidden] up projection)
// in one push, then the normalized tiles of the same pages in one push. The zero tile is generated once.
// Named compile-time args: cb_up, cb_nws, cb_zero, hidden_tiles, flat_tiles, branches. Compile-time args:
// TensorAccessorArgs of up, normalized, chained from 0. Runtime args: 0 up addr, 1 normalized addr, 2 first unit,
// 3 units.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"

void kernel_main() {
    const uint32_t up_addr = get_arg_val<uint32_t>(0);
    const uint32_t nws_addr = get_arg_val<uint32_t>(1);
    const uint32_t first_unit = get_arg_val<uint32_t>(2);
    const uint32_t units = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_up = get_named_compile_time_arg_val("cb_up");
    constexpr uint32_t cb_nws = get_named_compile_time_arg_val("cb_nws");
    constexpr uint32_t cb_zero = get_named_compile_time_arg_val("cb_zero");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t flat_tiles = get_named_compile_time_arg_val("flat_tiles");
    constexpr uint32_t branches = get_named_compile_time_arg_val("branches");

    dataflow_kernel_lib::prepare_zero_tile<cb_zero>();

    constexpr auto up_args = TensorAccessorArgs<0>();
    constexpr auto nws_args = TensorAccessorArgs<up_args.next_compile_time_args_offset()>();
    const auto up = TensorAccessor(up_args, up_addr);
    const auto nws = TensorAccessor(nws_args, nws_addr);
    const uint32_t tile_bytes = get_tile_size(cb_up);
    const Noc noc;
    DataflowBuffer up_cb(cb_up);
    DataflowBuffer nws_cb(cb_nws);
    for (uint32_t u = first_unit; u < first_unit + units; ++u) {
        const uint32_t first_page = (u / hidden_tiles) * flat_tiles + u % hidden_tiles;
        up_cb.reserve_back(branches);
        nws_cb.reserve_back(branches);
        for (uint32_t b = 0; b < branches; ++b) {
            noc.async_read(
                up, up_cb, tile_bytes, {.page_id = first_page + b * hidden_tiles}, {.offset_bytes = b * tile_bytes});
        }
        for (uint32_t b = 0; b < branches; ++b) {
            noc.async_read(
                nws, nws_cb, tile_bytes, {.page_id = first_page + b * hidden_tiles}, {.offset_bytes = b * tile_bytes});
        }
        noc.async_read_barrier();
        up_cb.push_back(branches);
        nws_cb.push_back(branches);
    }
}
