// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_rows write_stats writer (P1): per unit (row tile r) and branch b the new residual tiles to pages
// (b * row_tiles + r) * hidden_tiles + c of the [1, branches, rows, hidden] residual, then the branch's statistics
// tile to page b * row_tiles + r of the [1, branches, rows, 32] statistics.
// Named compile-time args: cb_out, cb_stats, hidden_tiles, branches, row_tiles. Compile-time args: TensorAccessorArgs
// of out, stats, chained from 0. Runtime args: 0 out addr, 1 stats addr, 2 first unit, 3 units.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t stats_addr = get_arg_val<uint32_t>(1);
    const uint32_t first_unit = get_arg_val<uint32_t>(2);
    const uint32_t units = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t cb_stats = get_named_compile_time_arg_val("cb_stats");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t branches = get_named_compile_time_arg_val("branches");
    constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
    constexpr uint32_t batch = get_named_compile_time_arg_val("batch");
    static_assert(hidden_tiles % batch == 0, "whole batches per branch row");
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr auto stats_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, out_addr);
    const auto stats = TensorAccessor(stats_args, stats_addr);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    const Noc noc;
    DataflowBuffer out_cb(cb_out);
    DataflowBuffer stats_cb(cb_stats);
    for (uint32_t r = first_unit; r < first_unit + units; ++r) {
        for (uint32_t b = 0; b < branches; ++b) {
            const uint32_t first_page = (b * row_tiles + r) * hidden_tiles;
            for (uint32_t c = 0; c < hidden_tiles; c += batch) {
                out_cb.wait_front(batch);
                for (uint32_t t = 0; t < batch; ++t) {
                    noc.async_write(out_cb, out, tile_bytes, {.offset_bytes = t * tile_bytes}, {.page_id = first_page + c + t});
                }
                noc.async_writes_flushed();
                out_cb.pop_front(batch);
            }
            stats_cb.wait_front(1);
            noc.async_write(stats_cb, stats, tile_bytes, {.offset_bytes = 0}, {.page_id = b * row_tiles + r});
            noc.async_writes_flushed();
            stats_cb.pop_front(1);
        }
    }
    noc.async_write_barrier();
}
