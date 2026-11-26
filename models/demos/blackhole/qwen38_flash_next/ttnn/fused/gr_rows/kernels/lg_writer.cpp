// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_rows lowrank_gate writer (P3). Per sub-block of m <= mb row tiles: each row's injection tile (page r of the
// [1, 1, rows, branches] injection), then per column group the block-row tiles in (row, column) order (pages
// r * hidden_tiles + c0 + j of [1, 1, rows, hidden]).
// With `signal` (T7, the block rows' all-gather riding in the program: fused/line_gather), after column group g's writes
// landed the writer raises group g's ready semaphore (ready_sem + g) of every transport core once (empty cores too), so
// the transport sends group g while the cores compute group g + 1.
// Named compile-time args: cb_inj, cb_out, hidden_tiles, group, mb, sub_blocks, signal, ready_sem. Compile-time args:
// TensorAccessorArgs of injection, block rows, chained. Runtime args: 0 injection addr, 1 block addr, 2 first row tile,
// 3 row tiles; with `signal`: 4 transport cores N, 5.. their NoC (x, y).

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "api/semaphore.h"

void kernel_main() {
    const uint32_t inj_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t first_row = get_arg_val<uint32_t>(2);
    const uint32_t rows = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_inj = get_named_compile_time_arg_val("cb_inj");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t group = get_named_compile_time_arg_val("group");
    constexpr uint32_t mb = get_named_compile_time_arg_val("mb");
    constexpr uint32_t sub_blocks = get_named_compile_time_arg_val("sub_blocks");
    constexpr uint32_t signal = get_named_compile_time_arg_val("signal");
    constexpr uint32_t ready_sem = get_named_compile_time_arg_val("ready_sem");
    constexpr uint32_t groups = hidden_tiles / group;
    constexpr auto inj_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<inj_args.next_compile_time_args_offset()>();
    const auto inj = TensorAccessor(inj_args, inj_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    const Noc noc;
    DataflowBuffer inj_cb(cb_inj);
    DataflowBuffer out_cb(cb_out);
    for (uint32_t s = 0; s < sub_blocks; ++s) {
        const uint32_t r0 = first_row + s * mb;
        const uint32_t m = s * mb >= rows ? 0 : (rows - s * mb < mb ? rows - s * mb : mb);
        for (uint32_t i = 0; i < m; ++i) {
            inj_cb.wait_front(1);
            noc.async_write(inj_cb, inj, tile_bytes, {.offset_bytes = 0}, {.page_id = r0 + i});
            noc.async_writes_flushed();
            inj_cb.pop_front(1);
        }
        for (uint32_t g = 0; g < groups; ++g) {
            for (uint32_t i = 0; i < m; ++i) {
                out_cb.wait_front(group);
                for (uint32_t j = 0; j < group; ++j) {
                    noc.async_write(
                        out_cb,
                        out,
                        tile_bytes,
                        {.offset_bytes = j * tile_bytes},
                        {.page_id = (r0 + i) * hidden_tiles + g * group + j});
                }
                noc.async_writes_flushed();
                out_cb.pop_front(group);
            }
            if constexpr (signal != 0) {
                noc.async_write_barrier();  // the group's block tiles landed before the transport reads them
                const uint32_t transports = get_arg_val<uint32_t>(4);
                Semaphore<> ready(ready_sem + g);
                for (uint32_t k = 0; k < transports; ++k) {
                    ready.up(noc, get_arg_val<uint32_t>(5 + 2 * k), get_arg_val<uint32_t>(6 + 2 * k), 1);
                }
            }
        }
    }
    noc.async_write_barrier();
}
