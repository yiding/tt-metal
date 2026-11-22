// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// pool_blocks state copy (data movement only): the raw bytes of a DRAM-interleaved tensor ("state", its pages in
// page-id order from page page0 of the run) to or from consecutive rows of the paged KV pool [1, 1, NB * bs, W]
// (ROW_MAJOR bf16, row_bytes = 2 W).  Pool row r of the run = state bytes [row_bytes r, min(row_bytes (r + 1), total)).
// A state page of P bytes is read or written whole when P <= row_bytes (row_bytes a multiple of P), and in row-sized
// slices of the page when P is a multiple of row_bytes.  A unit is 32 pool rows; core j of n takes the units j, j + n.
// Default direction state -> pool; STATE_FROM_POOL reverses it.
// Compile-time args: TensorAccessorArgs state, pool.
// Runtime args: 0 state, 1 pool addresses, 2 total bytes, 3 state page of the run's first byte, 4 state page bytes,
// 5 pool row of the run's first row, 6 core index, 7 core count, 8 row bytes.  CB 0: one 64-byte aligned 32-row buffer.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t state_addr = get_arg_val<uint32_t>(0);
    const uint32_t pool_addr = get_arg_val<uint32_t>(1);
    const uint32_t total = get_arg_val<uint32_t>(2);
    const uint32_t page0 = get_arg_val<uint32_t>(3);
    const uint32_t page_bytes = get_arg_val<uint32_t>(4);
    const uint32_t row0 = get_arg_val<uint32_t>(5);
    const uint32_t core = get_arg_val<uint32_t>(6);
    const uint32_t cores = get_arg_val<uint32_t>(7);
    const uint32_t row_bytes = get_arg_val<uint32_t>(8);
    constexpr uint32_t group_rows = 32;
    const uint32_t group_bytes = group_rows * row_bytes;
    constexpr auto state_args = TensorAccessorArgs<0>();
    constexpr auto pool_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
    const auto state = TensorAccessor(state_args, state_addr);
    const auto pool = TensorAccessor(pool_args, pool_addr);
    const Noc noc;

    const uint32_t groups = (total + group_bytes - 1) / group_bytes;
    if (core >= groups) {
        return;
    }
    CircularBuffer(0).reserve_back(1);
    const uint32_t buffer = (CircularBuffer(0).get_write_ptr() + 63) & ~63u;
    const uint32_t seg_bytes = page_bytes < row_bytes ? page_bytes : row_bytes;
    for (uint32_t g = core; g < groups; g += cores) {
        const uint32_t begin = g * group_bytes;
        const uint32_t end = begin + group_bytes < total ? begin + group_bytes : total;
#ifdef STATE_FROM_POOL
        for (uint32_t pos = begin; pos < end; pos += row_bytes) {
            const uint32_t bytes = end - pos < row_bytes ? end - pos : row_bytes;
            noc.async_read(
                pool, CoreLocalMem<uint32_t>(buffer + (pos - begin)), bytes, {.page_id = row0 + pos / row_bytes}, {});
        }
        noc.async_read_barrier();
        for (uint32_t pos = begin; pos < end; pos += seg_bytes) {
            noc.async_write(
                CoreLocalMem<uint32_t>(buffer + (pos - begin)),
                state,
                seg_bytes,
                {},
                {.page_id = page0 + pos / page_bytes, .offset_bytes = pos % page_bytes});
        }
        noc.async_write_barrier();
#else
        for (uint32_t pos = begin; pos < end; pos += seg_bytes) {
            noc.async_read(
                state,
                CoreLocalMem<uint32_t>(buffer + (pos - begin)),
                seg_bytes,
                {.page_id = page0 + pos / page_bytes, .offset_bytes = pos % page_bytes},
                {});
        }
        noc.async_read_barrier();
        for (uint32_t pos = begin; pos < end; pos += row_bytes) {
            const uint32_t bytes = end - pos < row_bytes ? end - pos : row_bytes;
            noc.async_write(
                CoreLocalMem<uint32_t>(buffer + (pos - begin)), pool, bytes, {}, {.page_id = row0 + pos / row_bytes});
        }
        noc.async_write_barrier();
#endif
    }
}
