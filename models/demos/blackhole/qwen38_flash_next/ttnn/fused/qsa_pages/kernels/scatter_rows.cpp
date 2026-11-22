// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// kv_page_scatter (data movement only): 32-row groups of a ROW_MAJOR bf16 source [1, 1, S, W] into the paged KV pool
// [1, 1, NB * bs, W] (W = KV_ROW_WIDTH: row_bytes = 2 W).  Source row src_row0 + t (t < 32 * groups) lands at the pool
// row of logical row d = P + t through one page-table row: pt[table_row][d >> shift] * bs + (d & (bs - 1)).  bs is a
// power of two >= 32 and P a multiple of 32, so a group never crosses a page; a write that straddles pages is split at
// the page boundary by construction.  Core j of n takes groups j, j + n, ...
// Compile-time args: TensorAccessorArgs src, pool, page table (+ position under DEVICE_POSITION).
// Runtime args: 0 src, 1 pool, 2 page table addresses, 3 groups, 4 table row, 5 shift, 6 bs, 7 core index, 8 core
// count, 9 source row offset (a multiple of 32), 10 row bytes, 11 P (host value; ignored under DEVICE_POSITION),
// DEVICE_POSITION: 12 position scalar address (UINT32 [1, 1, 1, 1] ROW_MAJOR, read on device: trace safe).
// CB 0: one 64-byte aligned region = the 32-row group buffer, the page-table row, the position slot.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t pool_addr = get_arg_val<uint32_t>(1);
    const uint32_t pt_addr = get_arg_val<uint32_t>(2);
    const uint32_t groups = get_arg_val<uint32_t>(3);
    const uint32_t table_row = get_arg_val<uint32_t>(4);
    const uint32_t shift = get_arg_val<uint32_t>(5);
    const uint32_t bs = get_arg_val<uint32_t>(6);
    const uint32_t core = get_arg_val<uint32_t>(7);
    const uint32_t cores = get_arg_val<uint32_t>(8);
    const uint32_t src_row0 = get_arg_val<uint32_t>(9);
    const uint32_t row_bytes = get_arg_val<uint32_t>(10);
    constexpr uint32_t group_rows = 32;
    constexpr auto src_args = TensorAccessorArgs<0>();
    constexpr auto pool_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr auto pt_args = TensorAccessorArgs<pool_args.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(src_args, src_addr);
    const auto pool = TensorAccessor(pool_args, pool_addr);
    const auto pt = TensorAccessor(pt_args, pt_addr);
    const Noc noc;

    if (core >= groups) {
        return;
    }
    CircularBuffer(0).reserve_back(1);
    const uint32_t buffer = (CircularBuffer(0).get_write_ptr() + 63) & ~63u;
    const uint32_t pt_l1 = buffer + group_rows * row_bytes;
    const uint32_t pt_bytes = pt.get_aligned_page_size();
    noc.async_read(pt, CoreLocalMem<uint32_t>(pt_l1), pt_bytes, {.page_id = table_row}, {});
#ifdef DEVICE_POSITION
    constexpr auto pos_args = TensorAccessorArgs<pt_args.next_compile_time_args_offset()>();
    const auto position = TensorAccessor(pos_args, get_arg_val<uint32_t>(12));
    const uint32_t pos_l1 = (pt_l1 + pt_bytes + 63) & ~63u;
    noc.async_read(position, CoreLocalMem<uint32_t>(pos_l1), position.get_aligned_page_size(), {.page_id = 0}, {});
#endif
    noc.async_read_barrier();
    invalidate_l1_cache();
#ifdef DEVICE_POSITION
    const uint32_t start = CoreLocalMem<volatile uint32_t>(pos_l1)[0];
#else
    const uint32_t start = get_arg_val<uint32_t>(11);
#endif
    const CoreLocalMem<volatile uint32_t> table(pt_l1);
    for (uint32_t g = core; g < groups; g += cores) {
        const uint32_t t0 = g * group_rows;
        const uint32_t d0 = start + t0;
        const uint32_t dst0 = table[d0 >> shift] * bs + (d0 & (bs - 1));
        for (uint32_t k = 0; k < group_rows; ++k) {
            noc.async_read(
                src,
                CoreLocalMem<uint32_t>(buffer + k * row_bytes),
                row_bytes,
                {.page_id = src_row0 + t0 + k, .offset_bytes = 0},
                {});
        }
        noc.async_read_barrier();
        for (uint32_t k = 0; k < group_rows; ++k) {
            noc.async_write(
                CoreLocalMem<uint32_t>(buffer + k * row_bytes),
                pool,
                row_bytes,
                {},
                {.page_id = dst0 + k, .offset_bytes = 0});
        }
        noc.async_write_barrier();
    }
}
