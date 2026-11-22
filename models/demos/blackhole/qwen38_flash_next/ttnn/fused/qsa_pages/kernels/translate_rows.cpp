// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// paged_rows (data movement only): logical token ids -> paged pool rows.  Each row of a uint32 ROW_MAJOR [1, 1, R, W]
// tensor is read into L1, every value v other than 0xFFFFFFFF becomes pt[table_row][v >> shift] * bs + (v & (bs - 1))
// (the sentinel kept), and the row is written to the output (same shape).  Core j of n takes rows j, j + n, ...
// Compile-time args: TensorAccessorArgs values, page table, out.
// Runtime args: 0 values, 1 page table, 2 out addresses, 3 rows, 4 table row, 5 shift, 6 bs, 7 core index, 8 core
// count, 9 row bytes (4 W), 10 W.
// CB 0: one 64-byte aligned region = the row buffer, then the page-table row.
// PER_ROW_TABLE (compile-time define, M4 W14b: the lanes' composed selection rows): row r reads table row r instead
// (the table argument unused).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t values_addr = get_arg_val<uint32_t>(0);
    const uint32_t pt_addr = get_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_arg_val<uint32_t>(2);
    const uint32_t rows = get_arg_val<uint32_t>(3);
    const uint32_t table_row = get_arg_val<uint32_t>(4);
    const uint32_t shift = get_arg_val<uint32_t>(5);
    const uint32_t bs = get_arg_val<uint32_t>(6);
    const uint32_t core = get_arg_val<uint32_t>(7);
    const uint32_t cores = get_arg_val<uint32_t>(8);
    const uint32_t row_bytes = get_arg_val<uint32_t>(9);
    const uint32_t width = get_arg_val<uint32_t>(10);
    constexpr uint32_t masked = 0xFFFFFFFFu;
    constexpr auto values_args = TensorAccessorArgs<0>();
    constexpr auto pt_args = TensorAccessorArgs<values_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<pt_args.next_compile_time_args_offset()>();
    const auto values = TensorAccessor(values_args, values_addr);
    const auto pt = TensorAccessor(pt_args, pt_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    const Noc noc;

    if (core >= rows) {
        return;
    }
    CircularBuffer(0).reserve_back(1);
    const uint32_t buffer = (CircularBuffer(0).get_write_ptr() + 63) & ~63u;
    const uint32_t pt_l1 = (buffer + row_bytes + 63) & ~63u;
#ifndef PER_ROW_TABLE
    noc.async_read(pt, CoreLocalMem<uint32_t>(pt_l1), pt.get_aligned_page_size(), {.page_id = table_row}, {});
    noc.async_read_barrier();
    invalidate_l1_cache();
#endif
    const CoreLocalMem<volatile uint32_t> table(pt_l1);
    const CoreLocalMem<volatile uint32_t> row(buffer);
    for (uint32_t r = core; r < rows; r += cores) {
#ifdef PER_ROW_TABLE
        noc.async_read(pt, CoreLocalMem<uint32_t>(pt_l1), pt.get_aligned_page_size(), {.page_id = r}, {});
#endif
        noc.async_read(values, CoreLocalMem<uint32_t>(buffer), row_bytes, {.page_id = r, .offset_bytes = 0}, {});
        noc.async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t i = 0; i < width; ++i) {
            const uint32_t v = row[i];
            if (v != masked) {
                row[i] = table[v >> shift] * bs + (v & (bs - 1));
            }
        }
        noc.async_write(CoreLocalMem<uint32_t>(buffer), out, row_bytes, {}, {.page_id = r, .offset_bytes = 0});
        noc.async_write_barrier();
    }
}
