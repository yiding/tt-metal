// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// selection_row (data movement only, one core per 256-column slice; the last slice also takes the 32 sentinel
// columns): sparse[i] = (((ids[i >> 2] << 2) + offsets[r][i]) & keep[i]) | fill[i] for i < 2048, (sentinel[i - 2048] &
// keep[i]) | fill[i] after, per row r.  uint32 ROW_MAJOR rows: ids [rows, 512], offsets [1, 2048] (shared by every
// row) or [>= rows, 2048] (row r for row r), sentinel [1, 32], keep / fill [>= rows, 2080], out [rows, 2080].
// CB 0 (cb_scratch): scratch (one 8 KB page).
// Compile-time args: TensorAccessorArgs ids, offsets, sentinel, keep, fill, out.
// Runtime args: 0-5 those addresses, 6 rows, 7 slice, 8 offset rows (1 or >= rows), 9 row_first, 10 row_step (this
// core's rows: row_first, row_first + row_step, ... below rows).
// PAGED (compile-time define; the unpaged program is unchanged): every finished value v other than 0xFFFFFFFF is a
// logical token row and becomes pt[r * table_step][v >> shift] * bs + (v & (bs - 1)), pt = the int32 ROW_MAJOR page
// table [1, 1, 32, max_blocks] (TensorAccessorArgs after out's); table_step 0 = every row reads table row 0 (the B=1
// chain, any row count), 1 = row r reads table row r (lanes, rows <= 32).  Extra runtime args: 11 page table address,
// 12 shift, 13 bs, 14 table_step.  The table row sits after the scratch, 64-byte aligned.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t ids_addr = get_arg_val<uint32_t>(0);
    const uint32_t offsets_addr = get_arg_val<uint32_t>(1);
    const uint32_t sentinel_addr = get_arg_val<uint32_t>(2);
    const uint32_t keep_addr = get_arg_val<uint32_t>(3);
    const uint32_t fill_addr = get_arg_val<uint32_t>(4);
    const uint32_t out_addr = get_arg_val<uint32_t>(5);
    const uint32_t rows = get_arg_val<uint32_t>(6);
    const uint32_t slice = get_arg_val<uint32_t>(7);
    const uint32_t offset_rows = get_arg_val<uint32_t>(8);
    const uint32_t row_first = get_arg_val<uint32_t>(9);
    const uint32_t row_step = get_arg_val<uint32_t>(10);
    constexpr uint32_t slice_columns = 256, slice_ids = slice_columns / 4, sentinel_columns = 32, last_slice = 7,
                       expanded_columns = 2048;
    constexpr uint32_t cb_scratch = 0;
    constexpr auto ids_args = TensorAccessorArgs<0>();
    constexpr auto offsets_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto sentinel_args = TensorAccessorArgs<offsets_args.next_compile_time_args_offset()>();
    constexpr auto keep_args = TensorAccessorArgs<sentinel_args.next_compile_time_args_offset()>();
    constexpr auto fill_args = TensorAccessorArgs<keep_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<fill_args.next_compile_time_args_offset()>();
    const auto ids = TensorAccessor(ids_args, ids_addr);
    const auto offsets = TensorAccessor(offsets_args, offsets_addr);
    const auto sentinel = TensorAccessor(sentinel_args, sentinel_addr);
    const auto keep = TensorAccessor(keep_args, keep_addr);
    const auto fill = TensorAccessor(fill_args, fill_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    const Noc noc;
#ifdef PAGED
    constexpr auto pt_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto pt = TensorAccessor(pt_args, get_arg_val<uint32_t>(11));
    const uint32_t shift = get_arg_val<uint32_t>(12);
    const uint32_t bs = get_arg_val<uint32_t>(13);
    const uint32_t table_step = get_arg_val<uint32_t>(14);
    uint32_t table_row_loaded = 0xFFFFFFFFu;
#endif

    const uint32_t columns = slice_columns + (slice == last_slice ? sentinel_columns : 0);
    const uint32_t first_column = slice * slice_columns;
    CircularBuffer(cb_scratch).reserve_back(1);
    // cb_scratch is reserved once and never pushed: the rows' inputs and the output row at fixed offsets
    const uint32_t scratch_l1 = CircularBuffer(cb_scratch).get_write_ptr();
    const CoreLocalMem<volatile uint32_t> ids_l1(scratch_l1);
    const CoreLocalMem<volatile uint32_t> offsets_l1(scratch_l1 + 256);
    const CoreLocalMem<volatile uint32_t> sentinel_l1(scratch_l1 + 256 + 1024);
    const CoreLocalMem<volatile uint32_t> keep_l1(scratch_l1 + 256 + 1024 + 128);
    const CoreLocalMem<volatile uint32_t> fill_l1(scratch_l1 + 256 + 1024 + 128 + 1152);
    const CoreLocalMem<volatile uint32_t> out_l1(scratch_l1 + 256 + 1024 + 128 + 2 * 1152);
#ifdef PAGED
    const uint32_t pt_l1_addr = (scratch_l1 + 256 + 1024 + 128 + 3 * 1152 + 63) & ~63u;
#endif

    if (offset_rows == 1) {
        noc.async_read(offsets, offsets_l1, slice_columns * 4, {.page_id = 0, .offset_bytes = first_column * 4}, {});
    }
    if (slice == last_slice) {
        noc.async_read(sentinel, sentinel_l1, sentinel_columns * 4, {.page_id = 0, .offset_bytes = 0}, {});
    }
    for (uint32_t r = row_first; r < rows; r += row_step) {
        if (offset_rows != 1) {
            noc.async_read(  // row r's offsets
                offsets,
                offsets_l1,
                slice_columns * 4,
                {.page_id = r, .offset_bytes = first_column * 4},
                {});
        }
        noc.async_read(ids, ids_l1, slice_ids * 4, {.page_id = r, .offset_bytes = slice * slice_ids * 4}, {});
        noc.async_read(keep, keep_l1, columns * 4, {.page_id = r, .offset_bytes = first_column * 4}, {});
        noc.async_read(fill, fill_l1, columns * 4, {.page_id = r, .offset_bytes = first_column * 4}, {});
#ifdef PAGED
        const uint32_t table_row = r * table_step;
        if (table_row != table_row_loaded) {
            noc.async_read(pt, CoreLocalMem<uint32_t>(pt_l1_addr), pt.get_aligned_page_size(), {.page_id = table_row}, {});
            table_row_loaded = table_row;
        }
#endif
        noc.async_read_barrier();
        invalidate_l1_cache();
        asm volatile("" ::: "memory");  // the plain loads below stay after the landed rows
        // plain (cached) loads of the landed rows, volatile word stores of the output row (the NoC write reads it)
        const uint32_t* ids_w = reinterpret_cast<const uint32_t*>(scratch_l1);
        const uint32_t* offsets_w = reinterpret_cast<const uint32_t*>(scratch_l1 + 256);
        const uint32_t* sentinel_w = reinterpret_cast<const uint32_t*>(scratch_l1 + 256 + 1024);
        const uint32_t* keep_w = reinterpret_cast<const uint32_t*>(scratch_l1 + 256 + 1024 + 128);
        const uint32_t* fill_w = reinterpret_cast<const uint32_t*>(scratch_l1 + 256 + 1024 + 128 + 1152);
        volatile uint32_t* out_w = reinterpret_cast<volatile uint32_t*>(scratch_l1 + 256 + 1024 + 128 + 2 * 1152);
#ifdef PAGED
        const uint32_t* pt_w = reinterpret_cast<const uint32_t*>(pt_l1_addr);
#endif
        constexpr uint32_t expanded = slice_columns;  // every slice starts below expanded_columns; the last adds the sentinel
        for (uint32_t q = 0; q < expanded / 4; ++q) {
            const uint32_t base = ids_w[q] << 2;
#pragma GCC unroll 4
            for (uint32_t u = 0; u < 4; ++u) {
                const uint32_t i = 4 * q + u;
#ifdef PAGED
                const uint32_t logical = ((base + offsets_w[i]) & keep_w[i]) | fill_w[i];
                out_w[i] = logical == 0xFFFFFFFFu ? logical : pt_w[logical >> shift] * bs + (logical & (bs - 1));
#else
                out_w[i] = ((base + offsets_w[i]) & keep_w[i]) | fill_w[i];
#endif
            }
        }
        for (uint32_t i = expanded; i < columns; ++i) {
            const uint32_t value = sentinel_w[i - expanded];
#ifdef PAGED
            const uint32_t logical = (value & keep_w[i]) | fill_w[i];
            out_w[i] = logical == 0xFFFFFFFFu ? logical : pt_w[logical >> shift] * bs + (logical & (bs - 1));
#else
            out_w[i] = (value & keep_w[i]) | fill_w[i];
#endif
        }
        noc.async_write(out_l1, out, columns * 4, {}, {.page_id = r, .offset_bytes = first_column * 4});
        noc.async_write_barrier();
    }
}
