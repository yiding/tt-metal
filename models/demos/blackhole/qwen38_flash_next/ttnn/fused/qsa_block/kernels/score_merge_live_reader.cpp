// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// score_merge (live form) reader: the merge of qsa_rows.score_pages_rows' gathered live pages only.
//
// Gathered: [1, 1, devices * R * P, 1024] bf16 ROW_MAJOR, device d's row r chunk c at page d * R * P + c * R + r (the
// page-major layout score_pages_rows writes, all-gathered along the pages); only the first L * R pages of each device's
// run are live, L = ceil(bound / 1024) (P for a bound of 0 or past the width, the top-k's fallback). Item i < L * R is
// (c, r) = (i / R, i % R); core k takes items k, k + cores, ... The count of this core's items goes to the compute
// (mailbox CB 5) and the live item total to the writer (mailbox CB 6); per item the devices' 2 KB pages, then the mask
// chunk, as score_merge_reader.cpp streams them.
// CBs: 0 device chunks (bf16, devices), 1 zero (bf16, 1), 2 mask (bf16, 1), 4 scratch (128 B), 5 / 6 mailboxes.
// Compile-time args: TensorAccessorArgs gathered, mask ([1, 1, >= R, W]), bound (uint32 [1, 1, 1, 1]).
// Runtime args: 0 gathered, 1 mask, 2 bound addresses, 3 rows R, 4 pages P, 5 this core's index, 6 cores.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "api/core_local_mem.h"
#include "tile_rows.h"

void kernel_main() {
    const uint32_t gathered_addr = get_arg_val<uint32_t>(0);
    const uint32_t mask_addr = get_arg_val<uint32_t>(1);
    const uint32_t bound_addr = get_arg_val<uint32_t>(2);
    const uint32_t rows = get_arg_val<uint32_t>(3);
    const uint32_t pages = get_arg_val<uint32_t>(4);
    const uint32_t core = get_arg_val<uint32_t>(5);
    const uint32_t cores = get_arg_val<uint32_t>(6);
#ifdef SCORE_MERGE_DEVICES
    constexpr uint32_t devices = SCORE_MERGE_DEVICES;
#else
    constexpr uint32_t devices = 4;
#endif
    constexpr uint32_t cb_in = 0, cb_zero = 1, cb_mask = 2, cb_scratch = 4, cb_count_c = 5, cb_count_w = 6;
    constexpr uint32_t chunk_bytes = tile_rows::tile_bytes, page_columns = 1024;
    constexpr auto gathered_args = TensorAccessorArgs<0>();
    constexpr auto mask_args = TensorAccessorArgs<gathered_args.next_compile_time_args_offset()>();
    constexpr auto bound_args = TensorAccessorArgs<mask_args.next_compile_time_args_offset()>();
    const auto gathered = TensorAccessor(gathered_args, gathered_addr);
    const auto mask = TensorAccessor(mask_args, mask_addr);
    const auto bound_acc = TensorAccessor(bound_args, bound_addr);
    const Noc noc;

    CircularBuffer scratch_cb(cb_scratch);
    scratch_cb.reserve_back(1);
    const uint32_t scratch = (scratch_cb.get_write_ptr() + 63) & ~63u;
    noc.async_read(bound_acc, CoreLocalMem<uint32_t>(scratch), bound_acc.get_aligned_page_size(), {.page_id = 0}, {});
    noc.async_read_barrier();
    invalidate_l1_cache();
    const uint32_t bound = CoreLocalMem<volatile uint32_t>(scratch)[0];
    const uint32_t width = pages * page_columns;
    const uint32_t live = (bound == 0 || bound > width) ? pages : (bound + page_columns - 1) / page_columns;
    const uint32_t items = live * rows;
    const uint32_t mine = items > core ? (items - core - 1) / cores + 1 : 0;

    CircularBuffer(cb_count_c).reserve_back(1);
    CoreLocalMem<volatile uint32_t>(CircularBuffer(cb_count_c).get_write_ptr())[0] = mine;
    CircularBuffer(cb_count_c).push_back(1);
    CircularBuffer(cb_count_w).reserve_back(1);
    CoreLocalMem<volatile uint32_t>(CircularBuffer(cb_count_w).get_write_ptr())[0] = items;
    CircularBuffer(cb_count_w).push_back(1);

    CircularBuffer(cb_zero).reserve_back(1);
    tile_rows::fill_words(CircularBuffer(cb_zero).get_write_ptr(), chunk_bytes / 4, 0);
    CircularBuffer(cb_zero).push_back(1);
    const uint32_t device_stride = rows * pages;
    for (uint32_t item = core; item < items; item += cores) {
        const uint32_t chunk = item / rows, r = item - chunk * rows;
        CircularBuffer(cb_in).reserve_back(devices);
        CircularBuffer(cb_mask).reserve_back(1);
        for (uint32_t d = 0; d < devices; ++d) {
            noc.async_read(
                gathered,
                CircularBuffer(cb_in),
                chunk_bytes,
                {.page_id = d * device_stride + item, .offset_bytes = 0},
                {.offset_bytes = d * chunk_bytes});
        }
        noc.async_read(
            mask, CircularBuffer(cb_mask), chunk_bytes, {.page_id = r, .offset_bytes = chunk * chunk_bytes}, {});
        noc.async_read_barrier();
        CircularBuffer(cb_in).push_back(devices);
        CircularBuffer(cb_mask).push_back(1);
    }
}
