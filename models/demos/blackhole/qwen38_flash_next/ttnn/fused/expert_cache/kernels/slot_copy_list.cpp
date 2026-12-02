// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// M5 C2 expert cache: slot_copy.cpp with its items in a device work list instead of the runtime args, so the program
// (and its runtime args) never change between uploads: the host writes the work list, then replays the same cached
// program. Work-list row `row` (uint32): [items, then per item (staging address, src first page, slot address, dst
// first page)], padded to the row width.
// Compile-time args: 0 run pages, 1 page bytes, 2 chunk bytes, 3 row bytes, then TensorAccessorArgs of staging, slot,
// work list.
// Runtime args: 0 work-list address, 1 row.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t cb_stage = 0;
}

void kernel_main() {
    constexpr uint32_t run_pages = get_compile_time_arg_val(0);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t chunk_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t run_bytes = run_pages * page_bytes;
    constexpr auto staging_args = TensorAccessorArgs<4>();
    constexpr auto slot_args = TensorAccessorArgs<staging_args.next_compile_time_args_offset()>();
    constexpr auto list_args = TensorAccessorArgs<slot_args.next_compile_time_args_offset()>();
    const auto list = TensorAccessor(list_args, get_arg_val<uint32_t>(0));
    const uint32_t row = get_arg_val<uint32_t>(1);

    CircularBuffer stage(cb_stage);
    stage.reserve_back(1);
    const uint32_t list_l1 = stage.get_write_ptr();
    const uint32_t buffers[2] = {list_l1 + row_bytes, list_l1 + row_bytes + chunk_bytes};
    noc_async_read(list.get_noc_addr(row), list_l1, row_bytes);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(list_l1);
    const uint32_t items = words[0];
    uint32_t which = 0;
    for (uint32_t i = 0; i < items; ++i) {
        const auto staging = TensorAccessor(staging_args, words[1 + 4 * i]);
        const uint64_t src = staging.get_noc_addr(words[2 + 4 * i]);
        const auto slot = TensorAccessor(slot_args, words[3 + 4 * i]);
        const uint64_t dst = slot.get_noc_addr(words[4 + 4 * i]);
        for (uint32_t at = 0; at < run_bytes; at += chunk_bytes) {
            const uint32_t size = run_bytes - at < chunk_bytes ? run_bytes - at : chunk_bytes;
            const uint32_t l1 = buffers[which];
            noc_async_writes_flushed();
            noc_async_read(src + at, l1, size);
            noc_async_read_barrier();
            noc_async_write(l1, dst + at, size);
            which ^= 1;
        }
    }
    noc_async_write_barrier();
}
