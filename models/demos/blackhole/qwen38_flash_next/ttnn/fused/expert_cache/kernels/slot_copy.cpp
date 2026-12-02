// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// M5 C2 expert cache: experts staged in a small weight tensor copied into their slots of a cache weight tensor
// (both HEIGHT_SHARDED over the same DRAM banks, a bank's shard = its experts' runs back to back, one run per expert).
// Work item i of this core: run bytes from page (bank * staged + j) * run_pages of the staging tensor at the item's
// staging address to page (bank * width + s) * run_pages of the slot tensor at the item's slot address (every staging
// tensor has one spec, every slot tensor another), through two L1 chunk buffers. DRAM to DRAM; nothing else reads the slot meanwhile
// (the host's ordering).
// Compile-time args: 0 run pages, 1 page bytes, 2 chunk bytes, then TensorAccessorArgs of staging, slot.
// Runtime args: 0 items, then per item (staging address, src first page, slot address, dst first page); the list is
// padded to a fixed capacity so the program's shape never changes (one cached program).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t cb_stage = 0;
}

void kernel_main() {
    constexpr uint32_t run_pages = get_compile_time_arg_val(0);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t chunk_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t run_bytes = run_pages * page_bytes;
    constexpr auto staging_args = TensorAccessorArgs<3>();
    constexpr auto slot_args = TensorAccessorArgs<staging_args.next_compile_time_args_offset()>();
    const uint32_t items = get_arg_val<uint32_t>(0);

    CircularBuffer stage(cb_stage);
    stage.reserve_back(1);
    const uint32_t buffers[2] = {stage.get_write_ptr(), stage.get_write_ptr() + chunk_bytes};
    uint32_t which = 0;
    for (uint32_t i = 0; i < items; ++i) {
        const auto staging = TensorAccessor(staging_args, get_arg_val<uint32_t>(1 + 4 * i));
        const uint64_t src = staging.get_noc_addr(get_arg_val<uint32_t>(2 + 4 * i));
        const auto slot = TensorAccessor(slot_args, get_arg_val<uint32_t>(3 + 4 * i));
        const uint64_t dst = slot.get_noc_addr(get_arg_val<uint32_t>(4 + 4 * i));
        for (uint32_t at = 0; at < run_bytes; at += chunk_bytes) {
            const uint32_t size = run_bytes - at < chunk_bytes ? run_bytes - at : chunk_bytes;
            const uint32_t l1 = buffers[which];
            // the write that last used this buffer (two chunks ago) must have left it
            noc_async_writes_flushed();
            noc_async_read(src + at, l1, size);
            noc_async_read_barrier();
            noc_async_write(l1, dst + at, size);
            which ^= 1;
        }
    }
    noc_async_write_barrier();
}
