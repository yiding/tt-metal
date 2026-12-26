// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_select reader: the position for all three kernels, then of each of this core's chunks of 512 blocks the scores of
// both devices, and once the pages of the cache that the chunks are in.
// Compile-time args: TensorAccessorArgs gathered, position, page table. Common runtime args: their addresses.
// Runtime args (all three kernels): 0 row, 1 split, 2-3 the parent's NoC x, y, 4-15 the children's.
#include "api/dataflow/dataflow_api.h"
#include "common.h"

void kernel_main() {
    constexpr auto gathered_args = TensorAccessorArgs<0>();
    constexpr auto position_args = TensorAccessorArgs<gathered_args.next_compile_time_args_offset()>();
    constexpr auto table_args = TensorAccessorArgs<position_args.next_compile_time_args_offset()>();
    const auto gathered = TensorAccessor(gathered_args, get_common_arg_val<uint32_t>(0));
    const auto position_of = TensorAccessor(position_args, get_common_arg_val<uint32_t>(1));
    const auto table = TensorAccessor(table_args, get_common_arg_val<uint32_t>(2));
    const uint32_t row = get_arg_val<uint32_t>(0), split = get_arg_val<uint32_t>(1);

    const uint32_t scratch = (get_write_ptr(cb_scratch) + 63) & ~63u, lines = scratch + 64;
    noc_async_read(position_of.get_noc_addr(0), scratch, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t position = *reinterpret_cast<volatile uint32_t*>(scratch);
    for (uint32_t cb : {cb_meta, cb_meta_w}) {
        cb_reserve_back(cb, 1);
        *reinterpret_cast<volatile uint32_t*>(get_write_ptr(cb)) = position;
        cb_push_back(cb, 1);
    }
    const Work w = work_of(position, row, split);
    if (split >= w.active) {
        return;
    }
    const uint32_t first = w.mine.first_chunk, chunks = w.mine.num_chunks;
    // the table's entries of these chunks, at most 16: one or two lines of 64 bytes
    constexpr uint32_t page_chunks_shift = page_shift - chunk_shift, page_chunks_mask = (1u << page_chunks_shift) - 1;
    const uint32_t line = (first >> page_chunks_shift) & ~15u;
    const uint32_t last_entry = (first + chunks - 1) >> page_chunks_shift;
    noc_async_read(table.get_noc_addr(0, 4 * line), lines, last_entry >= line + 16 ? 128 : 64);
    for (uint32_t i = 0; i < chunks; ++i) {
        const uint32_t chunk = first + i;
        cb_reserve_back(cb_halves, 2);
        const uint32_t to = get_write_ptr(cb_halves);
        for (uint32_t d = 0; d < 2; ++d) {
            const uint32_t page = d * rows * (width / 1024) + (chunk >> 1) * rows + row;
            noc_async_read(gathered.get_noc_addr(page, (chunk & 1) * 1024), to + d * 2048, 1024);
        }
        noc_async_read_barrier();
        cb_push_back(cb_halves, 2);
        if (i == 0) {
            // What the block numbers of each chunk gain, so that they become those in the cache. Bit 31 marks a block
            // that has moved (compute.cpp, to_pages).
            invalidate_l1_cache();
            cb_reserve_back(cb_table, 1);
            volatile uint32_t* gain = reinterpret_cast<volatile uint32_t*>(get_write_ptr(cb_table));
            const volatile uint32_t* entries = reinterpret_cast<const volatile uint32_t*>(lines);
            for (uint32_t c = 0; c < chunks; ++c) {
                const uint32_t from = first + c;
                const uint32_t in_cache =
                    (entries[(from >> page_chunks_shift) - line] << page_chunks_shift) + (from & page_chunks_mask);
                gain[c] = (in_cache - from) * K + (chunks > 1 ? 1u << 31 : 0);
            }
            cb_push_back(cb_table, 1);
        }
    }
}
