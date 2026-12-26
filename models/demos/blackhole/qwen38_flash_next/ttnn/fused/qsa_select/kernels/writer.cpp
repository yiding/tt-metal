// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_select writer: the binomial tree of topk_large_indices' writer (takes the children's survivors one after the
// other and sends this core's to its parent); on a row's first core the row's tokens and what comes after them.
// Compile-time args: TensorAccessorArgs page table, out. Common runtime args: their addresses. Runtime args:
// reader.cpp.
#include "api/dataflow/dataflow_api.h"
#include "common.h"

void kernel_main() {
    constexpr auto table_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    const auto table = TensorAccessor(table_args, get_common_arg_val<uint32_t>(0));
    const auto out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(1));
    const uint32_t row = get_arg_val<uint32_t>(0), split = get_arg_val<uint32_t>(1);
    const uint32_t landing = get_write_ptr(cb_landing);  // the same address on every core
    volatile tt_l1_ptr uint32_t* credit = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* data = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));

    cb_wait_front(cb_meta_w, 1);
    invalidate_l1_cache();
    const uint32_t position = *reinterpret_cast<volatile uint32_t*>(get_read_ptr(cb_meta_w));
    cb_pop_front(cb_meta_w, 1);
    const Work w = work_of(position, row, split);
    if (split >= w.active) {
        return;
    }
    const uint32_t context = position + row + 1, tail = 4 * w.complete, tails = context & 3;
    const uint32_t line = (get_write_ptr(cb_scratch_w) + 63) & ~63u;
    if (split == 0 && tails) {  // the page of the tokens after the last whole block
        noc_async_read(table.get_noc_addr(0, 4 * ((tail >> page_shift) & ~15u)), line, 64);
    }
    for (uint32_t child = 0; child < w.children; ++child) {
        cb_reserve_back(cb_landing, 2);
        const uint32_t x = get_arg_val<uint32_t>(4 + 2 * child), y = get_arg_val<uint32_t>(5 + 2 * child);
        noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(0)), 1);
        noc_semaphore_wait_min(data, child + 1);
        cb_push_back(cb_landing, 2);
    }
    if (split) {
        const uint32_t x = get_arg_val<uint32_t>(2), y = get_arg_val<uint32_t>(3);
        noc_semaphore_wait_min(credit, 1);
        cb_wait_front(cb_send, 2);
        // 512 scores and 512 block numbers: only the upper half of each tile
        noc_async_write(get_read_ptr(cb_send), get_noc_addr(x, y, landing), 2048);
        noc_async_write(get_read_ptr(cb_send) + 4096, get_noc_addr(x, y, landing + 4096), 2048);
        noc_async_write_barrier();
        cb_pop_front(cb_send, 2);
        noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(1)), 1);
        noc_async_atomic_barrier();
        return;
    }
    noc_async_read_barrier();
    cb_wait_front(cb_ids, 1);
    invalidate_l1_cache();
    uint32_t tail_row = 0;
    if (tails) {
        const uint32_t page = reinterpret_cast<const volatile uint32_t*>(line)[(tail >> page_shift) & 15];
        tail_row = (page << page_shift) + (tail & ((1u << page_shift) - 1));
    }
    // Slots from lo on: the tokens after the last whole block, then none. lo is 2048 from 2048 tokens of context on.
    const uint32_t tokens = get_read_ptr(cb_ids), end = get_write_ptr(cb_end);
    const uint32_t lo = w.complete < K ? tail : EXPANDED;
    auto fill = [&](uint32_t to, uint32_t from, uint32_t until) {
        volatile uint32_t* slot = reinterpret_cast<volatile uint32_t*>(to);
        for (uint32_t i = from; i < until; ++i) {
            *slot++ = i < lo + tails ? tail_row + i - lo : NONE;
        }
    };
    fill(tokens + 4 * lo, lo, EXPANDED);
    fill(end, EXPANDED, SLOTS);
    asm volatile("fence" ::: "memory");
    (void)*reinterpret_cast<volatile uint32_t*>(tokens + 4 * EXPANDED - 4);
    (void)*reinterpret_cast<volatile uint32_t*>(end + 4 * (SLOTS - EXPANDED) - 4);
    noc_async_write(tokens, out.get_noc_addr(row), 4 * EXPANDED);
    noc_async_write(end, out.get_noc_addr(row, 4 * EXPANDED), 4 * (SLOTS - EXPANDED));
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    cb_pop_front(cb_ids, 1);
}
