// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The packed form's writer (packed_compute.cpp): the second half of this core's logits tiles; then a leaf sends its two
// sorted tiles to the merge core (leaf 0), which writes the indices, the lower halves of the words of cb_top2.
// Runtime args: logits_addr, indices_addr, first logits tile, token_mask, leaf, the merge core's NoC x and y, then
// packed_dataflow.h's shard args.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "packed_dataflow.h"

void kernel_main() {
    const uint32_t logits_addr = get_arg_val<uint32_t>(0);
    const uint32_t indices_addr = get_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(2);
    const uint32_t tokens = get_arg_val<uint32_t>(3);
    const uint32_t leaf = get_arg_val<uint32_t>(4);
    const uint32_t merge_x = get_arg_val<uint32_t>(5);
    const uint32_t merge_y = get_arg_val<uint32_t>(6);
    constexpr uint32_t cb_second = get_named_compile_time_arg_val("cb_second");
    constexpr uint32_t cb_sorted = get_named_compile_time_arg_val("cb_sorted");
    constexpr uint32_t cb_others = get_named_compile_time_arg_val("cb_others");
    constexpr uint32_t cb_top2 = get_named_compile_time_arg_val("cb_top2");
    constexpr uint32_t cb_which = get_named_compile_time_arg_val("cb_which");
    constexpr uint32_t half = get_named_compile_time_arg_val("half");
    constexpr auto logits_args = TensorAccessorArgs<0>();
    constexpr auto indices_args = TensorAccessorArgs<logits_args.next_compile_time_args_offset()>();
    const auto logits = TensorAccessor(logits_args, logits_addr);

    cb_reserve_back(cb_second, half);
    read_logits<7>(logits, logits_addr, first + half, half, get_write_ptr(cb_second));
    cb_push_back(cb_second, half);

    if (leaf != 0) {
        cb_wait_front(cb_sorted, 2);
        // this core's own (unused) cb_others: the CB sits at one address on every core of the tree
        const uint32_t place = get_write_ptr(cb_others) + (leaf - 1) * 2 * 4096;
        noc_async_write(get_read_ptr(cb_sorted), get_noc_addr(merge_x, merge_y, place), 2 * 4096);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(merge_x, merge_y, get_semaphore(get_named_compile_time_arg_val("sem_id"))), 1);
        noc_async_atomic_barrier();
        cb_pop_front(cb_sorted, 2);
        return;
    }
    write_lines<0>(cb_top2, cb_which, tokens, TensorAccessor(indices_args, indices_addr));
}
