// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The packed form's reader (packed_compute.cpp): the first half of this core's logits tiles; on the merge core (leaf 0)
// then the other leaves' tiles, and the scores, which are the upper halves of the words of cb_top.
// Runtime args: logits_addr, scores_addr, first logits tile, token_mask, leaf, then packed_dataflow.h's shard args.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "packed_dataflow.h"

void kernel_main() {
    const uint32_t logits_addr = get_arg_val<uint32_t>(0);
    const uint32_t scores_addr = get_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(2);
    const uint32_t tokens = get_arg_val<uint32_t>(3);
    const uint32_t leaf = get_arg_val<uint32_t>(4);
    constexpr uint32_t cb_first = get_named_compile_time_arg_val("cb_first");
    constexpr uint32_t cb_others = get_named_compile_time_arg_val("cb_others");
    constexpr uint32_t cb_top = get_named_compile_time_arg_val("cb_top");
    constexpr uint32_t cb_scores = get_named_compile_time_arg_val("cb_scores");
    constexpr uint32_t half = get_named_compile_time_arg_val("half");
    constexpr uint32_t others = get_named_compile_time_arg_val("others");
    constexpr auto logits_args = TensorAccessorArgs<0>();
    constexpr auto scores_args = TensorAccessorArgs<logits_args.next_compile_time_args_offset()>();
    const auto logits = TensorAccessor(logits_args, logits_addr);

    cb_reserve_back(cb_first, half);
    read_logits<5>(logits, logits_addr, first, half, get_write_ptr(cb_first));
    cb_push_back(cb_first, half);
    if (leaf != 0) {
        return;
    }

    // the leaves' writers write these tiles and then increment the semaphore
    cb_reserve_back(cb_others, 2 * others);
    volatile tt_l1_ptr uint32_t* semaphore =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(get_named_compile_time_arg_val("sem_id")));
    noc_semaphore_wait(semaphore, others);
    noc_semaphore_set(semaphore, 0);
    cb_push_back(cb_others, 2 * others);

    write_lines<16>(cb_top, cb_scores, tokens, TensorAccessor(scores_args, scores_addr));
}
