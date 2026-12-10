// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_rows score_pages_rows: the live 1024-column pages of the first R local score rows, page-major, plus their count.
//
// The indexer's local scores [1, 1, >= R, W] bf16 ROW_MAJOR (one page per row) -> paged [1, 1, R * P, 1024] with row r's
// chunk c at page c * R + r (P = W / 1024), for the chunks c < L only, L = ceil(bound / 1024) live chunks of the block
// top-k's device search bound (the whole row, L = P, for a bound of 0 or past W: the top-k's own fallback). The live
// pages are thus the prefix of L * R pages, which this program writes as one uint32 into `count` (the all_gather's
// valid_pages_tensor). Pages past the prefix are left unwritten. Every core reads the bound and takes the items
// core, core + cores, ... of the prefix; core 0 writes the count.
//
// Compile-time args: TensorAccessorArgs scores, paged, bound, count.
// Runtime args: 0 scores, 1 paged, 2 bound, 3 count addresses, 4 rows R, 5 pages P, 6 this core's index, 7 cores.
// CB 0: 128 B scratch (bound at +0, count at +64, both 64-B aligned) then two 2 KB page buffers.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "api/core_local_mem.h"

void kernel_main() {
    const uint32_t scores_addr = get_arg_val<uint32_t>(0);
    const uint32_t paged_addr = get_arg_val<uint32_t>(1);
    const uint32_t bound_addr = get_arg_val<uint32_t>(2);
    const uint32_t count_addr = get_arg_val<uint32_t>(3);
    const uint32_t rows = get_arg_val<uint32_t>(4);
    const uint32_t pages = get_arg_val<uint32_t>(5);
    const uint32_t core = get_arg_val<uint32_t>(6);
    const uint32_t cores = get_arg_val<uint32_t>(7);

    constexpr uint32_t page_bytes = 2048, page_columns = 1024;
    constexpr auto scores_args = TensorAccessorArgs<0>();
    constexpr auto paged_args = TensorAccessorArgs<scores_args.next_compile_time_args_offset()>();
    constexpr auto bound_args = TensorAccessorArgs<paged_args.next_compile_time_args_offset()>();
    constexpr auto count_args = TensorAccessorArgs<bound_args.next_compile_time_args_offset()>();
    const auto scores = TensorAccessor(scores_args, scores_addr);
    const auto paged = TensorAccessor(paged_args, paged_addr);
    const auto bound_acc = TensorAccessor(bound_args, bound_addr);
    const auto count = TensorAccessor(count_args, count_addr);
    const Noc noc;

    CircularBuffer scratch_cb(0);
    scratch_cb.reserve_back(1);
    const uint32_t scratch = (scratch_cb.get_write_ptr() + 63) & ~63u;
    const uint32_t buffers = scratch + 128;
    noc.async_read(bound_acc, CoreLocalMem<uint32_t>(scratch), bound_acc.get_aligned_page_size(), {.page_id = 0}, {});
    noc.async_read_barrier();
    invalidate_l1_cache();
    const uint32_t bound = CoreLocalMem<volatile uint32_t>(scratch)[0];
    const uint32_t width = pages * page_columns;
    const uint32_t live = (bound == 0 || bound > width) ? pages : (bound + page_columns - 1) / page_columns;
    const uint32_t items = live * rows;

    if (core == 0) {
        CoreLocalMem<volatile uint32_t> word(scratch + 64);
        word[0] = items;
        noc.async_write(
            CoreLocalMem<uint32_t>(scratch + 64), count, count.get_aligned_page_size(), {}, {.page_id = 0});
    }
    uint32_t slot = 0;
    for (uint32_t item = core; item < items; item += cores) {
        const uint32_t chunk = item / rows, row = item - chunk * rows;
        const uint32_t buffer = buffers + slot * page_bytes;
        noc.async_writes_flushed();  // the write that last used this buffer has left L1
        noc.async_read(
            scores, CoreLocalMem<uint32_t>(buffer), page_bytes, {.page_id = row, .offset_bytes = chunk * page_bytes}, {});
        noc.async_read_barrier();
        noc.async_write(CoreLocalMem<uint32_t>(buffer), paged, page_bytes, {}, {.page_id = item});
        slot ^= 1;
    }
    noc.async_write_barrier();
}
