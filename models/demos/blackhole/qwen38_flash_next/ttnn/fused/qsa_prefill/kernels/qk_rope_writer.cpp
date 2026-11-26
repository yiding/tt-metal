// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_prefill qk_tail program R, writer: per item the 32 rotated rows' 128 bytes at byte 512 of the sparse-query row
// (query head j) or of the packed [v | k] slab row (the key).
// Compile-time args: TensorAccessorArgs query, slab. Named: kinds.
// Runtime args: 0 query, 1 slab addresses, 2 first item, 3 items, 4 rows, 5 slab tile-row base.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "qk_cbs.h"

using namespace qk_tail;

void kernel_main() {
    const uint32_t query_addr = get_arg_val<uint32_t>(0);
    const uint32_t slab_addr = get_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(2);
    const uint32_t items = get_arg_val<uint32_t>(3);
    const uint32_t rows = get_arg_val<uint32_t>(4);
    const uint32_t slab_base = get_arg_val<uint32_t>(5);
    constexpr uint32_t kinds = get_named_compile_time_arg_val("kinds");
    constexpr auto query_args = TensorAccessorArgs<0>();
    constexpr auto slab_args = TensorAccessorArgs<query_args.next_compile_time_args_offset()>();
    const auto query = TensorAccessor(query_args, query_addr);
    const auto slab = TensorAccessor(slab_args, slab_addr);
    const Noc noc;

    for (uint32_t item = first; item < first + items; ++item) {
        const uint32_t r = item / kinds, j = item % kinds;
        CircularBuffer(cb_rope_rows).wait_front(rope_tiles);
        for (uint32_t lane = 0; lane < 32; ++lane) {
            if (j == key_item) {
                noc.async_write(
                    CircularBuffer(cb_rope_rows),
                    slab,
                    rope_row_bytes,
                    {.offset_bytes = lane * rope_row_bytes},
                    {.page_id = (slab_base + r) * 32 + lane, .offset_bytes = head_row_bytes});
            } else {
                noc.async_write(
                    CircularBuffer(cb_rope_rows),
                    query,
                    rope_row_bytes,
                    {.offset_bytes = lane * rope_row_bytes},
                    {.page_id = j * rows + r * 32 + lane, .offset_bytes = head_row_bytes});
            }
        }
        noc.async_write_barrier();
        CircularBuffer(cb_rope_rows).pop_front(rope_tiles);
    }
}
