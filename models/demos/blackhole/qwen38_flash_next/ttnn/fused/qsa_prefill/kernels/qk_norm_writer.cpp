// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_prefill qk_tail program N, writer. Query head j, row tile r: the two normalized RoPE tiles to the scratch
// (pages (j T + r) 2 ..), and per lane the sparse-query row j rows + 32 r + lane: zeros at bytes 0 .. 511 (the V
// half), the six pass-through columns' 384 bytes at 640 (program R fills 512 .. 639). The key: its RoPE tiles to the
// scratch (head 12) and its pass-through bytes at 640 of the packed [v | k] slab row. The value: bytes 0 .. 511 of
// the slab row. A zero head: its 1024-byte sparse-query rows.
// Compile-time args: TensorAccessorArgs query, slab, scratch. Named: kinds.
// Runtime args: 0 query, 1 slab, 2 scratch addresses, 3 first item, 4 items, 5 rows (the query's rows; T = rows / 32),
// 6 slab tile-row base.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "../../qsa_block/kernels/tile_rows.h"
#include "qk_cbs.h"

using namespace qk_tail;

void kernel_main() {
    const uint32_t query_addr = get_arg_val<uint32_t>(0);
    const uint32_t slab_addr = get_arg_val<uint32_t>(1);
    const uint32_t scratch_addr = get_arg_val<uint32_t>(2);
    const uint32_t first = get_arg_val<uint32_t>(3);
    const uint32_t items = get_arg_val<uint32_t>(4);
    const uint32_t rows = get_arg_val<uint32_t>(5);
    const uint32_t slab_base = get_arg_val<uint32_t>(6);
    constexpr uint32_t kinds = get_named_compile_time_arg_val("kinds");
    constexpr auto query_args = TensorAccessorArgs<0>();
    constexpr auto slab_args = TensorAccessorArgs<query_args.next_compile_time_args_offset()>();
    constexpr auto scratch_args = TensorAccessorArgs<slab_args.next_compile_time_args_offset()>();
    const auto query = TensorAccessor(query_args, query_addr);
    const auto slab = TensorAccessor(slab_args, slab_addr);
    const auto scratch = TensorAccessor(scratch_args, scratch_addr);
    const Noc noc;
    const uint32_t row_tiles = rows / 32;

    CircularBuffer(cb_zero).reserve_back(1);
    tile_rows::fill_words(CircularBuffer(cb_zero).get_write_ptr(), query_row_bytes / 4, 0);
    CircularBuffer(cb_zero).push_back(1);

    for (uint32_t item = first; item < first + items; ++item) {
        const uint32_t r = item / kinds, j = item % kinds;
        if (j == value_item) {
            CircularBuffer(cb_value_rows).wait_front(head_tiles);
            for (uint32_t lane = 0; lane < 32; ++lane) {
                noc.async_write(
                    CircularBuffer(cb_value_rows),
                    slab,
                    head_row_bytes,
                    {.offset_bytes = lane * head_row_bytes},
                    {.page_id = (slab_base + r) * 32 + lane, .offset_bytes = 0});
            }
            noc.async_write_barrier();
            CircularBuffer(cb_value_rows).pop_front(head_tiles);
            continue;
        }
        if (j > value_item) {
            const uint32_t head = local_heads + j - pad_first;
            for (uint32_t lane = 0; lane < 32; ++lane) {
                noc.async_write(
                    CircularBuffer(cb_zero), query, query_row_bytes, {}, {.page_id = head * rows + r * 32 + lane});
            }
            noc.async_write_barrier();
            continue;
        }
        CircularBuffer(cb_head).wait_front(rope_tiles);
        for (uint32_t t = 0; t < rope_tiles; ++t) {
            noc.async_write(
                CircularBuffer(cb_head),
                scratch,
                tile_bytes,
                {.offset_bytes = t * tile_bytes},
                {.page_id = (j * row_tiles + r) * rope_tiles + t});
        }
        CircularBuffer(cb_pass_rows).wait_front(pass_tiles);
        for (uint32_t lane = 0; lane < 32; ++lane) {
            if (j == key_item) {
                noc.async_write(
                    CircularBuffer(cb_pass_rows),
                    slab,
                    pass_row_bytes,
                    {.offset_bytes = lane * pass_row_bytes},
                    {.page_id = (slab_base + r) * 32 + lane, .offset_bytes = head_row_bytes + rope_row_bytes});
            } else {
                const uint32_t page = j * rows + r * 32 + lane;
                noc.async_write(CircularBuffer(cb_zero), query, head_row_bytes, {}, {.page_id = page});
                noc.async_write(
                    CircularBuffer(cb_pass_rows),
                    query,
                    pass_row_bytes,
                    {.offset_bytes = lane * pass_row_bytes},
                    {.page_id = page, .offset_bytes = head_row_bytes + rope_row_bytes});
            }
        }
        noc.async_write_barrier();
        CircularBuffer(cb_head).pop_front(rope_tiles);
        CircularBuffer(cb_pass_rows).pop_front(pass_tiles);
    }
}
