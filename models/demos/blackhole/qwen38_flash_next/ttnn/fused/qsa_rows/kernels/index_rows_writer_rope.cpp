// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// index_tail_rows, rope core writer: the rotated query tiles 0, 1 into the pair's index query head (query pairs only);
// (do_key) rows b < blocks of the rotated key tiles into compressed rows P // 4 + b, columns 0..63 (index_rows_cache.h).
// Compile-time args: TensorAccessorArgs index_query, cache, position (+ page table when PAGED).
// Runtime args: 0 index_query, 1 cache, 2 position addresses, 3 do_key, 4 blocks, 5 do_query; PAGED: 6 page table
// address, 7 shift, 8 bs.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "index_rows_cbs.h"
#include "index_rows_cache.h"

using namespace index_rows;

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t cache_addr = get_arg_val<uint32_t>(1);
    const uint32_t position_addr = get_arg_val<uint32_t>(2);
    const uint32_t do_key = get_arg_val<uint32_t>(3);
    const uint32_t blocks = get_arg_val<uint32_t>(4);
    const uint32_t do_query = get_arg_val<uint32_t>(5);
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr auto cache_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto position_args = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, out_addr);
    const auto cache = TensorAccessor(cache_args, cache_addr);
    const auto position = TensorAccessor(position_args, position_addr);
    const Noc noc;

    if (do_query) {
        CircularBuffer(cb_out_q).wait_front(rope_tiles);
        for (uint32_t t = 0; t < rope_tiles; ++t) {
            noc.async_write(
                CircularBuffer(cb_out_q),
                out,
                out.get_aligned_page_size(),
                {.offset_bytes = t * tile_bytes},
                {.page_id = query_out_page(do_query) + t});
        }
        noc.async_write_barrier();
        CircularBuffer(cb_out_q).pop_front(rope_tiles);
    }

    if (do_key) {
        CircularBuffer(cb_pos_w).reserve_back(1);
        CircularBuffer(cb_poscw).reserve_back(1);
        const uint32_t p = index_rows_cache::read_position(position, CircularBuffer(cb_pos_w).get_write_ptr());
#ifdef PAGED
        constexpr auto pt_args = TensorAccessorArgs<position_args.next_compile_time_args_offset()>();
        const auto pt = TensorAccessor(pt_args, get_arg_val<uint32_t>(6));
        const uint32_t shift = get_arg_val<uint32_t>(7);
        const uint32_t bs = get_arg_val<uint32_t>(8);
        const uint32_t window_l1 = CircularBuffer(cb_poscw).get_write_ptr();
        auto tile_row_of = [&](uint32_t c) {
            return tile_rows::page_table_entry(pt, 0, (c << 2) >> shift, window_l1) * (bs >> 7) +
                   ((c & ((bs >> 2) - 1)) >> 5);
        };
#else
        auto tile_row_of = [](uint32_t c) { return c >> 5; };
#endif
        CircularBuffer(cb_out_k).wait_front(rope_tiles);
        index_rows_cache::write_rows(
            cache, CircularBuffer(cb_out_k).get_read_ptr(), rope_tiles, 0, head_tiles, p, blocks, tile_row_of);
        CircularBuffer(cb_out_k).pop_front(rope_tiles);
    }
}
