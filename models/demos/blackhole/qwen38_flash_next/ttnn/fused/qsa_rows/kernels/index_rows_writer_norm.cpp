// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// index_tail_rows, norm core writer: a query pair (do_query = head + 1) hands the normalized query's RoPE tiles (0, 1 and
// swapped) to its rope core and writes tiles 2, 3 of its index query head (the decode index_tail's query path); the key
// pair (do_key) hands the pooled key's RoPE tiles over once the rope core has room, then writes rows b < blocks of the
// pooled key's tiles 2, 3 into compressed rows P // 4 + b (index_rows_cache.h).
// Compile-time args: TensorAccessorArgs index_query, cache, position (+ page table when PAGED).
// Runtime args: 0 index_query, 1 cache, 2 position addresses, 3 peer x, 4 peer y, 5 do_key, 6 blocks, 7 do_query;
// PAGED: 8 page table address, 9 shift, 10 bs.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/semaphore.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "index_rows_cbs.h"
#include "index_rows_cache.h"

using namespace index_rows;

namespace {
// as index_tail_writer_norm.cpp: tiles 0, 1 of `normed_cb` to the peer's in CB and (swapped) rot CB; the caller barriers
FORCE_INLINE void hand_off_rope_tiles(
    uint32_t normed_cb, uint32_t peer_x, uint32_t peer_y, uint32_t peer_in, uint32_t peer_rot) {
    const Noc noc;
    noc.async_write(
        CircularBuffer(normed_cb),
        UnicastEndpoint{},
        rope_tiles * tile_bytes,
        {},
        {.noc_x = peer_x, .noc_y = peer_y, .addr = peer_in});
    noc.async_write(
        CircularBuffer(normed_cb),
        UnicastEndpoint{},
        tile_bytes,
        {.offset_bytes = tile_bytes},
        {.noc_x = peer_x, .noc_y = peer_y, .addr = peer_rot});
    noc.async_write(
        CircularBuffer(normed_cb),
        UnicastEndpoint{},
        tile_bytes,
        {},
        {.noc_x = peer_x, .noc_y = peer_y, .addr = peer_rot + tile_bytes});
}
}  // namespace

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t cache_addr = get_arg_val<uint32_t>(1);
    const uint32_t position_addr = get_arg_val<uint32_t>(2);
    const uint32_t peer_x = get_arg_val<uint32_t>(3);
    const uint32_t peer_y = get_arg_val<uint32_t>(4);
    const uint32_t do_key = get_arg_val<uint32_t>(5);
    const uint32_t blocks = get_arg_val<uint32_t>(6);
    const uint32_t do_query = get_arg_val<uint32_t>(7);
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr auto cache_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto position_args = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, out_addr);
    const auto cache = TensorAccessor(cache_args, cache_addr);
    const auto position = TensorAccessor(position_args, position_addr);
    const Noc noc;
    Semaphore<> rope_ready(ready_semaphore_id), query_handoff(query_semaphore_id), key_handoff(key_semaphore_id);
    // the peer's CBs sit at the same L1 addresses (every CB is declared on both cores and these are unused here)
    const uint32_t peer_in_q = CircularBuffer(cb_in_q).get_write_ptr();
    const uint32_t peer_rot_q = CircularBuffer(cb_rot_q).get_write_ptr();
    const uint32_t peer_in_k = CircularBuffer(cb_in_k).get_write_ptr();
    const uint32_t peer_rot_k = CircularBuffer(cb_rot_k).get_write_ptr();

    if (do_query) {
        CircularBuffer(cb_nq).wait_front(head_tiles);
        hand_off_rope_tiles(cb_nq, peer_x, peer_y, peer_in_q, peer_rot_q);
        for (uint32_t c = rope_tiles; c < head_tiles; ++c) {
            noc.async_write(
                CircularBuffer(cb_nq),
                out,
                out.get_aligned_page_size(),
                {.offset_bytes = c * tile_bytes},
                {.page_id = query_out_page(do_query) + c});
        }
        noc.async_write_barrier();
        query_handoff.up(noc, peer_x, peer_y, 1);
        CircularBuffer(cb_nq).pop_front(head_tiles);
    }

    if (do_key) {
        CircularBuffer(cb_pos_w).reserve_back(1);
        CircularBuffer(cb_poscw).reserve_back(1);
        // scratch, reserved and never pushed
        const uint32_t p = index_rows_cache::read_position(position, CircularBuffer(cb_pos_w).get_write_ptr());
#ifdef PAGED
        constexpr auto pt_args = TensorAccessorArgs<position_args.next_compile_time_args_offset()>();
        const auto pt = TensorAccessor(pt_args, get_arg_val<uint32_t>(8));
        const uint32_t shift = get_arg_val<uint32_t>(9);
        const uint32_t bs = get_arg_val<uint32_t>(10);
        const uint32_t window_l1 = CircularBuffer(cb_poscw).get_write_ptr();
        auto tile_row_of = [&](uint32_t c) {
            return tile_rows::page_table_entry(pt, 0, (c << 2) >> shift, window_l1) * (bs >> 7) +
                   ((c & ((bs >> 2) - 1)) >> 5);
        };
#else
        auto tile_row_of = [](uint32_t c) { return c >> 5; };
#endif
        CircularBuffer(cb_nk).wait_front(head_tiles);
        rope_ready.wait_min(1);
        hand_off_rope_tiles(cb_nk, peer_x, peer_y, peer_in_k, peer_rot_k);
        noc.async_write_barrier();
        key_handoff.up(noc, peer_x, peer_y, 1);
        index_rows_cache::write_rows(
            cache,
            CircularBuffer(cb_nk).get_read_ptr() + rope_tiles * tile_bytes,
            head_tiles - rope_tiles,
            rope_tiles,
            head_tiles,
            p,
            blocks,
            tile_row_of);
        CircularBuffer(cb_nk).pop_front(head_tiles);
    }
    rope_ready.set(0);
    noc.async_atomic_barrier();
}
