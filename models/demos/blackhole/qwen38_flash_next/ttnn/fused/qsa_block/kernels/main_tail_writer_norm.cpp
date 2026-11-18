// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// main_tail, norm core writer: hands the normalized row's RoPE tiles (0, 1 and swapped) to its rope core.  A query
// head (role 0) then writes, per lane, the head's sparse-query row: zero bytes up to its Q (512 at one K/V head), the
// normalized tiles 2..7 at Q + 128 .. Q + 511 (the rope core fills Q .. Q + 127), zeros past its Q (several K/V heads
// only), and zero rows for the heads h + L, h + 2L, .. below 32 (L local heads).  A key (role 1) hands its tiles 2..7
// to every staging core instead (pack tiles key_pack_tile(k) + 2 ..).
// Compile-time args: 0 role, then TensorAccessorArgs query.
// Runtime args: 0 query address, 1 rows, 2 head (the local query head, or the key's local K/V head), 3 rope core x,
// 4 rope core y, 5 staging core count, then the staging cores' (x, y) pairs.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/semaphore.h"
#include "api/tensor/noc_traits.h"
#include "main_tail_cbs.h"

using namespace main_tail;

void kernel_main() {
    const uint32_t query_addr = get_arg_val<uint32_t>(0);
    const uint32_t rows = get_arg_val<uint32_t>(1);
    const uint32_t head = get_arg_val<uint32_t>(2);
    const uint32_t rope_x = get_arg_val<uint32_t>(3);
    const uint32_t rope_y = get_arg_val<uint32_t>(4);
    const uint32_t staging_cores = get_arg_val<uint32_t>(5);
    constexpr uint32_t role = get_compile_time_arg_val(0);
    constexpr auto query_args = TensorAccessorArgs<1>();
    const auto query = TensorAccessor(query_args, query_addr);
    const Noc noc;
    Semaphore<> rope_handoff(rope_semaphore_id), key_normalized_handoff(key_normalized_semaphore_id);

    CircularBuffer(cb_n).wait_front(head_tiles);
    {
        // the rope core's cb_in / cb_rot sit at the same L1 addresses as here (declared on both, unused on this core)
        noc.async_write(
            CircularBuffer(cb_n),
            UnicastEndpoint{},
            rope_tiles * tile_bytes,
            {},
            {.noc_x = rope_x, .noc_y = rope_y, .addr = CircularBuffer(cb_in).get_write_ptr()});
        noc.async_write(
            CircularBuffer(cb_n),
            UnicastEndpoint{},
            tile_bytes,
            {.offset_bytes = tile_bytes},
            {.noc_x = rope_x, .noc_y = rope_y, .addr = CircularBuffer(cb_rot).get_write_ptr()});
        noc.async_write(
            CircularBuffer(cb_n),
            UnicastEndpoint{},
            tile_bytes,
            {},
            {.noc_x = rope_x, .noc_y = rope_y, .addr = CircularBuffer(cb_rot).get_write_ptr() + tile_bytes});
        noc.async_write_barrier();
        rope_handoff.up(noc, rope_x, rope_y, 1);
    }

    if constexpr (role == 0) {
        const uint32_t q_offset = query_offset_bytes(head);
        CircularBuffer(cb_zero).wait_front(1);
        for (uint32_t lane = 0; lane < rows; ++lane) {
            const uint32_t page = head * rows + lane;
            noc.async_write(CircularBuffer(cb_zero), query, q_offset, {}, {.page_id = page, .offset_bytes = 0});
            for (uint32_t c = rope_tiles; c < head_tiles; ++c) {
                for (uint32_t half = 0; half < 2; ++half) {
                    noc.async_write(
                        CircularBuffer(cb_n),
                        query,
                        half_row_bytes,
                        {.offset_bytes = c * tile_bytes + chunk_offset(lane, half)},
                        {.page_id = page, .offset_bytes = q_offset + c * 2 * half_row_bytes + half * half_row_bytes});
                }
            }
            if constexpr (kv_heads > 1) {
                const uint32_t tail_bytes = query_row_bytes - q_offset - head_row_bytes;
                if (tail_bytes) {
                    noc.async_write(
                        CircularBuffer(cb_zero),
                        query,
                        tail_bytes,
                        {},
                        {.page_id = page, .offset_bytes = q_offset + head_row_bytes});
                }
            }
            for (uint32_t zero_head = head + local_heads; zero_head < query_heads; zero_head += local_heads) {
                noc.async_write(
                    CircularBuffer(cb_zero),
                    query,
                    query_row_bytes,
                    {},
                    {.page_id = zero_head * rows + lane, .offset_bytes = 0});
            }
        }
        noc.async_write_barrier();
    } else {
        for (uint32_t s = 0; s < staging_cores; ++s) {
            const uint32_t staging_x = get_arg_val<uint32_t>(6 + 2 * s), staging_y = get_arg_val<uint32_t>(7 + 2 * s);
            noc.async_write(
                CircularBuffer(cb_n),
                UnicastEndpoint{},
                (head_tiles - rope_tiles) * tile_bytes,
                {.offset_bytes = rope_tiles * tile_bytes},
                {.noc_x = staging_x,
                 .noc_y = staging_y,
                 .addr = CircularBuffer(cb_pack).get_write_ptr() + (key_pack_tile(head) + rope_tiles) * tile_bytes});
        }
        noc.async_write_barrier();
        for (uint32_t s = 0; s < staging_cores; ++s) {
            key_normalized_handoff.up(noc, get_arg_val<uint32_t>(6 + 2 * s), get_arg_val<uint32_t>(7 + 2 * s), 1);
        }
    }
    CircularBuffer(cb_n).pop_front(head_tiles);
    noc.async_atomic_barrier();
}
