// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// What the packed form's reader and writer have in common (packed_compute.cpp).
#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

// Tiles first .. first + count of the bf16 logits to L1 at `to`. An L1 width shard is read by NoC address: runtime args
// SHARD_ARGS.. = tiles per shard, then the NoC x, y of each shard's core (every shard sits at logits_addr); DRAM logits
// through the accessor.
template <uint32_t SHARD_ARGS, typename Accessor>
void read_logits(const Accessor& logits, uint32_t logits_addr, uint32_t first, uint32_t count, uint32_t to) {
    constexpr uint32_t tile_bytes = 2048;
    for (uint32_t tile = first; tile < first + count; ++tile, to += tile_bytes) {
        if constexpr (get_named_compile_time_arg_val("logits_sharded")) {
            const uint32_t tiles_per_shard = get_arg_val<uint32_t>(SHARD_ARGS);
            const uint32_t shard = tile / tiles_per_shard;
            const uint32_t x = get_arg_val<uint32_t>(SHARD_ARGS + 1 + 2 * shard);
            const uint32_t y = get_arg_val<uint32_t>(SHARD_ARGS + 2 + 2 * shard);
            const uint32_t offset = (tile - shard * tiles_per_shard) * tile_bytes;
            noc_async_read(get_noc_addr(x, y, logits_addr + offset), to, tile_bytes);
        } else {
            noc_async_read_tile(tile, logits, to);
        }
    }
    noc_async_read_barrier();
}

// Bits SHIFT .. SHIFT + 15 of the first top_k rows of the uint32 tile in cb (a token in each column), as one ROW_MAJOR
// page of the tensor for each of this core's tokens.
template <uint32_t SHIFT, typename Accessor>
void write_lines(uint32_t cb, uint32_t cb_lines, uint32_t tokens, const Accessor& to) {
    constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k");
    constexpr uint32_t pitch = 32;  // bytes: a page of up to 16 numbers, aligned for the NoC
    static_assert(top_k <= 16 && top_k % 2 == 0);
    cb_wait_front(cb, 1);
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb));
    cb_reserve_back(cb_lines, 1);
    const uint32_t lines = get_write_ptr(cb_lines);
    for (uint32_t left = tokens; left != 0; left &= left - 1) {
        const uint32_t token = __builtin_ctz(left);
        volatile tt_l1_ptr uint16_t* line = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(lines + token * pitch);
        const uint32_t column = (token >> 4) * 256 + (token & 15);
        // two loads, then two stores: a load from L1 takes several cycles, which the next one doesn't wait for
        for (uint32_t k = 0; k < top_k; k += 2) {
            const uint32_t a = words[column + k * 16], b = words[column + (k + 1) * 16];
            line[k] = a >> SHIFT;
            line[k + 1] = b >> SHIFT;
        }
        (void)line[top_k - 1];  // the line is in L1 before the NoC reads it
        noc_async_write_page(token, to, lines + token * pitch, top_k * 2);
    }
    noc_async_write_barrier();
    cb_pop_front(cb, 1);
}
