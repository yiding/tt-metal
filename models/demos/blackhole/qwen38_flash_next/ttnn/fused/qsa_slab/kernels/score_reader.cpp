// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_slab score reader (TP2, W39): one SLAB_SCORE_BLOCK_ROWS-row score block's two head-pair partial scores straight
// from the indexer's per-tile outputs, and its causal block mask generated from the slab position, for
// qsa_block/kernels/score_merge_compute.cpp (SCORE_MERGE_PAIR_ADD: pair add, then the mask add) and
// score_merge_writer.cpp (SCORE_MERGE_ROW_SPLIT).
//
// Row r of the block is row r % 32 of query tile r / 32: partial A (index heads 0-1) is that tile's output A[r / 32],
// partial B (heads 2-3) B[r / 32], both bf16 ROW_MAJOR [1, 1, 32, T] with T >= width (the indexer's T_out; the
// columns past `width` are never read). Chunk c of a row is its columns [1024 c, 1024 c + 1024), one 2 KB page of the
// merge. The mask chunk: block b of row r hidden (`hidden` bits) when b >= (P + start + r + 1) >> 2, else `zero` bits
// (qsa_slab.block_mask's values).
//
// Compile-time args: TensorAccessorArgs score (every A / B output: one shape), position.
// Runtime args: 0 position address, 1 start, 2 hidden bits, 3 zero bits, 4 first chunk, 5 chunks on this core,
// 6 first row, 7 rows on this core, 8 tiles (n), 9 .. 9+n-1 the A addresses, 9+n .. 9+2n-1 the B addresses.
// CBs: 0 the pair (A then B), 1 zero, 2 mask (bf16 2 KB pages), 4 scratch (the position word).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t chunk_bytes = 2048, chunk_columns = 1024, tile_rows = 32;

inline void fill_words(uint32_t l1_addr, uint32_t first, uint32_t end, uint32_t value) {
    const CoreLocalMem<volatile uint32_t> words(l1_addr);
    for (uint32_t k = first; k < end; ++k) {
        words[k] = value;
    }
}
}  // namespace

void kernel_main() {
    const uint32_t position_addr = get_arg_val<uint32_t>(0);
    const uint32_t start = get_arg_val<uint32_t>(1);
    const uint32_t hidden = get_arg_val<uint32_t>(2) & 0xFFFFu;
    const uint32_t zero = get_arg_val<uint32_t>(3) & 0xFFFFu;
    const uint32_t first_chunk = get_arg_val<uint32_t>(4);
    const uint32_t chunks = get_arg_val<uint32_t>(5);
    const uint32_t row_first = get_arg_val<uint32_t>(6);
    const uint32_t row_end = row_first + get_arg_val<uint32_t>(7);
    const uint32_t tiles = get_arg_val<uint32_t>(8);
    constexpr uint32_t args_a = 9;
    const uint32_t args_b = args_a + tiles;
    constexpr uint32_t cb_in = 0, cb_zero = 1, cb_mask = 2, cb_scratch = 4;
    constexpr auto score_args = TensorAccessorArgs<0>();
    constexpr auto position_args = TensorAccessorArgs<score_args.next_compile_time_args_offset()>();
    const auto position = TensorAccessor(position_args, position_addr);
    const Noc noc;

    CircularBuffer(cb_scratch).reserve_back(1);
    const uint32_t scratch = (CircularBuffer(cb_scratch).get_write_ptr() + 63) & ~63u;
    noc.async_read(position, CoreLocalMem<uint32_t>(scratch), position.get_aligned_page_size(), {.page_id = 0}, {});
    noc.async_read_barrier();
    invalidate_l1_cache();
    const uint32_t p = CoreLocalMem<volatile uint32_t>(scratch)[0];

    CircularBuffer(cb_zero).reserve_back(1);
    fill_words(CircularBuffer(cb_zero).get_write_ptr(), 0, chunk_bytes / 4, 0);
    CircularBuffer(cb_zero).push_back(1);

    const uint32_t zero_word = zero | (zero << 16), hidden_word = hidden | (hidden << 16);
    for (uint32_t chunk = first_chunk; chunk < first_chunk + chunks; ++chunk) {
        const uint32_t column0 = chunk * chunk_columns;
        for (uint32_t r = row_first; r < row_end; ++r) {
            const uint32_t tile = r / tile_rows;
            const auto a = TensorAccessor(score_args, get_arg_val<uint32_t>(args_a + tile));
            const auto b = TensorAccessor(score_args, get_arg_val<uint32_t>(args_b + tile));
            CircularBuffer(cb_in).reserve_back(2);
            CircularBuffer(cb_mask).reserve_back(1);
            noc.async_read(
                a,
                CircularBuffer(cb_in),
                chunk_bytes,
                {.page_id = r % tile_rows, .offset_bytes = chunk * chunk_bytes},
                {.offset_bytes = 0});
            noc.async_read(
                b,
                CircularBuffer(cb_in),
                chunk_bytes,
                {.page_id = r % tile_rows, .offset_bytes = chunk * chunk_bytes},
                {.offset_bytes = chunk_bytes});
            // the mask chunk while the reads fly: columns below `complete` visible, the rest hidden
            const uint32_t complete = (p + start + r + 1) >> 2;
            const uint32_t mask_l1 = CircularBuffer(cb_mask).get_write_ptr();
            if (complete <= column0) {
                fill_words(mask_l1, 0, chunk_bytes / 4, hidden_word);
            } else if (complete >= column0 + chunk_columns) {
                fill_words(mask_l1, 0, chunk_bytes / 4, zero_word);
            } else {
                const uint32_t visible = complete - column0;  // 1 .. 1023 visible columns
                fill_words(mask_l1, 0, visible / 2, zero_word);
                if (visible & 1) {
                    const CoreLocalMem<volatile uint32_t> words(mask_l1);
                    words[visible / 2] = zero | (hidden << 16);
                }
                fill_words(mask_l1, (visible + 1) / 2, chunk_bytes / 4, hidden_word);
            }
            noc.async_read_barrier();
            CircularBuffer(cb_in).push_back(2);
            CircularBuffer(cb_mask).push_back(1);
        }
    }
}
