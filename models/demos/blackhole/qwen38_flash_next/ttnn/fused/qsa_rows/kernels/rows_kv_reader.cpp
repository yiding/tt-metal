// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// main_tail_rows, the KV core's reader (one core): the packed KV write on the 32-row tile at R real rows. The value
// tiles (8) come from the v projection window, the key's rotated (8, 9) and normalized tiles (10..15) from the key
// cores (into cb_pack, each hand-off counted on its semaphore). The current cache block (32 row-major rows at P & ~31,
// P = first_position) is read back, row j < R in that block replaces row (P + j) & 31 with the packed row [v_j | k_j]
// (-0 -> +0), its rows past P % 32 + R - 1 are zeroed, and the 32 rows go to the writer (cb_block); then, unless
// single_row, the next block: 32 zero rows with the rows crossing the block edge at their slots (cb_next). Rows past R
// are never read; R is read from a uint32 [1, 1, 1, 1] page and clamped to 32.
// Compile-time args: TensorAccessorArgs cache, v, position, rows.  Runtime args: 0 cache, 1 v, 2 position, 3 rows
// addresses, 4 first tile of the value in v, 5 single_row.
// PAGED (compile-time define, D40): + TensorAccessorArgs page table; runtime args 6 table address, 7 shift, 8 page
// size. The cache is the KV pool: block b (b = P & ~31, and b + 32 unless single_row) starts at pool row
// pt[0][b >> shift] * bs + (b & (bs - 1)) (one 32-row block never straddles a page: bs is a power of two >= 128).
// The block rows go to the writer in words 1 (current) and 2 (next) of the position page.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/semaphore.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "../../qsa_block/kernels/main_tail_cbs.h"
#include "rows_kv_cbs.h"
#ifdef PAGED
#include "../../qsa_block/kernels/positions.h"
#endif
using namespace main_tail;
using namespace rows_kv;

void kernel_main() {
    const uint32_t cache_addr = get_arg_val<uint32_t>(0);
    const uint32_t value_addr = get_arg_val<uint32_t>(1);
    const uint32_t position_addr = get_arg_val<uint32_t>(2);
    const uint32_t rows_addr = get_arg_val<uint32_t>(3);
    const uint32_t value_first_tile = get_arg_val<uint32_t>(4);
    const uint32_t single_row = get_arg_val<uint32_t>(5);
    constexpr auto cache_args = TensorAccessorArgs<0>();
    constexpr auto value_args = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();
    constexpr auto position_args = TensorAccessorArgs<value_args.next_compile_time_args_offset()>();
    constexpr auto rows_args = TensorAccessorArgs<position_args.next_compile_time_args_offset()>();
    const auto cache = TensorAccessor(cache_args, cache_addr);
    const auto value = TensorAccessor(value_args, value_addr);
    const auto position_page = TensorAccessor(position_args, position_addr);
    const auto rows_page = TensorAccessor(rows_args, rows_addr);
#ifdef PAGED
    constexpr auto pt_args = TensorAccessorArgs<rows_args.next_compile_time_args_offset()>();
    const auto pt = TensorAccessor(pt_args, get_arg_val<uint32_t>(6));
    const uint32_t shift = get_arg_val<uint32_t>(7);
    const uint32_t bs = get_arg_val<uint32_t>(8);
#endif
    const Noc noc;
    Semaphore<> key_rotated_handoff(key_rotated_semaphore_id), key_normalized_handoff(key_normalized_semaphore_id);

    // the tile's first position P and the row count R (uint32 [1, 1, 1, 1] each) and the value tiles into pack slots
    // 0..7
    CircularBuffer(cb_kv_pos).reserve_back(1);
    CircularBuffer(cb_pack).reserve_back(pack_tiles);
    // cb_pack is scratch: reserved once and never pushed (the key cores write pack tiles 8..15 into it remotely)
    const CoreLocalMem<volatile uint32_t> kv_pos(CircularBuffer(cb_kv_pos).get_write_ptr());
    const uint32_t pack_l1 = CircularBuffer(cb_pack).get_write_ptr();
    noc.async_read(position_page, CircularBuffer(cb_kv_pos), position_page.get_aligned_page_size(), {.page_id = 0}, {});
    noc.async_read(
        rows_page,
        CircularBuffer(cb_kv_pos),
        rows_page.get_aligned_page_size(),
        {.page_id = 0},
        {.offset_bytes = row_count_offset_bytes});
    {
        for (uint32_t c = 0; c < head_tiles; ++c) {
            noc.async_read(
                value,
                CoreLocalMem<uint32_t>(pack_l1),
                value.get_aligned_page_size(),
                {.page_id = value_first_tile + c},
                {.offset_bytes = c * tile_bytes});
        }
        noc.async_read_barrier();
        invalidate_l1_cache();
    }
    const uint32_t first_position = kv_pos[0];
    const uint32_t rows_read = kv_pos[row_count_offset_bytes / sizeof(uint32_t)];
    const uint32_t rows = rows_read < tile_rows::rows_per_tile ? rows_read : tile_rows::rows_per_tile;
    const uint32_t block = first_position & ~31u;
#ifdef PAGED
    const uint32_t window_l1 = CircularBuffer(cb_kv_pos).get_write_ptr() + table_window_offset_bytes;
    const uint32_t block_row = tile_rows::page_table_entry(pt, 0, block >> shift, window_l1) * bs + (block & (bs - 1));
    uint32_t next_row = 0;
    if (!single_row) {
        const uint32_t next = block + tile_rows::rows_per_tile;
        next_row = tile_rows::page_table_entry(pt, 0, next >> shift, window_l1) * bs + (next & (bs - 1));
    }
#else
    const uint32_t block_row = block, next_row = block + tile_rows::rows_per_tile;
#endif
    kv_pos[1] = block_row;  // the writer reads the blocks' first cache rows here
    kv_pos[2] = next_row;
    CircularBuffer(cb_kv_pos).push_back(1);

    // the current block, read back
    CircularBuffer(cb_block).reserve_back(block_pages);
    const uint32_t block_l1 = CircularBuffer(cb_block).get_write_ptr();
    {
        for (uint32_t k = 0; k < tile_rows::rows_per_tile; ++k) {
            noc.async_read(
                cache,
                CircularBuffer(cb_block),
                query_row_bytes,
                {.page_id = block_row + k, .offset_bytes = 0},
                {.offset_bytes = k * query_row_bytes});
        }
        noc.async_read_barrier();
        invalidate_l1_cache();
    }
    {
        key_rotated_handoff.wait_min(1);
        key_normalized_handoff.wait_min(1);
        invalidate_l1_cache();
    }
    // this pass's rows into the current block; the crossing rows into the next block's zero rows
    CircularBuffer(cb_next).reserve_back(block_pages);
    const uint32_t next_l1 = CircularBuffer(cb_next).get_write_ptr();
    if (!single_row) {
        tile_rows::fill_words(next_l1, block_pages * query_row_bytes / 4, 0u);
    }
    {
        for (uint32_t j = 0; j < rows; ++j) {
            const uint32_t position = first_position + j;
            const uint32_t slot = position & 31u;
            if ((position & ~31u) == block) {
                pack_row_to_rm(pack_l1, j, block_l1 + slot * query_row_bytes);
            } else if (!single_row) {
                pack_row_to_rm(pack_l1, j, next_l1 + slot * query_row_bytes);
            }
        }
        // keep the block's rows below P % 32, place rows P % 32 .. P % 32 + R - 1, and zero the rows past them (+0, as
        // 0 * x + 0 in the op chain; no sparse row names them before a later pass rewrites them)
        for (uint32_t slot = (first_position & 31u) + rows; slot < tile_rows::rows_per_tile; ++slot) {
            tile_rows::fill_words(block_l1 + slot * query_row_bytes, query_row_bytes / 4, 0u);
        }
    }
    CircularBuffer(cb_block).push_back(block_pages);
    CircularBuffer(cb_next).push_back(block_pages);
    key_rotated_handoff.set(0);
    key_normalized_handoff.set(0);
}
