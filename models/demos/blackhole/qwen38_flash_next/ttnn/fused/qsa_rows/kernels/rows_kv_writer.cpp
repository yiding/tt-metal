// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// main_tail_rows, the KV core's writer (one core): the cache rows of the current block (at P & ~31) from slot P % 32 on
// and, unless single_row, every row of the next block (at (P & ~31) + 32; the blocks' first cache rows come from the
// reader: pool rows on a paged cache). Row j < R of the pass (page j of cb_block) lands at cache row P + j; every other
// one of those rows takes the zero row (page 0 of cb_next), written first, while the reader still waits for the keys.
// The rows below P % 32 are not written: they keep their bytes, which is what the read-back form wrote there (QS1).
// The cache rows written and their bytes are the op chain's (it rewrites the whole of both blocks).
// Compile-time args: TensorAccessorArgs cache.  Runtime args: 0 cache address, 1 single_row.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "../../qsa_block/kernels/main_tail_cbs.h"
#include "rows_kv_cbs.h"
using namespace main_tail;
using namespace rows_kv;

void kernel_main() {
    const uint32_t cache_addr = get_arg_val<uint32_t>(0);
    const uint32_t single_row = get_arg_val<uint32_t>(1);
    constexpr auto cache_args = TensorAccessorArgs<0>();
    const auto cache = TensorAccessor(cache_args, cache_addr);
    const Noc noc;
    CircularBuffer(cb_kv_pos).wait_front(1);
    // word 0: P; words 1 / 2: the current and next blocks' first cache rows (pool rows when PAGED: the reader
    // translated them); the row count R at +64 (clamped to 32 as the reader does)
    const CoreLocalMem<volatile uint32_t> kv_pos(CircularBuffer(cb_kv_pos).get_read_ptr());
    const uint32_t slot0 = kv_pos[0] & 31u;
    const uint32_t block = kv_pos[1];
    const uint32_t next = kv_pos[2];
    const uint32_t rows_read = kv_pos[row_count_offset_bytes / sizeof(uint32_t)];
    const uint32_t rows = rows_read < tile_rows::rows_per_tile ? rows_read : tile_rows::rows_per_tile;
    // the current block's slots [slot0, slot0 + R) are placed rows, [slot0 + R, 32) zero; the next block's slots
    // [0, slot0 + R - 32) are the crossing rows (j = slot + 32 - slot0), the rest zero
    const uint32_t placed_end = slot0 + rows;
    const uint32_t next_placed = (!single_row && placed_end > tile_rows::rows_per_tile)
                                     ? placed_end - tile_rows::rows_per_tile
                                     : 0;
    CircularBuffer(cb_next).wait_front(1);
    {
        for (uint32_t slot = placed_end; slot < tile_rows::rows_per_tile; ++slot) {
            noc.async_write(
                CircularBuffer(cb_next), cache, query_row_bytes, {.offset_bytes = 0}, {.page_id = block + slot, .offset_bytes = 0});
        }
        if (!single_row) {
            for (uint32_t slot = next_placed; slot < tile_rows::rows_per_tile; ++slot) {
                noc.async_write(
                    CircularBuffer(cb_next), cache, query_row_bytes, {.offset_bytes = 0}, {.page_id = next + slot, .offset_bytes = 0});
            }
        }
    }
    CircularBuffer(cb_block).wait_front(block_pages);
    {
        for (uint32_t slot = slot0; slot < placed_end && slot < tile_rows::rows_per_tile; ++slot) {
            noc.async_write(
                CircularBuffer(cb_block),
                cache,
                query_row_bytes,
                {.offset_bytes = (slot - slot0) * query_row_bytes},
                {.page_id = block + slot, .offset_bytes = 0});
        }
        for (uint32_t slot = 0; slot < next_placed; ++slot) {
            noc.async_write(
                CircularBuffer(cb_block),
                cache,
                query_row_bytes,
                {.offset_bytes = (slot + tile_rows::rows_per_tile - slot0) * query_row_bytes},
                {.page_id = next + slot, .offset_bytes = 0});
        }
        noc.async_write_barrier();
    }
    CircularBuffer(cb_block).pop_front(block_pages);
    CircularBuffer(cb_next).pop_front(1);
    CircularBuffer(cb_kv_pos).pop_front(1);
}
