// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// index_page_fill (data movement only): n tile-rows (4 bf16 tiles of 32 x 32 across the 128 index width) of a TILE
// source [1, 1, n * 32, 128] into the paged index pool [NB, 1, block_rows, 128] (TILE).  The token start P (a multiple
// of 128) is read from a device uint32 scalar; source tile-row i is the logical compressed tile-row L = (P >> 7) + i,
// which lands in physical tile-row pt[table_row][L >> tpb_shift] * tpb + (L & (tpb - 1)), tpb = block_rows / 32.
// Physical tile id = tile-row * 4 + column tile.  Whole tiles only, so a chunk or slab may start in the middle of a
// block and straddle the next one.  Core j of n takes tile-rows j, j + n, ...
// Compile-time args: TensorAccessorArgs src, pool, page table, position.
// Runtime args: 0 src, 1 pool, 2 page table, 3 position addresses, 4 tile-rows, 5 table row, 6 tpb_shift, 7 core index,
// 8 core count.  CB 0: one 64-byte aligned region = the 4-tile buffer, the page-table row, the scalar.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t pool_addr = get_arg_val<uint32_t>(1);
    const uint32_t pt_addr = get_arg_val<uint32_t>(2);
    const uint32_t pos_addr = get_arg_val<uint32_t>(3);
    const uint32_t tile_rows = get_arg_val<uint32_t>(4);
    const uint32_t table_row = get_arg_val<uint32_t>(5);
    const uint32_t tpb_shift = get_arg_val<uint32_t>(6);
    const uint32_t core = get_arg_val<uint32_t>(7);
    const uint32_t cores = get_arg_val<uint32_t>(8);
    constexpr uint32_t tile_bytes = 2048, row_tiles = 4;
    constexpr auto src_args = TensorAccessorArgs<0>();
    constexpr auto pool_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr auto pt_args = TensorAccessorArgs<pool_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<pt_args.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(src_args, src_addr);
    const auto pool = TensorAccessor(pool_args, pool_addr);
    const auto pt = TensorAccessor(pt_args, pt_addr);
    const auto pos = TensorAccessor(pos_args, pos_addr);
    const Noc noc;

    if (core >= tile_rows) {
        return;
    }
    CircularBuffer(0).reserve_back(1);
    const uint32_t buffer = (CircularBuffer(0).get_write_ptr() + 63) & ~63u;
    const uint32_t pt_l1 = buffer + row_tiles * tile_bytes;
    const uint32_t pt_bytes = pt.get_aligned_page_size();
    const uint32_t pos_l1 = (pt_l1 + pt_bytes + 63) & ~63u;
    noc.async_read(pt, CoreLocalMem<uint32_t>(pt_l1), pt_bytes, {.page_id = table_row}, {});
    noc.async_read(pos, CoreLocalMem<uint32_t>(pos_l1), pos.get_aligned_page_size(), {.page_id = 0}, {});
    noc.async_read_barrier();
    invalidate_l1_cache();
    const CoreLocalMem<volatile uint32_t> table(pt_l1);
    const uint32_t l0 = CoreLocalMem<volatile uint32_t>(pos_l1)[0] >> 7;
    const uint32_t tpb_mask = (1u << tpb_shift) - 1;
    for (uint32_t i = core; i < tile_rows; i += cores) {
        const uint32_t logical = l0 + i;
        const uint32_t dst_row = (table[logical >> tpb_shift] << tpb_shift) + (logical & tpb_mask);
        for (uint32_t c = 0; c < row_tiles; ++c) {
            noc.async_read(
                src, CoreLocalMem<uint32_t>(buffer + c * tile_bytes), tile_bytes, {.page_id = i * row_tiles + c}, {});
        }
        noc.async_read_barrier();
        for (uint32_t c = 0; c < row_tiles; ++c) {
            noc.async_write(
                CoreLocalMem<uint32_t>(buffer + c * tile_bytes),
                pool,
                tile_bytes,
                {},
                {.page_id = dst_row * row_tiles + c});
        }
        noc.async_write_barrier();
    }
}
