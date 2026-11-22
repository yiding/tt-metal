// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// pool_blocks copy_blocks (data movement only): whole vLLM blocks of one layer's paged KV pool [1, 1, NB * bs, W]
// (ROW_MAJOR bf16, row_bytes = 2 W per row, block b = rows [b * bs, (b + 1) * bs)) and index pool [NB, 1, bs / 4, 128]
// (TILE bf16, block b = the tile ids [b * bs / 32, (b + 1) * bs / 32)).  Pair (src, dst) copies block src to block dst
// in both pools; src == 0xFFFFFFFF zero-fills block dst.  A unit is 32 KV rows plus one index tile; pair p's unit u
// (u < bs / 32) is the global unit p * (bs / 32) + u, and core j of n takes the global units j, j + n, ...  The host
// guarantees that the dst blocks are distinct and none is the src of another pair, so units never race.
// Compile-time args: TensorAccessorArgs kv pool, index pool.
// Runtime args: 0 kv pool, 1 index pool addresses, 2 pair count, 3 log2(bs), 4 core index, 5 core count, 6 row bytes,
// then (src, dst) per pair.  CB 0: one 64-byte aligned region = the unit buffer (32 rows + one tile), then a zero unit.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t kv_addr = get_arg_val<uint32_t>(0);
    const uint32_t index_addr = get_arg_val<uint32_t>(1);
    const uint32_t pairs = get_arg_val<uint32_t>(2);
    const uint32_t bs_shift = get_arg_val<uint32_t>(3);
    const uint32_t core = get_arg_val<uint32_t>(4);
    const uint32_t cores = get_arg_val<uint32_t>(5);
    const uint32_t row_bytes = get_arg_val<uint32_t>(6);
    constexpr uint32_t pair_arg0 = 7, group_rows = 32, tile_bytes = 2048, zero_source = 0xFFFFFFFF;
    const uint32_t unit_bytes = group_rows * row_bytes + tile_bytes;
    constexpr auto kv_args = TensorAccessorArgs<0>();
    constexpr auto index_args = TensorAccessorArgs<kv_args.next_compile_time_args_offset()>();
    const auto kv = TensorAccessor(kv_args, kv_addr);
    const auto index = TensorAccessor(index_args, index_addr);
    const Noc noc;

    const uint32_t tiles_shift = bs_shift - 5;
    const uint32_t units_per_pair = 1u << tiles_shift;
    const uint32_t units = pairs * units_per_pair;
    if (core >= units) {
        return;
    }
    CircularBuffer(0).reserve_back(1);
    const uint32_t buffer = (CircularBuffer(0).get_write_ptr() + 63) & ~63u;
    const uint32_t zeros = buffer + unit_bytes;

    bool any_zero = false;
    for (uint32_t p = 0; p < pairs; ++p) {
        any_zero |= get_arg_val<uint32_t>(pair_arg0 + 2 * p) == zero_source;
    }
    if (any_zero) {
        const CoreLocalMem<volatile uint32_t> zero_words(zeros);
        for (uint32_t w = 0; w < unit_bytes / 4; ++w) {
            zero_words[w] = 0;
        }
    }

    for (uint32_t g = core; g < units; g += cores) {
        const uint32_t p = g >> tiles_shift;
        const uint32_t u = g & (units_per_pair - 1);
        const uint32_t src = get_arg_val<uint32_t>(pair_arg0 + 2 * p);
        const uint32_t dst = get_arg_val<uint32_t>(pair_arg0 + 1 + 2 * p);
        const uint32_t dst_row = (dst << bs_shift) + u * group_rows;
        const uint32_t dst_tile = (dst << tiles_shift) + u;
        uint32_t out = buffer;
        if (src == zero_source) {
            out = zeros;
        } else {
            const uint32_t src_row = (src << bs_shift) + u * group_rows;
            const uint32_t src_tile = (src << tiles_shift) + u;
            for (uint32_t k = 0; k < group_rows; ++k) {
                noc.async_read(
                    kv, CoreLocalMem<uint32_t>(buffer + k * row_bytes), row_bytes, {.page_id = src_row + k}, {});
            }
            noc.async_read(
                index, CoreLocalMem<uint32_t>(buffer + group_rows * row_bytes), tile_bytes, {.page_id = src_tile}, {});
            noc.async_read_barrier();
        }
        for (uint32_t k = 0; k < group_rows; ++k) {
            noc.async_write(CoreLocalMem<uint32_t>(out + k * row_bytes), kv, row_bytes, {}, {.page_id = dst_row + k});
        }
        noc.async_write(
            CoreLocalMem<uint32_t>(out + group_rows * row_bytes), index, tile_bytes, {}, {.page_id = dst_tile});
        noc.async_write_barrier();
    }
}
