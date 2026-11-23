// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// swap_blocks transfer_blocks (data movement only, M4 W19): whole vLLM blocks between two block-shaped tensor pairs,
// the paged QSA pools of a layer and a host-transfer staging pair (or back).  A pair is a KV tensor [1, 1, NB * bs, W]
// (ROW_MAJOR bf16, row_bytes per row, block b = rows [b * bs, (b + 1) * bs)) and an index tensor [NB, 1, bs / 4, 128]
// (TILE bf16, block b = the tile ids [b * bs / 32, (b + 1) * bs / 32)).  Job k copies block src_block of the pair at
// (src_kv, src_index) to block dst_block of the pair at (dst_kv, dst_index); the addresses are runtime values, every
// tensor DRAM interleaved (the two compile-time accessors).  A unit is 32 KV rows plus one index tile; job k's unit u
// is the global unit k * (bs / 32) + u and core j of n takes the global units j, j + n, ...  Two unit buffers: the
// reads of a unit overlap the writes of the one before.  The host guarantees no dst block is a src of the launch.
// Compile-time args: TensorAccessorArgs kv, index (any DRAM-interleaved tensors).
// Runtime args: 0 job count, 1 log2(bs), 2 core index, 3 core count, 4 row bytes, then 6 per job: src kv, src index
// addresses, src block, dst kv, dst index addresses, dst block.  CB 0: two 64-byte aligned unit buffers.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t jobs = get_arg_val<uint32_t>(0);
    const uint32_t bs_shift = get_arg_val<uint32_t>(1);
    const uint32_t core = get_arg_val<uint32_t>(2);
    const uint32_t cores = get_arg_val<uint32_t>(3);
    const uint32_t row_bytes = get_arg_val<uint32_t>(4);
    constexpr uint32_t job_arg0 = 5, job_args = 6, group_rows = 32, tile_bytes = 2048;
    constexpr auto kv_args = TensorAccessorArgs<0>();
    constexpr auto index_args = TensorAccessorArgs<kv_args.next_compile_time_args_offset()>();
    const Noc noc;

    const uint32_t tiles_shift = bs_shift - 5;
    const uint32_t units_per_job = 1u << tiles_shift;
    const uint32_t units = jobs * units_per_job;
    if (core >= units) {
        return;
    }
    const uint32_t unit_bytes = group_rows * row_bytes + tile_bytes;
    CircularBuffer(0).reserve_back(1);
    const uint32_t base = (CircularBuffer(0).get_write_ptr() + 63) & ~63u;

    uint32_t slot = 0;
    bool writes_pending = false;
    for (uint32_t g = core; g < units; g += cores) {
        const uint32_t k = g >> tiles_shift;
        const uint32_t u = g & (units_per_job - 1);
        const uint32_t a = job_arg0 + job_args * k;
        const auto src_kv = TensorAccessor(kv_args, get_arg_val<uint32_t>(a), row_bytes);
        const auto src_index = TensorAccessor(index_args, get_arg_val<uint32_t>(a + 1), tile_bytes);
        const uint32_t src_block = get_arg_val<uint32_t>(a + 2);
        const auto dst_kv = TensorAccessor(kv_args, get_arg_val<uint32_t>(a + 3), row_bytes);
        const auto dst_index = TensorAccessor(index_args, get_arg_val<uint32_t>(a + 4), tile_bytes);
        const uint32_t dst_block = get_arg_val<uint32_t>(a + 5);
        const uint32_t buffer = base + slot * unit_bytes;
        const uint32_t src_row = (src_block << bs_shift) + u * group_rows;
        const uint32_t dst_row = (dst_block << bs_shift) + u * group_rows;
        for (uint32_t r = 0; r < group_rows; ++r) {
            noc.async_read(src_kv, CoreLocalMem<uint32_t>(buffer + r * row_bytes), row_bytes, {.page_id = src_row + r}, {});
        }
        noc.async_read(
            src_index,
            CoreLocalMem<uint32_t>(buffer + group_rows * row_bytes),
            tile_bytes,
            {.page_id = (src_block << tiles_shift) + u},
            {});
        noc.async_read_barrier();
        if (writes_pending) {
            noc.async_write_barrier();  // the other buffer's writes: it is read into next
        }
        for (uint32_t r = 0; r < group_rows; ++r) {
            noc.async_write(CoreLocalMem<uint32_t>(buffer + r * row_bytes), dst_kv, row_bytes, {}, {.page_id = dst_row + r});
        }
        noc.async_write(
            CoreLocalMem<uint32_t>(buffer + group_rows * row_bytes),
            dst_index,
            tile_bytes,
            {},
            {.page_id = (dst_block << tiles_shift) + u});
        writes_pending = true;
        slot ^= 1;
    }
    noc.async_write_barrier();
}
