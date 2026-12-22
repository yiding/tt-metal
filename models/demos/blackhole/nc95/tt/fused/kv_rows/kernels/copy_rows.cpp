// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 kv_rows copy_rows (N48, data movement only; port of qwen38_flash_next swap_blocks transfer_blocks): row ranges
// between DSA cache pairs and a staging pair. A pair is a packed KV tensor [1, 1, S, W] (ROW_MAJOR bf16, row_bytes per
// row = one page) and an indexer-key tensor [1, 1, S, 128] (TILE bf16: row tile t = pages t * 4 .. t * 4 + 3). Job k
// copies `units` 32-row units from row src_row of the pair at (src_kv, src_ik) to row dst_row of the pair at (dst_kv,
// dst_ik); both rows are multiples of 32. Addresses are runtime values, every tensor DRAM interleaved (the two
// compile-time accessors). The global unit list is job-major; core j of n takes the global units j, j + n, ... Two unit
// buffers: the reads of a unit overlap the writes of the one before. The host guarantees no written row is read in the
// same launch.
// Compile-time args: TensorAccessorArgs kv, ik.
// Runtime args: 0 job count, 1 core index, 2 core count, 3 row bytes, then 7 per job: src kv, src ik addresses, src
// row, dst kv, dst ik addresses, dst row, units. CB 0: two 64-byte aligned unit buffers.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t jobs = get_arg_val<uint32_t>(0);
    const uint32_t core = get_arg_val<uint32_t>(1);
    const uint32_t cores = get_arg_val<uint32_t>(2);
    const uint32_t row_bytes = get_arg_val<uint32_t>(3);
    constexpr uint32_t job_arg0 = 4, job_args = 7, group_rows = 32, tile_bytes = 2048, ik_tiles = 4;
    constexpr auto kv_args = TensorAccessorArgs<0>();
    constexpr auto ik_args = TensorAccessorArgs<kv_args.next_compile_time_args_offset()>();
    const Noc noc;

    const uint32_t unit_bytes = group_rows * row_bytes + ik_tiles * tile_bytes;
    CircularBuffer(0).reserve_back(1);
    const uint32_t base = (CircularBuffer(0).get_write_ptr() + 63) & ~63u;

    uint32_t slot = 0;
    bool writes_pending = false;
    uint32_t k = 0, first = 0;  // job k covers the global units [first, first + units_k)
    for (uint32_t g = core;; g += cores) {
        while (k < jobs && g >= first + get_arg_val<uint32_t>(job_arg0 + job_args * k + 6)) {
            first += get_arg_val<uint32_t>(job_arg0 + job_args * k + 6);
            ++k;
        }
        if (k >= jobs) {
            break;
        }
        const uint32_t a = job_arg0 + job_args * k;
        const uint32_t u = g - first;
        const auto src_kv = TensorAccessor(kv_args, get_arg_val<uint32_t>(a), row_bytes);
        const auto src_ik = TensorAccessor(ik_args, get_arg_val<uint32_t>(a + 1), tile_bytes);
        const uint32_t src_row = get_arg_val<uint32_t>(a + 2) + u * group_rows;
        const auto dst_kv = TensorAccessor(kv_args, get_arg_val<uint32_t>(a + 3), row_bytes);
        const auto dst_ik = TensorAccessor(ik_args, get_arg_val<uint32_t>(a + 4), tile_bytes);
        const uint32_t dst_row = get_arg_val<uint32_t>(a + 5) + u * group_rows;
        const uint32_t buffer = base + slot * unit_bytes;
        for (uint32_t r = 0; r < group_rows; ++r) {
            noc.async_read(src_kv, CoreLocalMem<uint32_t>(buffer + r * row_bytes), row_bytes, {.page_id = src_row + r}, {});
        }
        for (uint32_t c = 0; c < ik_tiles; ++c) {
            noc.async_read(
                src_ik,
                CoreLocalMem<uint32_t>(buffer + group_rows * row_bytes + c * tile_bytes),
                tile_bytes,
                {.page_id = (src_row / group_rows) * ik_tiles + c},
                {});
        }
        noc.async_read_barrier();
        if (writes_pending) {
            noc.async_write_barrier();  // the other buffer's writes: it is read into next
        }
        for (uint32_t r = 0; r < group_rows; ++r) {
            noc.async_write(CoreLocalMem<uint32_t>(buffer + r * row_bytes), dst_kv, row_bytes, {}, {.page_id = dst_row + r});
        }
        for (uint32_t c = 0; c < ik_tiles; ++c) {
            noc.async_write(
                CoreLocalMem<uint32_t>(buffer + group_rows * row_bytes + c * tile_bytes),
                dst_ik,
                tile_bytes,
                {},
                {.page_id = (dst_row / group_rows) * ik_tiles + c});
        }
        writes_pending = true;
        slot ^= 1;
    }
    noc.async_write_barrier();
}
