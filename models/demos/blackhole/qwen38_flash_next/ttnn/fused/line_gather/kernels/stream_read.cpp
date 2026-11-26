// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// line_gather reader (NCRISC): this core's local tiles into the scratch CB, read_batch packets per push (stream.h).
// Named compile-time args: cb, ppt, width, group, inner, outer_stride, rank_stride, local_copy, read_batch, ready_sem
// (the first of width / group per-group semaphore ids).
// Compile-time args: TensorAccessorArgs of the local tensor, then of the gathered tensor.
// Runtime args: 0 local addr, 1 gathered addr, 2 first row tile, 3 row tiles, 4 rank, 5 producers (0: the local
// tensor is complete at launch).

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/semaphore.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "stream.h"

void kernel_main() {
    const uint32_t local_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t r0 = get_arg_val<uint32_t>(2);
    const uint32_t rows = get_arg_val<uint32_t>(3);
    const uint32_t rank = get_arg_val<uint32_t>(4);
    const uint32_t producers = get_arg_val<uint32_t>(5);
    constexpr uint32_t cb = get_named_compile_time_arg_val("cb");
    constexpr uint32_t ppt = get_named_compile_time_arg_val("ppt");
    constexpr uint32_t width = get_named_compile_time_arg_val("width");
    constexpr uint32_t group = get_named_compile_time_arg_val("group");
    constexpr uint32_t inner = get_named_compile_time_arg_val("inner");
    constexpr uint32_t outer_stride = get_named_compile_time_arg_val("outer_stride");
    constexpr uint32_t rank_stride = get_named_compile_time_arg_val("rank_stride");
    constexpr uint32_t local_copy = get_named_compile_time_arg_val("local_copy");
    constexpr uint32_t ready_sem = get_named_compile_time_arg_val("ready_sem");
    static_assert(group % ppt == 0 && width % group == 0, "whole packets per group, whole groups per row");
    constexpr auto local_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<local_args.next_compile_time_args_offset()>();
    const auto local = TensorAccessor(local_args, local_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    const uint32_t tile_bytes = get_tile_size(cb);
    const Noc noc;
    DataflowBuffer scratch(cb);
    const uint32_t packets = rows * (width / ppt);
    constexpr uint32_t batch = get_named_compile_time_arg_val("read_batch");  // packets per read barrier
    uint32_t ready_groups = 0;
    for (uint32_t p0 = 0; p0 < packets; p0 += batch) {
        const uint32_t n = packets - p0 < batch ? packets - p0 : batch;
        scratch.reserve_back(n * ppt);
        const uint32_t l1 = scratch.get_write_ptr();
        for (uint32_t k = 0; k < n; ++k) {
            uint32_t g;
            const uint32_t t0 = line_gather::packet_tile<width, group, ppt>(p0 + k, r0, rows, g);
            if (producers != 0 && g + 1 > ready_groups) {
                Semaphore<> ready(ready_sem + g);
                ready.wait_min(producers);  // every producer's group g landed
                ready_groups = g + 1;
            }
            for (uint32_t i = 0; i < ppt; ++i) {
                noc.async_read(
                    local, scratch, tile_bytes, {.page_id = t0 + i}, {.offset_bytes = (k * ppt + i) * tile_bytes});
            }
        }
        if constexpr (local_copy != 0) {
            noc.async_writes_flushed();  // the previous batch's local copy left its slot (CB holds >= 2 read batches)
        }
        noc.async_read_barrier();
        if constexpr (local_copy != 0) {
            for (uint32_t k = 0; k < n; ++k) {
                uint32_t g;
                const uint32_t t0 = line_gather::packet_tile<width, group, ppt>(p0 + k, r0, rows, g);
                for (uint32_t i = 0; i < ppt; ++i) {
                    noc.async_write(
                        CoreLocalMem<uint32_t>(l1 + (k * ppt + i) * tile_bytes),
                        out,
                        tile_bytes,
                        {},
                        {.page_id = line_gather::gathered_page(t0 + i, inner, outer_stride, rank_stride, rank)});
                }
            }
        }
        scratch.push_back(n * ppt);
    }
    noc.async_write_barrier();
}
