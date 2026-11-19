// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The branch worker's reader of ttnn/fused/gr_recip_last's split front (TP2): one worker per (branch, output column
// tile).  It reserves the u-row CB (the branch's u row, multicast by the branch's norm core), the recip CB (one tile,
// multicast by the same core) and, on the fold workers (branch 0), the remote-products CB (the other branches' scaled
// partials, written by their workers); optionally generates the fold's zero tile; streams the core's weight column
// (the branch's K rows of one output column tile) and pushes the u row as soon as it has landed (polled between the
// weight batches, so the matmul follows the weight as it arrives), then the recip, then the remote products.
// Compile-time args: 0 u-row cb, 1 u-row tiles, 2 u-row semaphore id, 3 recip cb, 4 recip semaphore id, 5 remote cb
//   (0xFF none), 6 remote tiles, 7 remote semaphore id, 8 zero-tile cb (0xFF none), 9 weight cb, 10.. the weight's
//   TensorAccessorArgs.
// Runtime args: 0 weight address, 1 tiles, 2 first page, 3 page stride, 4 batch (divides tiles).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/semaphore.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"

constexpr uint32_t u_cb = get_compile_time_arg_val(0);
constexpr uint32_t u_tiles = get_compile_time_arg_val(1);
constexpr uint32_t u_semaphore_id = get_compile_time_arg_val(2);
constexpr uint32_t recip_cb = get_compile_time_arg_val(3);
constexpr uint32_t recip_semaphore_id = get_compile_time_arg_val(4);
constexpr uint32_t remote_cb = get_compile_time_arg_val(5);
constexpr uint32_t remote_tiles = get_compile_time_arg_val(6);
constexpr uint32_t remote_semaphore_id = get_compile_time_arg_val(7);
constexpr uint32_t zero_cb = get_compile_time_arg_val(8);
constexpr uint32_t weight_cb = get_compile_time_arg_val(9);
constexpr uint32_t accessor_args_base = 10;

void kernel_main() {
    DataflowBuffer u_row(u_cb);
    DataflowBuffer recip(recip_cb);
    Semaphore<> u_landed(u_semaphore_id);
    Semaphore<> recip_landed(recip_semaphore_id);
    u_row.reserve_back(u_tiles);
    recip.reserve_back(1);
    if constexpr (remote_cb != 0xFF) {
        DataflowBuffer remote(remote_cb);
        remote.reserve_back(remote_tiles);
    }
    if constexpr (zero_cb != 0xFF) {
        dataflow_kernel_lib::prepare_zero_tile<zero_cb>();
    }
    bool u_pushed = false;
    {
        constexpr auto args = TensorAccessorArgs<accessor_args_base>();
        const auto weight = TensorAccessor(args, get_arg_val<uint32_t>(0));
        const uint32_t tiles = get_arg_val<uint32_t>(1);
        const uint32_t first = get_arg_val<uint32_t>(2);
        const uint32_t stride = get_arg_val<uint32_t>(3);
        const uint32_t batch = get_arg_val<uint32_t>(4);
        const uint32_t tile_bytes = get_tile_size(weight_cb);
        const Noc noc;
        DataflowBuffer column(weight_cb);
        for (uint32_t t = 0; t < tiles; t += batch) {
            column.reserve_back(batch);
            for (uint32_t i = 0; i < batch; ++i) {
                noc.async_read(
                    weight, column, tile_bytes, {.page_id = first + (t + i) * stride}, {.offset_bytes = i * tile_bytes});
            }
            noc.async_read_barrier();
            column.push_back(batch);
            if (!u_pushed && u_landed.value() >= 1) {
                u_row.push_back(u_tiles);
                u_pushed = true;
            }
        }
    }
    if (!u_pushed) {
        u_landed.wait(1);
        u_row.push_back(u_tiles);
    }
    recip_landed.wait(1);
    recip.push_back(1);
    if constexpr (remote_cb != 0xFF) {
        DataflowBuffer remote(remote_cb);
        Semaphore<> remote_landed(remote_semaphore_id);
        remote_landed.wait(remote_tiles);
        remote.push_back(remote_tiles);
    }
}
