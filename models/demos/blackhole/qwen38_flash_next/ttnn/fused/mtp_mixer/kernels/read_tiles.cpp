// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// mtp_mixer P1 reader: reads `count` consecutive pages of a TILE tensor into one CB, `batch` pages per push, after an
// optional reduce-scaler tile (rmsnorm_pre_allgather's SUM / REDUCE_ROW scaler, the caller's float bits: 1.0); with a
// copy tensor it also writes every page it read, unchanged, to `copy_first + i` of that tensor (the staging tensor the
// all-gather moves).  The CB holds all `count` pages (the compute pops them at the end), so no slot is reused while
// its copy is in flight.
// Compile-time args: 0 cb, 1 scaler cb (0xFF: none), 2 copy (0/1), 3.. TensorAccessorArgs of the source, then of the
//   copy tensor (repeats the source when copy is 0).
// Runtime args: 0 source addr, 1 first page, 2 count, 3 batch (divides count), 4 scaler float bits, 5 copy addr,
//   6 copy first page.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "api/core_local_mem.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"

constexpr uint32_t cb_id = get_compile_time_arg_val(0);
constexpr uint32_t scaler_cb = get_compile_time_arg_val(1);
constexpr uint32_t copy = get_compile_time_arg_val(2);

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<3>();
    constexpr auto copy_args = TensorAccessorArgs<args.next_compile_time_args_offset()>();
    const uint32_t addr = get_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    const uint32_t batch = get_arg_val<uint32_t>(3);
    if constexpr (scaler_cb != 0xFF) {
        dataflow_kernel_lib::prepare_reduce_scaler<scaler_cb, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(
            __builtin_bit_cast(float, get_arg_val<uint32_t>(4)));
    }
    const auto accessor = TensorAccessor(args, addr);
    const auto copy_accessor = TensorAccessor(copy_args, get_arg_val<uint32_t>(5));
    const uint32_t copy_first = get_arg_val<uint32_t>(6);
    const uint32_t tile_bytes = get_tile_size(cb_id);
    const Noc noc;
    DataflowBuffer cb(cb_id);
    for (uint32_t done = 0; done < count; done += batch) {
        cb.reserve_back(batch);
        for (uint32_t t = 0; t < batch; ++t) {
            noc.async_read(accessor, cb, tile_bytes, {.page_id = first + done + t}, {.offset_bytes = t * tile_bytes});
        }
        noc.async_read_barrier();
        if constexpr (copy) {
            for (uint32_t t = 0; t < batch; ++t) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(cb.get_write_ptr() + t * tile_bytes),
                    copy_accessor,
                    tile_bytes,
                    {},
                    {.page_id = copy_first + done + t});
            }
        }
        cb.push_back(batch);
    }
    if constexpr (copy) {
        noc.async_write_barrier();
    }
}
