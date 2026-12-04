// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// mtp_mixer: writes `count` CB tiles to consecutive pages of a TILE tensor, each CB tile as `parts` pages (an fp32
// statistics tile is two pages of the bf16 staging tensor: its bytes, unchanged), `batch` CB tiles per wait.
// Compile-time args: 0 cb, 1 parts, 2.. TensorAccessorArgs of the destination.
// Runtime args: 0 destination addr, 1 first page, 2 count (CB tiles), 3 batch (divides count).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_id = get_compile_time_arg_val(0);
constexpr uint32_t parts = get_compile_time_arg_val(1);

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<2>();
    const uint32_t addr = get_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    const uint32_t batch = get_arg_val<uint32_t>(3);
    const auto accessor = TensorAccessor(args, addr);
    const uint32_t tile_bytes = get_tile_size(cb_id);
    const uint32_t page_bytes = tile_bytes / parts;
    const Noc noc;
    DataflowBuffer cb(cb_id);
    for (uint32_t done = 0; done < count; done += batch) {
        cb.wait_front(batch);
        for (uint32_t t = 0; t < batch; ++t) {
            for (uint32_t p = 0; p < parts; ++p) {
                noc.async_write(
                    cb,
                    accessor,
                    page_bytes,
                    {.offset_bytes = t * tile_bytes + p * page_bytes},
                    {.page_id = first + (done + t) * parts + p});
            }
        }
        noc.async_write_barrier();
        cb.pop_front(batch);
    }
}
