// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// mtp_mixer P2 norm core writer: multicasts the core's normalised bf16 tiles, `batch` at a time as the compute packs
// them, into the activation CB of its matmul rectangle (the same L1 address on every core that declares it) at the
// core's tile offset, then raises the rectangle's semaphore by one on every core of it (unicast increments: the simulator has no
// multicast atomics).  With
// `debug` it also writes the tiles to consecutive pages of a TILE tensor (the stage test's view).
// Compile-time args: 0 out cb, 1 act cb, 2 semaphore id, 3 batch, 4 debug (0/1), 5.. TensorAccessorArgs (debug tensor;
//   any tensor when debug is 0).
// Runtime args: 0 count, 1 dst tile offset, 2-5 NoC x0 y0 x1 y1 of the rectangle, 6 debug addr, 7 debug first page.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/semaphore.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_out = get_compile_time_arg_val(0);
constexpr uint32_t cb_act = get_compile_time_arg_val(1);
constexpr uint32_t semaphore_id = get_compile_time_arg_val(2);
constexpr uint32_t batch = get_compile_time_arg_val(3);
constexpr uint32_t debug = get_compile_time_arg_val(4);

void kernel_main() {
    constexpr auto debug_args = TensorAccessorArgs<5>();
    const uint32_t count = get_arg_val<uint32_t>(0);
    const uint32_t offset = get_arg_val<uint32_t>(1);
    const uint32_t x0 = get_arg_val<uint32_t>(2);
    const uint32_t y0 = get_arg_val<uint32_t>(3);
    const uint32_t x1 = get_arg_val<uint32_t>(4);
    const uint32_t y1 = get_arg_val<uint32_t>(5);
    const auto debug_tensor = TensorAccessor(debug_args, get_arg_val<uint32_t>(6));
    const uint32_t debug_first = get_arg_val<uint32_t>(7);
    const uint32_t num_dests = (x1 - x0 + 1) * (y1 - y0 + 1);

    const Noc noc;
    DataflowBuffer out(cb_out);
    DataflowBuffer act(cb_act);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    constexpr bool from_far_corner = noc_index != 0;  // NOC_1: start at the bottom-right corner
    for (uint32_t done = 0; done < count; done += batch) {
        const uint32_t n = count - done < batch ? count - done : batch;
        out.wait_front(n);
        noc.async_write_multicast(
            CoreLocalMem<uint32_t>(out.get_read_ptr()),
            act,
            n * tile_bytes,
            num_dests,
            {},
            {.noc_x_start = from_far_corner ? x1 : x0,
             .noc_y_start = from_far_corner ? y1 : y0,
             .noc_x_end = from_far_corner ? x0 : x1,
             .noc_y_end = from_far_corner ? y0 : y1,
             .offset_bytes = (offset + done) * tile_bytes});
        if constexpr (debug) {
            for (uint32_t t = 0; t < n; ++t) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(out.get_read_ptr() + t * tile_bytes),
                    debug_tensor,
                    tile_bytes,
                    {},
                    {.page_id = debug_first + done + t});
            }
        }
        noc.async_write_barrier();
        out.pop_front(n);
    }
    Semaphore<> landed(semaphore_id);
    for (uint32_t x = x0; x <= x1; ++x) {
        for (uint32_t y = y0; y <= y1; ++y) {
            landed.up(noc, x, y, 1);
        }
    }
    noc.async_atomic_barrier();
}
