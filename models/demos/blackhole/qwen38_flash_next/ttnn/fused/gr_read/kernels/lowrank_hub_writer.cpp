// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// A one-tile low-rank producer's writer (low_rank_gate's pipelined form).  A leaf writes its packed tile into the hub
// core's low-rank CB (the same L1 address on every core that declares it) at its tile offset and raises the hub's
// semaphore; the hub writes its own tile there too, waits for the leaves, multicasts the whole row once into each
// consumer rectangle and, once those writes are acknowledged, sets its flag semaphore to 1 and multicasts that value to
// the same rectangles (one multicast of the row: many small multicasts into a rectangle that streams its weights
// stall behind the read traffic).  The injection producer also writes its injection tile to the injection tensor.
// Rectangles are NoC-0 coordinates from noc_probe.cpp, top-left first; on NOC_1 the start/end corners are swapped.
// Compile-time args: 0 src cb, 1 row cb, 2 row tiles, 3 injection cb (0xFF none), 4 hub (0/1), 5 hub semaphore id,
//   6 flag semaphore id, 7 rectangles (hub: 1..2), 8.. TensorAccessorArgs (injection).
// Runtime args: 0 tile offset, 1 injection addr, 2-3 hub NoC x y (leaf), 4.. per rectangle x0 y0 x1 y1 (hub).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/semaphore.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t src_cb = get_compile_time_arg_val(0);
constexpr uint32_t row_cb = get_compile_time_arg_val(1);
constexpr uint32_t row_tiles = get_compile_time_arg_val(2);
constexpr uint32_t inject_cb = get_compile_time_arg_val(3);
constexpr bool hub = get_compile_time_arg_val(4) != 0;
constexpr uint32_t hub_sem_id = get_compile_time_arg_val(5);
constexpr uint32_t flag_id = get_compile_time_arg_val(6);
constexpr uint32_t rects = get_compile_time_arg_val(7);

void kernel_main() {
    constexpr auto inject_args = TensorAccessorArgs<8>();
    const uint32_t tile_offset = get_arg_val<uint32_t>(0);
    const Noc noc;
    DataflowBuffer src(src_cb);
    DataflowBuffer row(row_cb);
    const uint32_t tile_bytes = get_tile_size(src_cb);
    const uint32_t row_addr = row.get_write_ptr();
    Semaphore<> hub_sem(hub_sem_id);

    src.wait_front(1);
    const uint32_t src_addr = src.get_read_ptr();
    if constexpr (!hub) {
        const uint32_t hub_x = get_arg_val<uint32_t>(2);
        const uint32_t hub_y = get_arg_val<uint32_t>(3);
        noc_async_write(src_addr, get_noc_addr(hub_x, hub_y, row_addr + tile_offset * tile_bytes), tile_bytes);
        noc.async_write_barrier();
        hub_sem.up(noc, hub_x, hub_y, 1);
    } else {
        noc_async_write(src_addr, get_noc_addr(row_addr + tile_offset * tile_bytes), tile_bytes);
        noc.async_write_barrier();
        hub_sem.wait(row_tiles - 1);
        constexpr bool from_far_corner = noc_index != 0;  // NOC_1: start at the bottom-right corner
        for (uint32_t r = 0; r < rects; ++r) {
            const uint32_t x0 = get_arg_val<uint32_t>(4 + 4 * r);
            const uint32_t y0 = get_arg_val<uint32_t>(5 + 4 * r);
            const uint32_t x1 = get_arg_val<uint32_t>(6 + 4 * r);
            const uint32_t y1 = get_arg_val<uint32_t>(7 + 4 * r);
            noc.async_write_multicast(
                CoreLocalMem<uint32_t>(row_addr),
                row,
                row_tiles * tile_bytes,
                (x1 - x0 + 1) * (y1 - y0 + 1),
                {},
                {.noc_x_start = from_far_corner ? x1 : x0,
                 .noc_y_start = from_far_corner ? y1 : y0,
                 .noc_x_end = from_far_corner ? x0 : x1,
                 .noc_y_end = from_far_corner ? y0 : y1});
        }
        noc.async_write_barrier();
        Semaphore<> flag(flag_id);
        flag.set(1);
        for (uint32_t r = 0; r < rects; ++r) {
            const uint32_t x0 = get_arg_val<uint32_t>(4 + 4 * r);
            const uint32_t y0 = get_arg_val<uint32_t>(5 + 4 * r);
            const uint32_t x1 = get_arg_val<uint32_t>(6 + 4 * r);
            const uint32_t y1 = get_arg_val<uint32_t>(7 + 4 * r);
            flag.set_multicast(
                noc,
                from_far_corner ? x1 : x0,
                from_far_corner ? y1 : y0,
                from_far_corner ? x0 : x1,
                from_far_corner ? y0 : y1,
                (x1 - x0 + 1) * (y1 - y0 + 1));
        }
    }
    if constexpr (inject_cb != 0xFF) {
        const auto injection = TensorAccessor(inject_args, get_arg_val<uint32_t>(1));
        DataflowBuffer inj(inject_cb);
        inj.wait_front(1);
        noc.async_write(inj, injection, get_tile_size(inject_cb), {}, {.page_id = 0});
        noc.async_write_barrier();
        inj.pop_front(1);
    }
    noc.async_write_barrier();
    noc.async_atomic_barrier();
    src.pop_front(1);
}
