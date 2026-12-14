// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// normalize_down's relayed down matmul, a worker's writer (down_relay_compute.cpp). A stage > 0 first takes the
// previous stage's partial: that worker writes it into this core's relay CB page (the CB has the same L1 address on
// every worker) and raises this core's relay semaphore; the writer then pushes the page to the compute. Its own
// partial goes to the next stage the same way, or, on the last stage, to the partial tensor's page.
// Compile-time args: 0 out cb, 1 relay cb (declared on every worker), 2 receives (0: stage 0), 3 last stage (0/1),
//   4 relay semaphore id, 5.. TensorAccessorArgs (partial).
// Runtime args: 0-1 next stage's NoC x y (NoC-0, from noc_probe.cpp; not last), 2 partial addr, 3 partial page (last).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/semaphore.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t out_cb = get_compile_time_arg_val(0);
constexpr uint32_t relay_cb = get_compile_time_arg_val(1);
constexpr bool receives = get_compile_time_arg_val(2) != 0;
constexpr bool last = get_compile_time_arg_val(3) != 0;
constexpr uint32_t relay_sem_id = get_compile_time_arg_val(4);

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<5>();
    const Noc noc;
    Semaphore<> landed(relay_sem_id);
    DataflowBuffer out(out_cb);
    const uint32_t tile_bytes = get_tile_size(out_cb);
    DataflowBuffer relay(relay_cb);
    // the relay CB's page 0 (the same address on the next stage: the CB is declared on every worker)
    const uint32_t relay_addr = relay.get_write_ptr();
    if constexpr (receives) {
        relay.reserve_back(1);
        landed.wait(1);
        relay.push_back(1);
    }
    out.wait_front(1);
    if constexpr (last) {
        const auto partial = TensorAccessor(args, get_arg_val<uint32_t>(2));
        noc.async_write(out, partial, tile_bytes, {.offset_bytes = 0}, {.page_id = get_arg_val<uint32_t>(3)});
        noc.async_write_barrier();
    } else {
        const uint32_t next_x = get_arg_val<uint32_t>(0);
        const uint32_t next_y = get_arg_val<uint32_t>(1);
        noc_async_write(out.get_read_ptr(), get_noc_addr(next_x, next_y, relay_addr), tile_bytes);
        noc.async_write_barrier();
        landed.up(noc, next_x, next_y, 1);
    }
    out.pop_front(1);
}
