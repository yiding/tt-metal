// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// mtp_mixer P2 matmul core writer: sends the core's m_tiles bf16 output tiles into the add core's CB (the same L1
// address on every core that declares it) at a tile offset, then raises the add core's semaphore by one.  With `debug`
// it also writes them to pages first + m * stride of a TILE tensor.
// Compile-time args: 0 out cb, 1 add cb, 2 semaphore id, 3 m_tiles, 4 debug, 5.. TensorAccessorArgs (debug tensor).
// Runtime args: 0 add core NoC x, 1 NoC y, 2 dst tile offset, 3 debug addr, 4 debug first page, 5 debug stride.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/semaphore.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_out = get_compile_time_arg_val(0);
constexpr uint32_t cb_add = get_compile_time_arg_val(1);
constexpr uint32_t semaphore_id = get_compile_time_arg_val(2);
constexpr uint32_t m_tiles = get_compile_time_arg_val(3);
constexpr uint32_t debug = get_compile_time_arg_val(4);

void kernel_main() {
    constexpr auto debug_args = TensorAccessorArgs<5>();
    const uint32_t x = get_arg_val<uint32_t>(0);
    const uint32_t y = get_arg_val<uint32_t>(1);
    const uint32_t offset = get_arg_val<uint32_t>(2);
    const auto debug_tensor = TensorAccessor(debug_args, get_arg_val<uint32_t>(3));
    const uint32_t debug_first = get_arg_val<uint32_t>(4);
    const uint32_t debug_stride = get_arg_val<uint32_t>(5);
    const Noc noc;
    DataflowBuffer out(cb_out);
    DataflowBuffer add(cb_add);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    const uint32_t dst = add.get_write_ptr();
    out.wait_front(m_tiles);
    const uint32_t src = out.get_read_ptr();
    noc.async_write(
        CoreLocalMem<uint32_t>(src),
        UnicastEndpoint{},
        m_tiles * tile_bytes,
        {},
        {.noc_x = x, .noc_y = y, .addr = dst + offset * tile_bytes});
    if constexpr (debug) {
        for (uint32_t m = 0; m < m_tiles; ++m) {
            noc.async_write(
                CoreLocalMem<uint32_t>(src + m * tile_bytes),
                debug_tensor,
                tile_bytes,
                {},
                {.page_id = debug_first + m * debug_stride});
        }
    }
    noc.async_write_barrier();
    Semaphore<> landed(semaphore_id);
    landed.up(noc, x, y, 1);
    noc.async_atomic_barrier();
    out.pop_front(m_tiles);
}
