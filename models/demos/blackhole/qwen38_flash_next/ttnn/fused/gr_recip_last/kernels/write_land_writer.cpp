// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The write cores' writer of ttnn/fused/gr_recip_last's gr_write_front form (D4): ttnn/fused/gr_write's writer (unit u
// = branch u % branches, hidden column u / branches; its output tile to page hidden_tiles * branch + column of the new
// residual) plus, per tile, the same bytes NoC-written into the branch's norm core at the residual CB's address (one
// address on every core that declares it) + column * tile bytes, and that norm core's semaphore raised by one once
// the tile is acknowledged. D4 batched: the CB holds every unit's page; all the writes go out behind one barrier.
// Named compile-time args: cb_out, cb_land (the norm cores' residual CB), hidden_tiles, branches, land_semaphore.
// Compile-time args: TensorAccessorArgs of the new residual.
// Runtime args: 0 out address, 1 first unit, 2 units, 3.. the norm cores' NoC (x, y), branch order.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "api/semaphore.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t first_unit = get_arg_val<uint32_t>(1);
    const uint32_t units = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t cb_land = get_named_compile_time_arg_val("cb_land");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t branches = get_named_compile_time_arg_val("branches");
    constexpr uint32_t land_semaphore = get_named_compile_time_arg_val("land_semaphore");
    constexpr auto out_args = TensorAccessorArgs<0>();

    const auto out = TensorAccessor(out_args, out_addr);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    const uint32_t land_base = DataflowBuffer(cb_land).get_write_ptr();
    const Noc noc;
    DataflowBuffer out_tile(cb_out);
    Semaphore<> landed(land_semaphore);
    // every unit's tile first (the CB holds `units` pages), then one barrier for all the writes before the
    // semaphores: the norm cores see each tile only after its bytes are acknowledged, as before
    out_tile.wait_front(units);
    const uint32_t out_base = out_tile.get_read_ptr();
    for (uint32_t i = 0; i < units; ++i) {
        const uint32_t u = first_unit + i;
        const uint32_t branch = u % branches, column = u / branches;
        const uint32_t x = get_arg_val<uint32_t>(3 + 2 * branch), y = get_arg_val<uint32_t>(4 + 2 * branch);
        noc.async_write(
            CoreLocalMem<uint32_t>(out_base + i * tile_bytes),
            UnicastEndpoint{},
            tile_bytes,
            {},
            {.noc_x = x, .noc_y = y, .addr = land_base + column * tile_bytes});
        noc.async_write(
            out_tile, out, tile_bytes, {.offset_bytes = i * tile_bytes}, {.page_id = hidden_tiles * branch + column});
    }
    noc.async_write_barrier();
    for (uint32_t i = 0; i < units; ++i) {
        const uint32_t branch = (first_unit + i) % branches;
        landed.up(noc, get_arg_val<uint32_t>(3 + 2 * branch), get_arg_val<uint32_t>(4 + 2 * branch), 1);
    }
    out_tile.pop_front(units);
    noc.async_atomic_barrier();
}
