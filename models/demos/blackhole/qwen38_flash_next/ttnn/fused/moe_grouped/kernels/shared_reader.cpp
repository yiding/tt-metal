// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// T10 moe_grouped shared rows, reader: for each row tile of this core's range, the row-group shared linear's
// [gate | up | scalar | 0] tiles (bf16 TILE [rows, 2 * gate_tiles * 32 + 32], interleaved): per c < gate_tiles the
// pair (gate c, up gate_tiles + c) -> cb_gate / cb_up, then the scalar tile (2 * gate_tiles) -> cb_scalar.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(1);  // row tiles [first, first + count)
    const uint32_t count = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_gate = get_named_compile_time_arg_val("cb_gate");
    constexpr uint32_t cb_up = get_named_compile_time_arg_val("cb_up");
    constexpr uint32_t cb_scalar = get_named_compile_time_arg_val("cb_scalar");
    constexpr uint32_t gate_tiles = get_named_compile_time_arg_val("gate_tiles");
    constexpr uint32_t width_tiles = 2 * gate_tiles + 1;
    constexpr uint32_t tile_bytes = 2048;

    constexpr auto src_args = TensorAccessorArgs<0>();
    const auto src = TensorAccessor(src_args, src_addr, tile_bytes);

    for (uint32_t rt = first; rt < first + count; ++rt) {
        const uint32_t base = rt * width_tiles;
        for (uint32_t c = 0; c < gate_tiles; ++c) {
            cb_reserve_back(cb_gate, 1);
            cb_reserve_back(cb_up, 1);
            noc_async_read(src.get_noc_addr(base + c), get_write_ptr(cb_gate), tile_bytes);
            noc_async_read(src.get_noc_addr(base + gate_tiles + c), get_write_ptr(cb_up), tile_bytes);
            noc_async_read_barrier();
            cb_push_back(cb_gate, 1);
            cb_push_back(cb_up, 1);
        }
        cb_reserve_back(cb_scalar, 1);
        noc_async_read(src.get_noc_addr(base + 2 * gate_tiles), get_write_ptr(cb_scalar), tile_bytes);
        noc_async_read_barrier();
        cb_push_back(cb_scalar, 1);
    }
}
