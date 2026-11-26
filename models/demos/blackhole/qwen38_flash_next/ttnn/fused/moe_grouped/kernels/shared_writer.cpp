// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// T10 moe_grouped shared rows, writer: per row tile the gate_tiles intermediate tiles (cb_inter) -> the [rows,
// gate_tiles * 32] intermediate, then the sigmoid tile (cb_sig) -> the [rows, 1] gate (one tile per row tile).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t inter_addr = get_arg_val<uint32_t>(0);
    const uint32_t sig_addr = get_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(2);
    const uint32_t count = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_inter = get_named_compile_time_arg_val("cb_inter");
    constexpr uint32_t cb_sig = get_named_compile_time_arg_val("cb_sig");
    constexpr uint32_t gate_tiles = get_named_compile_time_arg_val("gate_tiles");
    constexpr uint32_t tile_bytes = 2048;

    constexpr auto inter_args = TensorAccessorArgs<0>();
    constexpr auto sig_args = TensorAccessorArgs<inter_args.next_compile_time_args_offset()>();
    const auto inter = TensorAccessor(inter_args, inter_addr, tile_bytes);
    const auto sig = TensorAccessor(sig_args, sig_addr, tile_bytes);

    for (uint32_t rt = first; rt < first + count; ++rt) {
        for (uint32_t c = 0; c < gate_tiles; ++c) {
            cb_wait_front(cb_inter, 1);
            noc_async_write(get_read_ptr(cb_inter), inter.get_noc_addr(rt * gate_tiles + c), tile_bytes);
            noc_async_writes_flushed();
            cb_pop_front(cb_inter, 1);
        }
        cb_wait_front(cb_sig, 1);
        noc_async_write(get_read_ptr(cb_sig), sig.get_noc_addr(rt), tile_bytes);
        noc_async_writes_flushed();
        cb_pop_front(cb_sig, 1);
    }
    noc_async_write_barrier();
}
