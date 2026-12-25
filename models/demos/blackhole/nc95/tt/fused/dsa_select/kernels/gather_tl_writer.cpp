// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 dsa_gather v2, hardware-tilize variant (N30 A/B only): writer. Each unit's 16 tilized tiles from cb_out:
// 0..7 -> vg, 8..15 -> kg.
// Compile-time args: TensorAccessorArgs kg, vg. Named: cb_out.
// Runtime args: kg, vg addresses, first unit, unit stride, unit count.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    const uint32_t kg_addr = get_arg_val<uint32_t>(0);
    const uint32_t vg_addr = get_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(2);
    const uint32_t stride = get_arg_val<uint32_t>(3);
    const uint32_t total = get_arg_val<uint32_t>(4);
    constexpr auto kg_args = TensorAccessorArgs<0>();
    constexpr auto vg_args = TensorAccessorArgs<kg_args.next_compile_time_args_offset()>();
    const auto kg = TensorAccessor(kg_args, kg_addr);
    const auto vg = TensorAccessor(vg_args, vg_addr);
    constexpr uint32_t tile_bytes = 2048;
    for (uint32_t u = first; u < total; u += stride) {
        cb_wait_front(cb_out, 16);
        const uint32_t src = get_read_ptr(cb_out);
        for (uint32_t ct = 0; ct < 8; ++ct) {
            noc_async_write(src + ct * tile_bytes, vg.get_noc_addr(u * 8 + ct), tile_bytes);
            noc_async_write(src + (8 + ct) * tile_bytes, kg.get_noc_addr(u * 8 + ct), tile_bytes);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, 16);
    }
}
