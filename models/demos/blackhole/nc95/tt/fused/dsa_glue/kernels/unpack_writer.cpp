// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 DSA prefill glue (N26), unpack writer: a unit's 8 tiles to the TILE output [1, 1, rows, hq * 256] at row tile
// r0t + rt, column tiles h * 8 .. h * 8 + 7.
// Named args: hq. Runtime: dst, u0, nu, r0t.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t hq = get_named_compile_time_arg_val("hq");
constexpr uint32_t cb_out = 16;
constexpr uint32_t tile_bytes = 2048;
}  // namespace

void kernel_main() {
    const uint32_t dst = get_arg_val<uint32_t>(0);
    const uint32_t u0 = get_arg_val<uint32_t>(1);
    const uint32_t nu = get_arg_val<uint32_t>(2);
    const uint32_t r0t = get_arg_val<uint32_t>(3);
    constexpr auto args = TensorAccessorArgs<0>();
    const auto D = TensorAccessor(args, dst);
    for (uint32_t u = u0; u < u0 + nu; ++u) {
        const uint32_t t0 = (r0t + u / hq) * (hq * 8) + (u % hq) * 8;
        cb_wait_front(cb_out, 8);
        const uint32_t l1 = get_read_ptr(cb_out);
        for (uint32_t j = 0; j < 8; ++j) {
            noc_async_write(l1 + j * tile_bytes, D.get_noc_addr(t0 + j), tile_bytes);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, 8);
    }
}
