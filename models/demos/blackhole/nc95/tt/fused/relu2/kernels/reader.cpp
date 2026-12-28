// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 fused clamped relu^2, reader. Column tiles [c0, c0 + nc) of the input (bf16 tiles, NT column tiles per row).
// SR row tiles per column, whole tiles.
// Compile-time args: 0 SR, 1 NT; TensorAccessorArgs of the input.
// Runtime args: input address, c0, nc.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t SR = get_compile_time_arg_val(0);
constexpr uint32_t NT = get_compile_time_arg_val(1);
constexpr uint32_t cb_in = 0;
constexpr uint32_t tile_bytes = 2048;
}  // namespace

void kernel_main() {
    const uint32_t in_addr = get_arg_val<uint32_t>(0);
    const uint32_t c0 = get_arg_val<uint32_t>(1);
    const uint32_t nc = get_arg_val<uint32_t>(2);
    constexpr auto in_args = TensorAccessorArgs<2>();
    const auto IN = TensorAccessor(in_args, in_addr);
    for (uint32_t c = c0; c < c0 + nc; ++c) {
        CircularBuffer(cb_in).reserve_back(SR);
        const uint32_t l1 = CircularBuffer(cb_in).get_write_ptr();
        for (uint32_t r = 0; r < SR; ++r) {
            noc_async_read(IN.get_noc_addr(r * NT + c), l1 + r * tile_bytes, tile_bytes);
        }
        noc_async_read_barrier();
        CircularBuffer(cb_in).push_back(SR);
    }
}
