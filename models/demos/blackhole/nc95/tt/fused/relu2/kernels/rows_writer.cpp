// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 fused clamped relu^2, rows mode writer (N26): the reader's units, written back to the same tile positions.
// Compile-time args: 0 SR, 1 NT, 2 RB; TensorAccessorArgs of the output. Runtime args: output address, u0, nu.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t SR = get_compile_time_arg_val(0);
constexpr uint32_t NT = get_compile_time_arg_val(1);
constexpr uint32_t RB = get_compile_time_arg_val(2);
constexpr uint32_t NB = (SR + RB - 1) / RB;
constexpr uint32_t cb_out = 16;
constexpr uint32_t tile_bytes = 2048;
}  // namespace

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t u0 = get_arg_val<uint32_t>(1);
    const uint32_t nu = get_arg_val<uint32_t>(2);
    constexpr auto out_args = TensorAccessorArgs<3>();
    const auto OUT = TensorAccessor(out_args, out_addr);
    for (uint32_t u = u0; u < u0 + nu; ++u) {
        const uint32_t c = u / NB, r0 = (u % NB) * RB;
        const uint32_t k = (SR - r0) < RB ? (SR - r0) : RB;
        CircularBuffer(cb_out).wait_front(RB);
        const uint32_t l1 = CircularBuffer(cb_out).get_read_ptr();
        for (uint32_t r = 0; r < k; ++r) {
            noc_async_write(l1 + r * tile_bytes, OUT.get_noc_addr((r0 + r) * NT + c), tile_bytes);
        }
        noc_async_write_barrier();
        CircularBuffer(cb_out).pop_front(RB);
    }
}
