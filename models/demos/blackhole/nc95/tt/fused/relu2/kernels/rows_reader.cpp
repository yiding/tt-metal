// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 fused clamped relu^2, rows mode reader (N26: prefill rows). Work units (column c, row block b) of RB row tiles
// (a column's last block may hold fewer real tiles; every unit moves RB CB pages so the
// CB pages never wrap inside a unit: the extra pages' results are not written); a core takes units [u0, u0 + nu) in order u = c * NB + b.
// Compile-time args: 0 SR (row tiles), 1 NT (column tiles), 2 RB; TensorAccessorArgs of the input.
// Runtime args: input address, u0, nu.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t SR = get_compile_time_arg_val(0);
constexpr uint32_t NT = get_compile_time_arg_val(1);
constexpr uint32_t RB = get_compile_time_arg_val(2);
constexpr uint32_t NB = (SR + RB - 1) / RB;
constexpr uint32_t cb_in = 0;
constexpr uint32_t tile_bytes = 2048;
}  // namespace

void kernel_main() {
    const uint32_t in_addr = get_arg_val<uint32_t>(0);
    const uint32_t u0 = get_arg_val<uint32_t>(1);
    const uint32_t nu = get_arg_val<uint32_t>(2);
    constexpr auto in_args = TensorAccessorArgs<3>();
    const auto IN = TensorAccessor(in_args, in_addr);
    for (uint32_t u = u0; u < u0 + nu; ++u) {
        const uint32_t c = u / NB, r0 = (u % NB) * RB;
        const uint32_t k = (SR - r0) < RB ? (SR - r0) : RB;
        CircularBuffer(cb_in).reserve_back(RB);
        const uint32_t l1 = CircularBuffer(cb_in).get_write_ptr();
        for (uint32_t r = 0; r < k; ++r) {
            noc_async_read(IN.get_noc_addr((r0 + r) * NT + c), l1 + r * tile_bytes, tile_bytes);
        }
        noc_async_read_barrier();
        CircularBuffer(cb_in).push_back(RB);
    }
}
