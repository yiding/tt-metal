// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 fused clamped relu^2, writer: the reader's layout back (plain: whole tiles; gather: rows 0..1 of each slot's
// tile, 64 B per face column). Compile-time args as the reader's; TensorAccessorArgs of the output.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr bool gather = get_compile_time_arg_val(0) != 0;
constexpr uint32_t SR = get_compile_time_arg_val(1);
constexpr uint32_t NT = get_compile_time_arg_val(2);
constexpr uint32_t CT = gather ? (SR + 15) / 16 : SR;
constexpr uint32_t cb_out = 16;
constexpr uint32_t tile_bytes = 2048;

constexpr uint32_t compact_row_offset(uint32_t r) { return r < 16 ? r * 32 : 1024 + (r - 16) * 32; }
}  // namespace

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t c0 = get_arg_val<uint32_t>(1);
    const uint32_t nc = get_arg_val<uint32_t>(2);
    constexpr auto out_args = TensorAccessorArgs<3>();
    const auto OUT = TensorAccessor(out_args, out_addr);
    for (uint32_t c = c0; c < c0 + nc; ++c) {
        CircularBuffer(cb_out).wait_front(CT);
        const uint32_t l1 = CircularBuffer(cb_out).get_read_ptr();
        if constexpr (gather) {
            for (uint32_t s = 0; s < SR; ++s) {
                const uint32_t src = l1 + (s / 16) * tile_bytes + compact_row_offset(2 * (s % 16));
                for (uint32_t f = 0; f < 2; ++f) {
                    noc_async_write(src + f * 512, OUT.get_noc_addr(s * NT + c, f * 512), 64);
                }
            }
        } else {
            for (uint32_t r = 0; r < SR; ++r) {
                noc_async_write(l1 + r * tile_bytes, OUT.get_noc_addr(r * NT + c), tile_bytes);
            }
        }
        noc_async_write_barrier();
        CircularBuffer(cb_out).pop_front(CT);
    }
}
