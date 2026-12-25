// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 fused clamped relu^2, reader. Column tiles [c0, c0 + nc) of the input (bf16 tiles, NT column tiles per row).
//   plain:  RT row tiles per column, whole tiles
//   gather: input [1, S, 1, H] (slot s = row 0 of tile row s): rows 0..1 of slot s (64 B per face column, 64 B
//           aligned) -> rows 2*(s%16)..+1 of compact tile s/16 (row 1 is padding; its result is never used)
// Compile-time args: 0 gather, 1 S (gather) or RT (plain), 2 NT; TensorAccessorArgs of the input.
// Runtime args: input address, c0, nc.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr bool gather = get_compile_time_arg_val(0) != 0;
constexpr uint32_t SR = get_compile_time_arg_val(1);
constexpr uint32_t NT = get_compile_time_arg_val(2);
constexpr uint32_t CT = gather ? (SR + 15) / 16 : SR;
constexpr uint32_t cb_in = 0;
constexpr uint32_t tile_bytes = 2048;

constexpr uint32_t compact_row_offset(uint32_t r) { return r < 16 ? r * 32 : 1024 + (r - 16) * 32; }
}  // namespace

void kernel_main() {
    const uint32_t in_addr = get_arg_val<uint32_t>(0);
    const uint32_t c0 = get_arg_val<uint32_t>(1);
    const uint32_t nc = get_arg_val<uint32_t>(2);
    constexpr auto in_args = TensorAccessorArgs<3>();
    const auto IN = TensorAccessor(in_args, in_addr);
    for (uint32_t c = c0; c < c0 + nc; ++c) {
        CircularBuffer(cb_in).reserve_back(CT);
        const uint32_t l1 = CircularBuffer(cb_in).get_write_ptr();
        if constexpr (gather) {
            for (uint32_t s = 0; s < SR; ++s) {
                const uint32_t dst = l1 + (s / 16) * tile_bytes + compact_row_offset(2 * (s % 16));
                for (uint32_t f = 0; f < 2; ++f) {
                    noc_async_read(IN.get_noc_addr(s * NT + c, f * 512), dst + f * 512, 64);
                }
            }
        } else {
            for (uint32_t r = 0; r < SR; ++r) {
                noc_async_read(IN.get_noc_addr(r * NT + c), l1 + r * tile_bytes, tile_bytes);
            }
        }
        noc_async_read_barrier();
        CircularBuffer(cb_in).push_back(CT);
    }
}
