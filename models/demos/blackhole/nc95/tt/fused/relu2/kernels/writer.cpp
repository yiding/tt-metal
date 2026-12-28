// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 fused clamped relu^2, writer: the reader's layout back. Compile-time args as the reader's; TensorAccessorArgs of the output.
// Runtime args: output address, first column tile, column tiles; then (N29) the L1 address of an
// activation width-shard copy (0: none), tiles per shard core, shard core count and per shard core NoC 0 x, y,
// NoC 1 x, y: column tile c also goes to slot c % TPC of shard core c / TPC (one tile row).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t SR = get_compile_time_arg_val(0);
constexpr uint32_t NT = get_compile_time_arg_val(1);
constexpr uint32_t cb_out = 16;
constexpr uint32_t tile_bytes = 2048;
}  // namespace

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t c0 = get_arg_val<uint32_t>(1);
    const uint32_t nc = get_arg_val<uint32_t>(2);
    const uint32_t sh_addr = get_arg_val<uint32_t>(3);
    const uint32_t tpc = get_arg_val<uint32_t>(4);
    constexpr auto out_args = TensorAccessorArgs<2>();
    const auto OUT = TensorAccessor(out_args, out_addr);
    for (uint32_t c = c0; c < c0 + nc; ++c) {
        CircularBuffer(cb_out).wait_front(SR);
        const uint32_t l1 = CircularBuffer(cb_out).get_read_ptr();
        for (uint32_t r = 0; r < SR; ++r) {
            noc_async_write(l1 + r * tile_bytes, OUT.get_noc_addr(r * NT + c), tile_bytes);
        }
        if (sh_addr != 0) {
            const uint32_t k = c / tpc;
            const uint32_t x = get_arg_val<uint32_t>(6 + 4 * k + 2 * noc_index),
                           y = get_arg_val<uint32_t>(6 + 4 * k + 2 * noc_index + 1);
            noc_async_write(l1, get_noc_addr(x, y, sh_addr + (c % tpc) * tile_bytes), tile_bytes);
        }
        noc_async_write_barrier();
        CircularBuffer(cb_out).pop_front(SR);
    }
}
