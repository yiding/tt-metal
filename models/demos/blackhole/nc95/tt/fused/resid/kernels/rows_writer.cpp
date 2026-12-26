// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 fused residual-stream program, prefill rows (N9), writer: per row tile, the new streams chunk by chunk (a
// write), then each read's bf16 output chunk by chunk.
// Named compile-time: kc, dt, rt, write, reads; TensorAccessorArgs of S', out0, out1. Runtime: their addresses; me;
// ncores.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "rows_cbs.h"

using namespace resid_rows;

namespace {
constexpr uint32_t KC = get_named_compile_time_arg_val("kc");
constexpr uint32_t DT = get_named_compile_time_arg_val("dt");
constexpr uint32_t RT = get_named_compile_time_arg_val("rt");
constexpr bool do_write = get_named_compile_time_arg_val("write") != 0;
constexpr uint32_t reads = get_named_compile_time_arg_val("reads");
}  // namespace

void kernel_main() {
    const uint32_t sn_addr = get_arg_val<uint32_t>(0);
    const uint32_t o0_addr = get_arg_val<uint32_t>(1);
    const uint32_t o1_addr = get_arg_val<uint32_t>(2);
    const uint32_t me = get_arg_val<uint32_t>(3);
    const uint32_t ncores = get_arg_val<uint32_t>(4);

    constexpr auto sn_args = TensorAccessorArgs<0>();
    constexpr auto o0_args = TensorAccessorArgs<sn_args.next_compile_time_args_offset()>();
    constexpr auto o1_args = TensorAccessorArgs<o0_args.next_compile_time_args_offset()>();
    const auto SN = TensorAccessor(sn_args, sn_addr);
    const auto O0 = TensorAccessor(o0_args, o0_addr);
    const auto O1 = TensorAccessor(o1_args, o1_addr);

    for (uint32_t rt = me; rt < RT; rt += ncores) {
        if constexpr (do_write) {
            for (uint32_t c0 = 0; c0 < DT; c0 += KC) {
                cb_wait_front(cb_sn, 3 * KC);
                const uint32_t l = get_read_ptr(cb_sn);
                for (uint32_t s = 0; to_dram && s < 3; ++s) {
                    for (uint32_t k = 0; k < KC; ++k) {
                        noc_async_write(l + (s * KC + k) * fp32_tile_bytes,
                                        SN.get_noc_addr((s * RT + rt) * DT + column(c0 + k, me, DT)), fp32_tile_bytes);
                    }
                }
                noc_async_write_barrier();
                cb_pop_front(cb_sn, 3 * KC);
            }
        }
        for (uint32_t r = 0; r < reads; ++r) {
            for (uint32_t c0 = 0; c0 < DT; c0 += KC) {
                cb_wait_front(cb_out, KC);
                const uint32_t l = get_read_ptr(cb_out);
                for (uint32_t k = 0; to_dram && k < KC; ++k) {
                    const uint32_t t = rt * DT + column(c0 + k, me, DT);
                    noc_async_write(l + k * bf16_tile_bytes, r == 0 ? O0.get_noc_addr(t) : O1.get_noc_addr(t),
                                    bf16_tile_bytes);
                }
                noc_async_write_barrier();
                cb_pop_front(cb_out, KC);
            }
        }
    }
}
