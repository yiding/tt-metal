// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 fused residual-stream program, prefill rows (N9), reader. Once: the reads' bf16 norm weights (rows replicated)
// and the ones tile. Per row tile rt of this core (rt = me, me + ncores, ...), per column chunk of KC tiles: the NS
// stream tiles and (a write) the YP parts of y.
// Named compile-time: ns, yp, kc, dt (D tiles), rt (row tiles), write, reads, y_bytes; TensorAccessorArgs of S, y,
// nw0, nw1. Runtime: addresses of S, y, nw0, nw1; me; ncores.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "rows_cbs.h"

using namespace resid_rows;

namespace {
constexpr uint32_t NS = get_named_compile_time_arg_val("ns");
constexpr uint32_t YP = get_named_compile_time_arg_val("yp");
constexpr uint32_t KC = get_named_compile_time_arg_val("kc");
constexpr uint32_t DT = get_named_compile_time_arg_val("dt");
constexpr uint32_t RT = get_named_compile_time_arg_val("rt");
constexpr bool do_write = get_named_compile_time_arg_val("write") != 0;
constexpr uint32_t reads = get_named_compile_time_arg_val("reads");
constexpr uint32_t y_bytes = get_named_compile_time_arg_val("y_bytes");
}  // namespace

void kernel_main() {
    const uint32_t s_addr = get_arg_val<uint32_t>(0);
    const uint32_t y_addr = get_arg_val<uint32_t>(1);
    const uint32_t n0_addr = get_arg_val<uint32_t>(2);
    const uint32_t n1_addr = get_arg_val<uint32_t>(3);
    const uint32_t me = get_arg_val<uint32_t>(4);
    const uint32_t ncores = get_arg_val<uint32_t>(5);

    constexpr auto s_args = TensorAccessorArgs<0>();
    constexpr auto y_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto n0_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto n1_args = TensorAccessorArgs<n0_args.next_compile_time_args_offset()>();
    const auto S = TensorAccessor(s_args, s_addr);
    const auto Y = TensorAccessor(y_args, y_addr);
    const auto NW0 = TensorAccessor(n0_args, n0_addr);
    const auto NW1 = TensorAccessor(n1_args, n1_addr);

    if constexpr (reads > 0) {
        cb_reserve_back(cb_nw, reads * DT);
        const uint32_t ln = get_write_ptr(cb_nw);
        for (uint32_t k = 0; k < DT; ++k) {
            noc_async_read(NW0.get_noc_addr(column(k, me, DT)), ln + k * bf16_tile_bytes, bf16_tile_bytes);
            if constexpr (reads > 1) {
                noc_async_read(NW1.get_noc_addr(column(k, me, DT)), ln + (DT + k) * bf16_tile_bytes, bf16_tile_bytes);
            }
        }
        cb_reserve_back(cb_one, 1);
        volatile tt_l1_ptr uint32_t* one = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_one));
        for (uint32_t i = 0; i < fp32_tile_bytes / 4; ++i) {
            one[i] = 0x3F800000u;
        }
        noc_async_read_barrier();
        cb_push_back(cb_nw, reads * DT);
        cb_push_back(cb_one, 1);
    }
    for (uint32_t rt = me; rt < RT; rt += ncores) {
        for (uint32_t c0 = 0; c0 < DT; c0 += KC) {
            cb_reserve_back(cb_s, NS * KC);
            const uint32_t ls = get_write_ptr(cb_s);
            for (uint32_t s = 0; do_read && s < NS; ++s) {
                for (uint32_t k = 0; k < KC; ++k) {
                    noc_async_read(S.get_noc_addr((s * RT + rt) * DT + column(c0 + k, me, DT)),
                                   ls + (s * KC + k) * fp32_tile_bytes, fp32_tile_bytes);
                }
            }
            if constexpr (do_write) {
                cb_reserve_back(cb_y, YP * KC);
                const uint32_t ly = get_write_ptr(cb_y);
                for (uint32_t p = 0; do_read && p < YP; ++p) {
                    for (uint32_t k = 0; k < KC; ++k) {
                        noc_async_read(Y.get_noc_addr((p * RT + rt) * DT + column(c0 + k, me, DT)),
                                       ly + (p * KC + k) * y_bytes, y_bytes);
                    }
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_s, NS * KC);
            if constexpr (do_write) {
                cb_push_back(cb_y, YP * KC);
            }
        }
    }
}
