// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 GDP prefill pre rows v2 (N9 #3), writer: per row tile b of the run, the compute's interleaved tiles (per m:
// q 4 | k 4 | v 2) to the flat q, k, v row tiles 3b + m, and (h = 0) the g / beta tiles built from the gates as in
// pre_writer.cpp. Named compile-time: heads. TensorAccessorArgs of q, k, v, g, beta. Runtime: their addresses; h, b0,
// b1, n, front (N34: rows < front of row tile 0 are history: zero g / beta like pad rows).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "rows.h"
#include "cbs.h"
#include "span_end.h"

using namespace gdp_pre2;
using namespace gdp_rows_dm;

namespace {
constexpr uint32_t heads = get_named_compile_time_arg_val("heads");
constexpr uint32_t bt = 2048, ft = 4096;
}  // namespace

void kernel_main() {
    uint32_t a = 0;
    const uint32_t q_addr = get_arg_val<uint32_t>(a++);
    const uint32_t k_addr = get_arg_val<uint32_t>(a++);
    const uint32_t v_addr = get_arg_val<uint32_t>(a++);
    const uint32_t g_addr = get_arg_val<uint32_t>(a++);
    const uint32_t beta_addr = get_arg_val<uint32_t>(a++);
    const uint32_t h = get_arg_val<uint32_t>(a++);
    const uint32_t b0 = get_arg_val<uint32_t>(a++);
    const uint32_t b1 = get_arg_val<uint32_t>(a++);
    const uint32_t n = get_arg_val<uint32_t>(a++);
    const uint32_t front = get_arg_val<uint32_t>(a++);

    constexpr auto q_args = TensorAccessorArgs<0>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    const auto Q = TensorAccessor(q_args, q_addr);
    const auto K = TensorAccessor(k_args, k_addr);
    const auto V = TensorAccessor(v_args, v_addr);
    const auto G = TensorAccessor(g_args, g_addr);
    const auto B = TensorAccessor(b_args, beta_addr);

    cb_reserve_back(cb_wscr, 6);
    const uint32_t gs = get_write_ptr(cb_wscr), bs = gs + 3 * ft;

    // N32: with a fixed row form n may end before b1 (or be 0): the compute stops at the last real row tile and the
    // pad tiles' q / k / v / g / beta are written as zeros here (identity updates of the chunk op's state)
    const uint32_t b_end = clamp_end(b0, b1, n);
    for (uint32_t b = b0; b < b_end; ++b) {
        const uint32_t live = n - 32 * b < 32 ? n - 32 * b : 32;
        if (h == 0) {
            cb_wait_front(cb_gates, 3);
            const uint32_t gt = get_read_ptr(cb_gates);
            volatile uint32_t* lg = reinterpret_cast<volatile uint32_t*>(gt);
            zero_words(gs, 6 * ft / 4);
            for (uint32_t m = 0; m < 3; ++m) {
                volatile uint32_t* go = reinterpret_cast<volatile uint32_t*>(gs + m * ft);
                volatile uint32_t* bo = reinterpret_cast<volatile uint32_t*>(bs + m * ft);
                for (uint32_t r = 0; r < 32; ++r) {
                    const uint32_t idx = 32 * m + r, t = idx / 3, i = idx % 3;
                    if (t >= live || (b == 0 && t < front)) {
                        continue;
                    }
                    for (uint32_t c = 0; c < heads; ++c) {
                        if (i == 0) {
                            go[elem_index(r, c)] = lg[elem_index(t, c)];
                        }
                        const uint32_t col = heads + 3 * c + i;
                        volatile uint32_t* st = reinterpret_cast<volatile uint32_t*>(gt + (1 + col / 32) * ft);
                        bo[elem_index(r, c)] = st[elem_index(t, col % 32)];
                    }
                }
                noc_async_write(gs + m * ft, G.get_noc_addr(3 * b + m), ft);
                noc_async_write(bs + m * ft, B.get_noc_addr(3 * b + m), ft);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_gates, 3);
        }
        cb_wait_front(cb_out, 30);
        const uint32_t o = get_read_ptr(cb_out);
        for (uint32_t m = 0; m < 3; ++m) {
            const uint32_t row = 3 * b + m, base = o + m * 10 * bt;
            for (uint32_t c = 0; c < 4; ++c) {
                noc_async_write(base + c * bt, Q.get_noc_addr(row * heads * 4 + h * 4 + c), bt);
                noc_async_write(base + (4 + c) * bt, K.get_noc_addr(row * heads * 4 + h * 4 + c), bt);
            }
            for (uint32_t c = 0; c < 2; ++c) {
                noc_async_write(base + (8 + c) * bt, V.get_noc_addr(row * heads * 2 + h * 2 + c), bt);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, 30);
    }
    if (b_end < b1) {
        zero_words(gs, ft / 4);
        for (uint32_t b = b_end; b < b1; ++b) {
            for (uint32_t m = 0; m < 3; ++m) {
                const uint32_t row = 3 * b + m;
                if (h == 0) {
                    noc_async_write(gs, G.get_noc_addr(row), ft);
                    noc_async_write(gs, B.get_noc_addr(row), ft);
                }
                for (uint32_t c = 0; c < 4; ++c) {
                    noc_async_write(gs, Q.get_noc_addr(row * heads * 4 + h * 4 + c), bt);
                    noc_async_write(gs, K.get_noc_addr(row * heads * 4 + h * 4 + c), bt);
                }
                for (uint32_t c = 0; c < 2; ++c) {
                    noc_async_write(gs, V.get_noc_addr(row * heads * 2 + h * 2 + c), bt);
                }
            }
        }
        noc_async_write_barrier();
    }
}
