// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 GDP prefill pre rows, writer: the unit's 32 tokens -> interleaved rows 96 b .. 96 b + 95 (= flat row tiles
// 3 b .. 3 b + 2) of the chunk op's flat inputs, row 3t + i = householder step i of token t:
//   q    [1, 3N, H * 128] bf16: q_t at i = 2, zeros at i = 0, 1;
//   k    [1, 3N, H * 128] bf16: k_ti;   v [1, 3N, H * 64] bf16: v_ti;
//   g    [1, 3N, H] fp32: log decay of token t at i = 0, 0 at i = 1, 2;   beta [1, 3N, H] fp32: beta_ti (h == 0 units).
// Tokens past the span's real count (the row-tile padding) get zero rows everywhere (beta = g = 0: the state passes
// unchanged). Compile-time: heads; TensorAccessorArgs of q, k, v, g, beta.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "rows.h"
#include "cbs.h"

using namespace gdp_pre;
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
    const uint32_t me = get_arg_val<uint32_t>(a++);
    const uint32_t ncores = get_arg_val<uint32_t>(a++);
    const uint32_t nunits = get_arg_val<uint32_t>(a++);
    const uint32_t n = get_arg_val<uint32_t>(a++);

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

    cb_reserve_back(cb_wscr, 1);
    const uint32_t scr = get_write_ptr(cb_wscr);
    const uint32_t qs = scr, ks = scr + 12 * bt, vs = scr + 24 * bt, gs = scr + 30 * bt, bs = gs + 3 * ft;

    for (uint32_t u = me; u < nunits; u += ncores) {
        const uint32_t b = u / heads, h = u % heads;
        const uint32_t live = n - 32 * b < 32 ? n - 32 * b : 32;  // real tokens of the unit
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
                    if (t >= live) {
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
        cb_wait_front(cb_y, conv_tiles);
        const uint32_t y = get_read_ptr(cb_y);
        zero_words(scr, 30 * bt / 4);
        for (uint32_t m = 0; m < 3; ++m) {
            for (uint32_t r = 0; r < 32; ++r) {
                const uint32_t idx = 32 * m + r, t = idx / 3, i = idx % 3;
                if (t >= live) {
                    continue;
                }
                for (uint32_t c = 0; c < 4; ++c) {
                    if (i == 2) {
                        copy_row<2>(qs + (m * 4 + c) * bt, r, y + c * bt, t);
                    }
                    copy_row<2>(ks + (m * 4 + c) * bt, r, y + (q_tiles + i * 4 + c) * bt, t);
                }
                for (uint32_t c = 0; c < 2; ++c) {
                    copy_row<2>(vs + (m * 2 + c) * bt, r, y + (q_tiles + k_tiles + i * 2 + c) * bt, t);
                }
            }
            for (uint32_t c = 0; c < 4; ++c) {
                noc_async_write(qs + (m * 4 + c) * bt, Q.get_noc_addr((3 * b + m) * heads * 4 + h * 4 + c), bt);
                noc_async_write(ks + (m * 4 + c) * bt, K.get_noc_addr((3 * b + m) * heads * 4 + h * 4 + c), bt);
            }
            for (uint32_t c = 0; c < 2; ++c) {
                noc_async_write(vs + (m * 2 + c) * bt, V.get_noc_addr((3 * b + m) * heads * 2 + h * 2 + c), bt);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(cb_y, conv_tiles);
    }
}
