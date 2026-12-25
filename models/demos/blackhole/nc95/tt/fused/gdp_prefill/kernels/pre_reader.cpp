// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 GDP prefill pre rows, reader. Unit u = (token row tile b of the span, head h), units i, i + ncores, ... of
// this core. Per unit: (h == 0) the db tiles and gate constants; per q|k|v column tile of the head (22): the
// projection tile of row tile b (cb_p), the previous row tile (b > 0) or the conv window (b == 0, rows 0..2 placed at
// rows 29..31), the three shifted conv slots (slot j row r = x[r - 3 + j], from the previous tile below row 0) and
// row 0 of the four taps. The unit holding the span's last real token also writes the next window (rows 0..2 = the
// last three conv inputs) to win_out.
// Compile-time: heads, nq_t, nk_t, pw (P width in tiles); TensorAccessorArgs of P, win, tap0..3, db, gc, win_out.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "rows.h"
#include "cbs.h"

using namespace gdp_pre;
using namespace gdp_rows_dm;

namespace {
constexpr uint32_t heads = get_named_compile_time_arg_val("heads");
constexpr uint32_t nq_t = get_named_compile_time_arg_val("nq_t");
constexpr uint32_t nk_t = get_named_compile_time_arg_val("nk_t");
constexpr uint32_t pw = get_named_compile_time_arg_val("pw");
constexpr uint32_t bt = 2048, ft = 4096;
}  // namespace

void kernel_main() {
    uint32_t a = 0;
    const uint32_t p_addr = get_arg_val<uint32_t>(a++);
    const uint32_t win_addr = get_arg_val<uint32_t>(a++);
    uint32_t tap_addr[4];
    for (uint32_t j = 0; j < 4; ++j) {
        tap_addr[j] = get_arg_val<uint32_t>(a++);
    }
    const uint32_t db_addr = get_arg_val<uint32_t>(a++);
    const uint32_t gc_addr = get_arg_val<uint32_t>(a++);
    const uint32_t wout_addr = get_arg_val<uint32_t>(a++);
    const uint32_t me = get_arg_val<uint32_t>(a++);
    const uint32_t ncores = get_arg_val<uint32_t>(a++);
    const uint32_t nunits = get_arg_val<uint32_t>(a++);
    const uint32_t tb0 = get_arg_val<uint32_t>(a++);  // the span's first row tile in P / db
    const uint32_t n = get_arg_val<uint32_t>(a++);    // real tokens of the span

    constexpr auto p_args = TensorAccessorArgs<0>();
    constexpr auto win_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr auto t0_args = TensorAccessorArgs<win_args.next_compile_time_args_offset()>();
    constexpr auto t1_args = TensorAccessorArgs<t0_args.next_compile_time_args_offset()>();
    constexpr auto t2_args = TensorAccessorArgs<t1_args.next_compile_time_args_offset()>();
    constexpr auto t3_args = TensorAccessorArgs<t2_args.next_compile_time_args_offset()>();
    constexpr auto db_args = TensorAccessorArgs<t3_args.next_compile_time_args_offset()>();
    constexpr auto gc_args = TensorAccessorArgs<db_args.next_compile_time_args_offset()>();
    constexpr auto wo_args = TensorAccessorArgs<gc_args.next_compile_time_args_offset()>();
    const auto P = TensorAccessor(p_args, p_addr);
    const auto W = TensorAccessor(win_args, win_addr);
    const auto T0 = TensorAccessor(t0_args, tap_addr[0]);
    const auto T1 = TensorAccessor(t1_args, tap_addr[1]);
    const auto T2 = TensorAccessor(t2_args, tap_addr[2]);
    const auto T3 = TensorAccessor(t3_args, tap_addr[3]);
    const auto DB = TensorAccessor(db_args, db_addr);
    const auto GC = TensorAccessor(gc_args, gc_addr);
    const auto WO = TensorAccessor(wo_args, wout_addr);
    const uint32_t b_last = (n - 1) / 32;

    cb_reserve_back(cb_prev, conv_tiles);
    const uint32_t prev_l1 = get_write_ptr(cb_prev);
    cb_reserve_back(cb_rscr, 1);
    const uint32_t scr_l1 = get_write_ptr(cb_rscr);

    for (uint32_t u = me; u < nunits; u += ncores) {
        const uint32_t b = u / heads, h = u % heads;
        if (h == 0) {
            cb_reserve_back(cb_db, 2);
            cb_reserve_back(cb_gc, 2);
            const uint32_t d1 = get_write_ptr(cb_db), g1 = get_write_ptr(cb_gc);
            for (uint32_t k = 0; k < 2; ++k) {
                noc_async_read(DB.get_noc_addr((tb0 + b) * 2 + k), d1 + k * bt, bt);
                noc_async_read(GC.get_noc_addr(k), g1 + k * ft, ft);
            }
            noc_async_read_barrier();
            cb_push_back(cb_db, 2);
            cb_push_back(cb_gc, 2);
        }
        cb_reserve_back(cb_p, conv_tiles);
        cb_reserve_back(cb_slot, 3 * conv_tiles);
        cb_reserve_back(cb_tap, 4 * conv_tiles);
        const uint32_t p_l1 = get_write_ptr(cb_p);
        const uint32_t slot_l1 = get_write_ptr(cb_slot);
        const uint32_t tap_l1 = get_write_ptr(cb_tap);
        for (uint32_t g = 0; g < conv_tiles; ++g) {
            const uint32_t col = g < q_tiles ? h * q_tiles + g
                                 : g < q_tiles + k_tiles ? nq_t + h * k_tiles + (g - q_tiles)
                                                         : nq_t + nk_t + h * v_tiles + (g - q_tiles - k_tiles);
            noc_async_read(P.get_noc_addr((tb0 + b) * pw + col), p_l1 + g * bt, bt);
            if (b == 0) {
                noc_async_read(W.get_noc_addr(col), scr_l1, bt);  // window rows 0..2, staged
            } else {
                noc_async_read(P.get_noc_addr((tb0 + b - 1) * pw + col), prev_l1 + g * bt, bt);
            }
            const uint32_t tb = tap_l1 + 4 * g * bt;
            for (uint32_t f = 0; f < 2; ++f) {
                const uint32_t off = f * 512;
                noc_async_read(T0.get_noc_addr(col, off), tb + 0 * bt + off, 64);
                noc_async_read(T1.get_noc_addr(col, off), tb + 1 * bt + off, 64);
                noc_async_read(T2.get_noc_addr(col, off), tb + 2 * bt + off, 64);
                noc_async_read(T3.get_noc_addr(col, off), tb + 3 * bt + off, 64);
            }
            noc_async_read_barrier();
            const uint32_t cur = p_l1 + g * bt, prev = prev_l1 + g * bt;
            if (b == 0) {
                for (uint32_t j = 0; j < 3; ++j) {
                    copy_row<2>(prev, 29 + j, scr_l1, j);
                }
            }
            // slot j (shift s = 3 - j): rows r < s <- prev row 32 - s + r, rows r >= s <- cur row r - s
            for (uint32_t j = 0; j < 3; ++j) {
                const uint32_t s = 3 - j, dst = slot_l1 + (3 * g + j) * bt;
                for (uint32_t r = 0; r < 32; ++r) {
                    if (r < s) {
                        copy_row<2>(dst, r, prev, 32 - s + r);
                    } else {
                        copy_row<2>(dst, r, cur, r - s);
                    }
                }
            }
            if (b == b_last) {  // next window: the last three conv inputs (ext row l = n - 3 - 32 b + j)
                zero_words(scr_l1, bt / 4);
                for (uint32_t j = 0; j < 3; ++j) {
                    const int32_t l = static_cast<int32_t>(n) - 3 - 32 * static_cast<int32_t>(b) + static_cast<int32_t>(j);
                    if (l >= 0) {
                        copy_row<2>(scr_l1, j, cur, static_cast<uint32_t>(l));
                    } else {
                        copy_row<2>(scr_l1, j, prev, static_cast<uint32_t>(32 + l));
                    }
                }
                noc_async_write(scr_l1, WO.get_noc_addr(col), bt);
                noc_async_write_barrier();
            }
        }
        cb_push_back(cb_p, conv_tiles);
        cb_push_back(cb_slot, 3 * conv_tiles);
        cb_push_back(cb_tap, 4 * conv_tiles);
    }
}
