// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 GDP prefill pre rows v2 (N9 #3), reader. Core = (head h, contiguous row tiles b0..b1-1 of the span). Once: the
// 0/1 matrices (row shifts and the 3T interleave, built in L1), the head's taps (row 0), the gate constants (h = 0).
// Per row tile: the 22 projection tiles in one batch; for the run's first row tile also the previous row tile (or the
// conv window's tiles at b = 0); db tiles (h = 0). The row tile holding the span's last real token also writes the
// next window (rows 0..2 = the last three conv inputs) to win_out.
// Named compile-time: heads, nq_t, nk_t, pw. TensorAccessorArgs of P, win, tap0..3, db, gc, win_out.
// Runtime: their addresses; h, b0, b1, tb0, n, front.
// N34 front rows (a continuation from a position p with p % 32 = front > 0, span row 0 = position p - front): rows
// < front of row tile 0 are history already in the state. Their outputs are zero (identity updates: the P_mi matrices
// masked to rows >= front), and the conv inputs of rows front-3 .. front-1 are the state's window: row tile 0 gets the
// window rows there (rows below are zeroed) and the window tile is shifted down by front rows (row i <- row i - front),
// so every 0/1 shift matrix reads the right conv input and the next window comes out as for any other span.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "rows.h"
#include "cbs.h"
#include "span_end.h"

using namespace gdp_pre2;
using namespace gdp_rows_dm;

namespace {
constexpr uint32_t heads = get_named_compile_time_arg_val("heads");
constexpr uint32_t nq_t = get_named_compile_time_arg_val("nq_t");
constexpr uint32_t nk_t = get_named_compile_time_arg_val("nk_t");
constexpr uint32_t pw = get_named_compile_time_arg_val("pw");
constexpr uint32_t bt = 2048, ft = 4096;
constexpr uint16_t one_bf16 = 0x3F80;

inline void set1(uint32_t tile, uint32_t row, uint32_t col) {
    reinterpret_cast<volatile uint16_t*>(tile)[elem_index(row, col)] = one_bf16;
}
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
    const uint32_t h = get_arg_val<uint32_t>(a++);
    const uint32_t b0 = get_arg_val<uint32_t>(a++);
    const uint32_t b1 = get_arg_val<uint32_t>(a++);
    const uint32_t tb0 = get_arg_val<uint32_t>(a++);
    const uint32_t n = get_arg_val<uint32_t>(a++);
    const uint32_t front = get_arg_val<uint32_t>(a++);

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
    // N32: n may be below the run's row tiles (a fixed row form): tiles past the last real one are not read (the
    // writer writes their zero outputs); n == 0 (a span of pad rows only) reads none and leaves win_out as it is
    const uint32_t b_last = n ? (n - 1) / 32 : 0;
    const uint32_t live_last = n ? n - 32 * b_last : 0;
    const uint32_t b_end = clamp_end(b0, b1, n);

    auto col_of = [&](uint32_t g) -> uint32_t {
        return g < q_tiles ? h * q_tiles + g
               : g < q_tiles + k_tiles ? nq_t + h * k_tiles + (g - q_tiles)
                                       : nq_t + nk_t + h * v_tiles + (g - q_tiles - k_tiles);
    };

    // 0/1 matrices: out = M @ X picks rows of X
    cb_reserve_back(cb_mat, n_mat);
    const uint32_t mat = get_write_ptr(cb_mat);
    zero_words(mat, n_mat * bt / 4);
    for (uint32_t s = 1; s <= 3; ++s) {
        for (uint32_t r = 0; r < 32; ++r) {
            if (r >= s) {
                set1(mat + (mat_sc + s - 1) * bt, r, r - s);             // cur row r - s
            } else {
                set1(mat + (mat_sp + s - 1) * bt, r, 32 - s + r);        // previous tile's row 32 - s + r
                set1(mat + (mat_sw + s - 1) * bt, r, 3 - s + r);         // window row 3 - s + r
            }
        }
    }
    for (uint32_t m = 0; m < 3; ++m) {
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t idx = 32 * m + r, t = idx / 3, i = idx % 3;
            set1(mat + (mat_p + 3 * m + i) * bt, r, t);
            if (t < live_last) {
                set1(mat + (mat_pl + 3 * m + i) * bt, r, t);
            }
            if (t >= front && t < (b_last == 0 ? live_last : 32)) {
                set1(mat + (mat_pf + 3 * m + i) * bt, r, t);
            }
        }
    }
    cb_push_back(cb_mat, n_mat);

    cb_reserve_back(cb_tap, 4 * conv_tiles);
    const uint32_t tap_l1 = get_write_ptr(cb_tap);
    for (uint32_t g = 0; g < conv_tiles; ++g) {
        const uint32_t col = col_of(g), tb = tap_l1 + 4 * g * bt;
        for (uint32_t f = 0; f < 2; ++f) {
            const uint32_t off = f * 512;
            noc_async_read(T0.get_noc_addr(col, off), tb + 0 * bt + off, 64);
            noc_async_read(T1.get_noc_addr(col, off), tb + 1 * bt + off, 64);
            noc_async_read(T2.get_noc_addr(col, off), tb + 2 * bt + off, 64);
            noc_async_read(T3.get_noc_addr(col, off), tb + 3 * bt + off, 64);
        }
    }
    if (h == 0) {
        cb_reserve_back(cb_gc, 2);
        const uint32_t g1 = get_write_ptr(cb_gc);
        for (uint32_t k = 0; k < 2; ++k) {
            noc_async_read(GC.get_noc_addr(k), g1 + k * ft, ft);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_tap, 4 * conv_tiles);
    if (h == 0) {
        cb_push_back(cb_gc, 2);
    }

    cb_reserve_back(cb_rscr, 1);
    const uint32_t scr = get_write_ptr(cb_rscr);
    uint32_t prev_l1 = 0;      // the previous row tile's tiles (cb_p / cb_p2, still held by compute) or cb_prev
    bool prev_is_window = false;
    for (uint32_t b = b0; b < b_end; ++b) {
        if (h == 0) {
            cb_reserve_back(cb_db, 2);
            const uint32_t d1 = get_write_ptr(cb_db);
            for (uint32_t k = 0; k < 2; ++k) {
                noc_async_read(DB.get_noc_addr((tb0 + b) * 2 + k), d1 + k * bt, bt);
            }
        }
        if (b == b0) {
            cb_reserve_back(cb_prev, conv_tiles);
            prev_l1 = get_write_ptr(cb_prev);
            prev_is_window = b == 0;
            for (uint32_t g = 0; g < conv_tiles; ++g) {
                const uint32_t col = col_of(g);
                noc_async_read(b == 0 ? W.get_noc_addr(col) : P.get_noc_addr((tb0 + b - 1) * pw + col), prev_l1 + g * bt, bt);
            }
        }
        const uint32_t cb_cur = ((b - b0) & 1) ? cb_p2 : cb_p;
        cb_reserve_back(cb_cur, conv_tiles);
        const uint32_t cur = get_write_ptr(cb_cur);
        for (uint32_t g = 0; g < conv_tiles; ++g) {
            noc_async_read(P.get_noc_addr((tb0 + b) * pw + col_of(g)), cur + g * bt, bt);
        }
        noc_async_read_barrier();
        if (b == 0 && front > 0) {
            // N34: conv inputs of the virtual rows front-3 .. front-1 = the window rows 0 .. 2 (see the header): into
            // row tile 0 (rows >= 0), the rows below zeroed, then the window tile shifted down by front rows
            const uint32_t lo = front > 3 ? front - 3 : 0;
            zero_words(scr, bt / 4);
            for (uint32_t g = 0; g < conv_tiles; ++g) {
                const uint32_t c = cur + g * bt, w = prev_l1 + g * bt;
                for (uint32_t j = lo; j < front; ++j) {
                    copy_row<2>(c, j, w, j + 3 - front);
                }
                for (uint32_t j = 0; j < lo; ++j) {
                    copy_row<2>(c, j, scr, 0);
                }
                for (uint32_t i = 2; i >= front && i < 3; --i) {
                    copy_row<2>(w, i, w, i - front);
                }
            }
        }
        if (b == 1 && b == b0 && front >= 30) {
            // N34: a run starting at row tile 1 reads row tile 0's rows 29..31 from P as its previous rows: the ones
            // below `front` are the window's rows (as row tile 0's own core put them in its L1 copy)
            for (uint32_t g = 0; g < conv_tiles; ++g) {
                noc_async_read(W.get_noc_addr(col_of(g)), scr, bt);
                noc_async_read_barrier();
                for (uint32_t j = front - 3 > 29 ? front - 3 : 29; j < front; ++j) {
                    copy_row<2>(prev_l1 + g * bt, j, scr, j + 3 - front);
                }
            }
        }
        if (b == b_last && live_last < 32) {
            // the span's padding tokens (rows >= live_last of the last row tile: whatever the projection left there,
            // non-finite values included) <- 0: the 0/1 slot and interleave matmuls multiply every input row (0 x NaN
            // is NaN), so they must not see garbage. NoC copies from a 1 KB zero line in the scratch tile.
            zero_words(scr, 1024 / 4);
            for (uint32_t g = 0; g < conv_tiles; ++g) {
                zero_rows_from<2>(cur + g * bt, live_last, scr);
            }
            if (h == 0) {
                const uint32_t d1 = get_write_ptr(cb_db);
                for (uint32_t k = 0; k < 2; ++k) {
                    zero_rows_from<2>(d1 + k * bt, live_last, scr);
                }
            }
            noc_async_read_barrier();
        }
        if (b == b_last) {  // next window: ext row l = n - 3 - 32 b + j (l < 0: the previous tile / the window)
            for (uint32_t g = 0; g < conv_tiles; ++g) {
                zero_words(scr, bt / 4);
                for (uint32_t j = 0; j < 3; ++j) {
                    const int32_t l = static_cast<int32_t>(live_last) - 3 + static_cast<int32_t>(j);
                    if (l >= 0) {
                        copy_row<2>(scr, j, cur + g * bt, static_cast<uint32_t>(l));
                    } else {
                        copy_row<2>(scr, j, prev_l1 + g * bt, static_cast<uint32_t>(prev_is_window ? 3 + l : 32 + l));
                    }
                }
                noc_async_write(scr, WO.get_noc_addr(col_of(g)), bt);
                noc_async_write_barrier();
            }
        }
        if (h == 0) {
            cb_push_back(cb_db, 2);
        }
        if (b == b0) {
            cb_push_back(cb_prev, conv_tiles);
        }
        cb_push_back(cb_cur, conv_tiles);
        prev_l1 = cur;
        prev_is_window = false;
    }
}
