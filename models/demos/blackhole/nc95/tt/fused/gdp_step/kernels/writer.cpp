// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 fused GDP step, writer (one value head per core): the next conv window (X3 rows rows..rows+2 -> window rows
// 0..2) and, for a verify, the history (X3 whole: rows 0..rows+2 = the conv inputs of window and rows); the state after
// each row (verify: snapshot row t; the last row: the state); the gated-norm output tiles.
// Compile-time args: 0 rows, 1 heads, 2 verify; TensorAccessorArgs of window, state, snap, hist, out.
// Runtime args: addresses of window, state, snap, hist, out; head; q, k, v first column tiles of the head; row0 (N13
// lanes mode: the output rows 0..rows-1 go to rows row0.. of the shared output tile, written as row bytes at the same
// in-tile offset in L1 and DRAM; 0 = B=1, whole tiles).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "../../kernels/gdp_dm.h"
#include "cbs.h"

using namespace gdp;
using namespace gdp_dm;

namespace {
constexpr uint32_t rows = get_compile_time_arg_val(0);
constexpr uint32_t heads = get_compile_time_arg_val(1);
constexpr bool verify = get_compile_time_arg_val(2) != 0;
}  // namespace

void kernel_main() {
    uint32_t a = 0;
    const uint32_t win_addr = get_arg_val<uint32_t>(a++);
    const uint32_t s_addr = get_arg_val<uint32_t>(a++);
    const uint32_t snap_addr = get_arg_val<uint32_t>(a++);
    const uint32_t hist_addr = get_arg_val<uint32_t>(a++);
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t head = get_arg_val<uint32_t>(a++);
    const uint32_t q0 = get_arg_val<uint32_t>(a++);
    const uint32_t k0 = get_arg_val<uint32_t>(a++);
    const uint32_t v0 = get_arg_val<uint32_t>(a++);
    const uint32_t row0 = get_arg_val<uint32_t>(a++);

    constexpr auto win_args = TensorAccessorArgs<3>();
    constexpr auto s_args = TensorAccessorArgs<win_args.next_compile_time_args_offset()>();
    constexpr auto snap_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto hist_args = TensorAccessorArgs<snap_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<hist_args.next_compile_time_args_offset()>();
    const auto W = TensorAccessor(win_args, win_addr);
    const auto S = TensorAccessor(s_args, s_addr);
    const auto SN = TensorAccessor(snap_args, snap_addr);
    const auto HI = TensorAccessor(hist_args, hist_addr);
    const auto O = TensorAccessor(out_args, out_addr);

    uint32_t col[conv_tiles];
    for (uint32_t g = 0; g < conv_tiles; ++g) {
        col[g] = g < q_tiles ? q0 + g : (g < q_tiles + k_tiles ? k0 + g - q_tiles : v0 + g - q_tiles - k_tiles);
    }

    // window / history
    CircularBuffer(cb_x3).wait_front(conv_tiles);
    CircularBuffer(cb_wscr).reserve_back(conv_tiles);
    const uint32_t x3_l1 = CircularBuffer(cb_x3).get_read_ptr();
    const uint32_t scr_l1 = CircularBuffer(cb_wscr).get_write_ptr();
    for (uint32_t g = 0; g < conv_tiles; ++g) {
        copy_rows_top_bf16(scr_l1 + g * bf16_tile_bytes, 0, x3_l1 + g * bf16_tile_bytes, rows, 3);
    }
    noc_async_read_barrier();
    for (uint32_t g = 0; g < conv_tiles; ++g) {
        noc_async_write(scr_l1 + g * bf16_tile_bytes, W.get_noc_addr(col[g]), bf16_tile_bytes);
        if constexpr (verify) {
            noc_async_write(x3_l1 + g * bf16_tile_bytes, HI.get_noc_addr(col[g]), bf16_tile_bytes);
        }
    }
    noc_async_write_barrier();
    CircularBuffer(cb_x3).pop_front(conv_tiles);

    // the state after each row
    for (uint32_t t = 0; t < rows; ++t) {
        CircularBuffer(cb_outs).wait_front(state_tiles);
        const uint32_t l1 = CircularBuffer(cb_outs).get_read_ptr();
        for (uint32_t p = 0; p < state_tiles; ++p) {
            if constexpr (verify) {
                noc_async_write(
                    l1 + p * fp32_tile_bytes, SN.get_noc_addr((t * heads + head) * state_tiles + p), fp32_tile_bytes);
            }
            if (t + 1 == rows) {
                noc_async_write(l1 + p * fp32_tile_bytes, S.get_noc_addr(head * state_tiles + p), fp32_tile_bytes);
            }
        }
        noc_async_write_barrier();
        CircularBuffer(cb_outs).pop_front(state_tiles);
    }

    CircularBuffer(cb_out).wait_front(dv_tiles);
    const uint32_t ol = CircularBuffer(cb_out).get_read_ptr();
    if (row0 == 0) {
        for (uint32_t j = 0; j < dv_tiles; ++j) {
            noc_async_write(ol + j * bf16_tile_bytes, O.get_noc_addr(head * dv_tiles + j), bf16_tile_bytes);
        }
    } else {  // lanes mode: rows 0..rows-1 -> rows row0.. (L1 move first, so source and destination share the offset)
        for (uint32_t j = 0; j < dv_tiles; ++j) {
            copy_rows_top_bf16(ol + j * bf16_tile_bytes, row0, ol + j * bf16_tile_bytes, 0, rows);
        }
        noc_async_read_barrier();
        for (uint32_t j = 0; j < dv_tiles; ++j) {
            for (uint32_t f = 0; f < 2; ++f) {
                const uint32_t off = f * bf16_face_bytes + row0 * bf16_row_bytes;
                noc_async_write(ol + j * bf16_tile_bytes + off, O.get_noc_addr(head * dv_tiles + j, off),
                                rows * bf16_row_bytes);
            }
        }
    }
    noc_async_write_barrier();
    CircularBuffer(cb_out).pop_front(dv_tiles);
}
