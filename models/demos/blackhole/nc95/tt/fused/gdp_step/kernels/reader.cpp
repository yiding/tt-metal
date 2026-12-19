// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 fused GDP step, reader (one value head per core). Reads the gate logits and constants, the state, z, o_norm,
// and per q|k|v column tile of the head: the projection tile, the conv window tile (bf16, rows 0..2 = the last three
// conv inputs) and row 0 of the four taps. In L1 it assembles X3 = [window rows 0..2 | projection rows 0..rows-1] (to
// the writer: verify history and the next window) and the three conv slots: slot j = the projection tile with rows
// 0..rows-1 replaced by X3 rows j..j+rows-1. The projection and z tiles' rows >= `rows` (tile padding: whatever the
// producer left, non-finite values included) are zeroed first, so every row >= `rows` of the conv, the norms and
// delta is exactly 0: the state update k^T delta contracts over all 32 tile rows, and a 0-mask times a non-finite
// padding value would be NaN.
// Compile-time args: 0 rows, 1 dbt, 2 heads; TensorAccessorArgs of P, window, tap0..3, db, gc, o_norm, state.
// Runtime args: addresses of P, window, tap0..3, db, gc, o_norm, state; head; q, k, v, z first column tiles of the head;
// row0 (N13 lanes mode: this core's lane reads P / db rows row0..row0+rows-1, moved to rows 0..rows-1 in L1 before any
// use; 0 = B=1, no move).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "../../kernels/gdp_dm.h"
#include "cbs.h"

using namespace gdp;
using namespace gdp_dm;

namespace {
constexpr uint32_t rows = get_compile_time_arg_val(0);
constexpr uint32_t dbt = get_compile_time_arg_val(1);
constexpr uint32_t heads = get_compile_time_arg_val(2);
static_assert(rows + 3 <= face_rows, "X3 inside the top faces");
// lanes mode: row0 + rows <= 16 (the lanes' rows inside the top faces; checked on the host)
}  // namespace

void kernel_main() {
    uint32_t a = 0;
    const uint32_t p_addr = get_arg_val<uint32_t>(a++);
    const uint32_t win_addr = get_arg_val<uint32_t>(a++);
    const uint32_t tap_addr[4] = {
        get_arg_val<uint32_t>(a), get_arg_val<uint32_t>(a + 1), get_arg_val<uint32_t>(a + 2),
        get_arg_val<uint32_t>(a + 3)};
    a += 4;
    const uint32_t db_addr = get_arg_val<uint32_t>(a++);
    const uint32_t gc_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t s_addr = get_arg_val<uint32_t>(a++);
    const uint32_t head = get_arg_val<uint32_t>(a++);
    const uint32_t q0 = get_arg_val<uint32_t>(a++);
    const uint32_t k0 = get_arg_val<uint32_t>(a++);
    const uint32_t v0 = get_arg_val<uint32_t>(a++);
    const uint32_t z0 = get_arg_val<uint32_t>(a++);
    const uint32_t row0 = get_arg_val<uint32_t>(a++);

    constexpr auto p_args = TensorAccessorArgs<3>();
    constexpr auto win_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr auto t0_args = TensorAccessorArgs<win_args.next_compile_time_args_offset()>();
    constexpr auto t1_args = TensorAccessorArgs<t0_args.next_compile_time_args_offset()>();
    constexpr auto t2_args = TensorAccessorArgs<t1_args.next_compile_time_args_offset()>();
    constexpr auto t3_args = TensorAccessorArgs<t2_args.next_compile_time_args_offset()>();
    constexpr auto db_args = TensorAccessorArgs<t3_args.next_compile_time_args_offset()>();
    constexpr auto gc_args = TensorAccessorArgs<db_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<gc_args.next_compile_time_args_offset()>();
    constexpr auto s_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    const auto P = TensorAccessor(p_args, p_addr);
    const auto W = TensorAccessor(win_args, win_addr);
    const auto T0 = TensorAccessor(t0_args, tap_addr[0]);
    const auto T1 = TensorAccessor(t1_args, tap_addr[1]);
    const auto T2 = TensorAccessor(t2_args, tap_addr[2]);
    const auto T3 = TensorAccessor(t3_args, tap_addr[3]);
    const auto DB = TensorAccessor(db_args, db_addr);
    const auto GC = TensorAccessor(gc_args, gc_addr);
    const auto OW = TensorAccessor(w_args, w_addr);
    const auto S = TensorAccessor(s_args, s_addr);

    // gates first (the compute starts with them)
    CircularBuffer(cb_db).reserve_back(dbt);
    CircularBuffer(cb_gc).reserve_back(2);
    {
        const uint32_t l1 = CircularBuffer(cb_db).get_write_ptr();
        for (uint32_t k = 0; k < dbt; ++k) {
            noc_async_read(DB.get_noc_addr(k), l1 + k * bf16_tile_bytes, bf16_tile_bytes);
        }
        const uint32_t g1 = CircularBuffer(cb_gc).get_write_ptr();
        for (uint32_t k = 0; k < 2; ++k) {
            noc_async_read(GC.get_noc_addr(k), g1 + k * fp32_tile_bytes, fp32_tile_bytes);
        }
    }
    // conv inputs of every column tile
    CircularBuffer(cb_p).reserve_back(conv_tiles);
    CircularBuffer(cb_x3).reserve_back(conv_tiles);
    CircularBuffer(cb_tap).reserve_back(4 * conv_tiles);
    CircularBuffer(cb_slot).reserve_back(3 * conv_tiles);
    const uint32_t p_l1 = CircularBuffer(cb_p).get_write_ptr();
    const uint32_t x3_l1 = CircularBuffer(cb_x3).get_write_ptr();
    const uint32_t tap_l1 = CircularBuffer(cb_tap).get_write_ptr();
    const uint32_t slot_l1 = CircularBuffer(cb_slot).get_write_ptr();
    uint32_t col[conv_tiles];
    for (uint32_t g = 0; g < conv_tiles; ++g) {
        col[g] = g < q_tiles ? q0 + g : (g < q_tiles + k_tiles ? k0 + g - q_tiles : v0 + g - q_tiles - k_tiles);
    }
    for (uint32_t g = 0; g < conv_tiles; ++g) {
        noc_async_read(P.get_noc_addr(col[g]), p_l1 + g * bf16_tile_bytes, bf16_tile_bytes);
        noc_async_read(W.get_noc_addr(col[g]), x3_l1 + g * bf16_tile_bytes, bf16_tile_bytes);
        const uint32_t tb = tap_l1 + 4 * g * bf16_tile_bytes;
        for (uint32_t f = 0; f < 2; ++f) {  // row 0 (and 1) of each face column: 64 B
            const uint32_t off = f * bf16_face_bytes;
            noc_async_read(T0.get_noc_addr(col[g], off), tb + 0 * bf16_tile_bytes + off, 64);
            noc_async_read(T1.get_noc_addr(col[g], off), tb + 1 * bf16_tile_bytes + off, 64);
            noc_async_read(T2.get_noc_addr(col[g], off), tb + 2 * bf16_tile_bytes + off, 64);
            noc_async_read(T3.get_noc_addr(col[g], off), tb + 3 * bf16_tile_bytes + off, 64);
        }
    }
    CircularBuffer(cb_state).reserve_back(state_tiles);
    {
        const uint32_t l1 = CircularBuffer(cb_state).get_write_ptr();
        for (uint32_t t = 0; t < state_tiles; ++t) {
            noc_async_read(S.get_noc_addr(head * state_tiles + t), l1 + t * fp32_tile_bytes, fp32_tile_bytes);
        }
    }
    CircularBuffer(cb_z).reserve_back(dv_tiles);
    CircularBuffer(cb_w).reserve_back(dv_tiles);
    {
        const uint32_t zl = CircularBuffer(cb_z).get_write_ptr();
        const uint32_t wl = CircularBuffer(cb_w).get_write_ptr();
        for (uint32_t j = 0; j < dv_tiles; ++j) {
            noc_async_read(P.get_noc_addr(z0 + j), zl + j * bf16_tile_bytes, bf16_tile_bytes);
            noc_async_read(OW.get_noc_addr(head * dv_tiles + j), wl + j * fp32_tile_bytes, fp32_tile_bytes);
        }
    }
    // L1-built tiles meanwhile
    CircularBuffer(cb_one).reserve_back(1);
    fill_words(CircularBuffer(cb_one).get_write_ptr(), fp32_tile_bytes / 4, 0x3F800000u);
    CircularBuffer(cb_one).push_back(1);
    CircularBuffer(cb_mask).reserve_back(rows);
    {
        const uint32_t l1 = CircularBuffer(cb_mask).get_write_ptr();
        for (uint32_t r = 0; r < rows; ++r) {
            one_hot_row_bf16(l1 + r * bf16_tile_bytes, r);
        }
    }
    CircularBuffer(cb_mask).push_back(rows);

    CircularBuffer(cb_zero).reserve_back(1);
    const uint32_t zero_l1 = CircularBuffer(cb_zero).get_write_ptr();
    fill_words(zero_l1, 2 * bf16_face_bytes / 4, 0);

    noc_async_read_barrier();
    if (row0 != 0) {  // lanes mode: this lane's rows to the top of the db / P / z tiles (rows never overlap: row0 >= rows)
        const uint32_t dl = CircularBuffer(cb_db).get_write_ptr();
        for (uint32_t k = 0; k < dbt; ++k) {
            copy_rows_top_bf16(dl + k * bf16_tile_bytes, 0, dl + k * bf16_tile_bytes, row0, rows);
        }
        for (uint32_t g = 0; g < conv_tiles; ++g) {
            copy_rows_top_bf16(p_l1 + g * bf16_tile_bytes, 0, p_l1 + g * bf16_tile_bytes, row0, rows);
        }
        const uint32_t zl = CircularBuffer(cb_z).get_write_ptr();
        for (uint32_t j = 0; j < dv_tiles; ++j) {
            copy_rows_top_bf16(zl + j * bf16_tile_bytes, 0, zl + j * bf16_tile_bytes, row0, rows);
        }
        noc_async_read_barrier();
    }
    CircularBuffer(cb_db).push_back(dbt);
    CircularBuffer(cb_gc).push_back(2);

    // padding rows of the projection and z tiles <- 0 (before the slot copies read the projection tiles)
    for (uint32_t g = 0; g < conv_tiles; ++g) {
        zero_rows_from_bf16(p_l1 + g * bf16_tile_bytes, rows, zero_l1);
    }
    {
        const uint32_t zl = CircularBuffer(cb_z).get_write_ptr();
        for (uint32_t j = 0; j < dv_tiles; ++j) {
            zero_rows_from_bf16(zl + j * bf16_tile_bytes, rows, zero_l1);
        }
    }
    noc_async_read_barrier();

    // X3 rows 3.. <- projection rows; slot j <- projection tile (finite padding rows)
    for (uint32_t g = 0; g < conv_tiles; ++g) {
        const uint32_t p = p_l1 + g * bf16_tile_bytes, x3 = x3_l1 + g * bf16_tile_bytes;
        copy_rows_top_bf16(x3, 3, p, 0, rows);
        for (uint32_t j = 0; j < 3; ++j) {
            local_copy(slot_l1 + (3 * g + j) * bf16_tile_bytes, p, bf16_tile_bytes);
        }
    }
    noc_async_read_barrier();
    // slot j rows 0..rows-1 <- X3 rows j..j+rows-1
    for (uint32_t g = 0; g < conv_tiles; ++g) {
        const uint32_t x3 = x3_l1 + g * bf16_tile_bytes;
        for (uint32_t j = 0; j < 3; ++j) {
            copy_rows_top_bf16(slot_l1 + (3 * g + j) * bf16_tile_bytes, 0, x3, j, rows);
        }
    }
    noc_async_read_barrier();
    CircularBuffer(cb_p).push_back(conv_tiles);
    CircularBuffer(cb_slot).push_back(3 * conv_tiles);
    CircularBuffer(cb_tap).push_back(4 * conv_tiles);
    CircularBuffer(cb_x3).push_back(conv_tiles);
    CircularBuffer(cb_state).push_back(state_tiles);
    CircularBuffer(cb_z).push_back(dv_tiles);
    CircularBuffer(cb_w).push_back(dv_tiles);
}
