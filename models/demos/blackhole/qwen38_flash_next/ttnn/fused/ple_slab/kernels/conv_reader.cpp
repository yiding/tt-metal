// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// ple_slab conv reader. Unit u = (branch b, column c, row tile m), m fastest: u = (b * local_tiles + c) * row_tiles + m,
// one output tile of the branch-major slab [1, 4, rows, 2560 / TP]. Units with m < inject_tiles (the rows the chain's
// per-128-row-block PLE injects) only; the writer passes the others through.
// The conv's four rows of output row j are window rows j, j + 3, j + 6, j + 9 of window = [history (9 rows) |
// normalized]: tap t reads normalized row j - s with s = 9 - 3t (tap 3: the normalized tile itself), or for j < s the
// rows above the tile: normalized tile m - 1's rows 32 - s + j, or (m = 0) the branch-major history tile's rows
// 9 - s + j. The reader builds the three shifted tiles in L1 from the current and previous tiles, copying 32-byte face
// rows on the RISC (exact bf16 copies).
// CBs (bf16, one tile per unit): 0 / 1 / 2 the shifted rows of taps 0 / 1 / 2, 3 the normalized tile (tap 3), 4-7 the
// tap tiles (branch b's tap row over all 32 rows), 8 gated, 19 residual; 17 the previous tile (staging, never pushed).
// Named compile-time args: local_tiles, row_tiles. Compile-time args: TensorAccessorArgs of normalized, history
// (branch-major [1, 4, 9, W]), taps 0-3 (each [1, 4, 32, W]), gated, residual, chained from 0.
// Runtime args: 0-8 the nine addresses in that order, 9 first unit, 10 units, 11 inject_tiles.
#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t local_tiles = get_named_compile_time_arg_val("local_tiles");
constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
constexpr uint32_t bf16_tile_bytes = 2048, face_bytes = 512, face_row_bytes = 32;
constexpr uint32_t cb_shift[3] = {0, 1, 2};
constexpr uint32_t cb_norm = 3, cb_gated = 8, cb_stage = 17, cb_residual = 19;
constexpr uint32_t cb_tap[4] = {4, 5, 6, 7};

// bf16 tile row r (32 elements): faces (r / 16) * 2 and (r / 16) * 2 + 1, face row r % 16 (8 words each)
FORCE_INLINE uint32_t row_word(uint32_t r, uint32_t half) {
    return (((r >> 4) * 2 + half) * face_bytes + (r & 15) * face_row_bytes) >> 2;
}

FORCE_INLINE void build_shifted(uint32_t dst, uint32_t cur, uint32_t prev, uint32_t s, uint32_t prev_base) {
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(prev);
    volatile tt_l1_ptr uint32_t* q = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cur);
    for (uint32_t j = 0; j < 32; ++j) {
        volatile tt_l1_ptr uint32_t* src = j < s ? p : q;
        const uint32_t r = j < s ? prev_base + j : j - s;
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t dw = row_word(j, h), sw = row_word(r, h);
            for (uint32_t w = 0; w < 8; ++w) {
                d[dw + w] = src[sw + w];
            }
        }
    }
}

void kernel_main() {
    constexpr auto norm_args = TensorAccessorArgs<0>();
    constexpr auto hist_args = TensorAccessorArgs<norm_args.next_compile_time_args_offset()>();
    constexpr auto tap0_args = TensorAccessorArgs<hist_args.next_compile_time_args_offset()>();
    constexpr auto tap1_args = TensorAccessorArgs<tap0_args.next_compile_time_args_offset()>();
    constexpr auto tap2_args = TensorAccessorArgs<tap1_args.next_compile_time_args_offset()>();
    constexpr auto tap3_args = TensorAccessorArgs<tap2_args.next_compile_time_args_offset()>();
    constexpr auto gated_args = TensorAccessorArgs<tap3_args.next_compile_time_args_offset()>();
    constexpr auto residual_args = TensorAccessorArgs<gated_args.next_compile_time_args_offset()>();
    const auto norm = TensorAccessor(norm_args, get_arg_val<uint32_t>(0));
    const auto hist = TensorAccessor(hist_args, get_arg_val<uint32_t>(1));
    const auto tap0 = TensorAccessor(tap0_args, get_arg_val<uint32_t>(2));
    const auto tap1 = TensorAccessor(tap1_args, get_arg_val<uint32_t>(3));
    const auto tap2 = TensorAccessor(tap2_args, get_arg_val<uint32_t>(4));
    const auto tap3 = TensorAccessor(tap3_args, get_arg_val<uint32_t>(5));
    const auto gated = TensorAccessor(gated_args, get_arg_val<uint32_t>(6));
    const auto residual = TensorAccessor(residual_args, get_arg_val<uint32_t>(7));
    const uint32_t first_unit = get_arg_val<uint32_t>(8);
    const uint32_t units = get_arg_val<uint32_t>(9);
    const uint32_t inject_tiles = get_arg_val<uint32_t>(10);
    const Noc noc;
    DataflowBuffer shifted[3] = {DataflowBuffer(cb_shift[0]), DataflowBuffer(cb_shift[1]), DataflowBuffer(cb_shift[2])};
    DataflowBuffer taps[4] = {
        DataflowBuffer(cb_tap[0]), DataflowBuffer(cb_tap[1]), DataflowBuffer(cb_tap[2]), DataflowBuffer(cb_tap[3])};
    DataflowBuffer norm_cb(cb_norm), gated_cb(cb_gated), stage_cb(cb_stage), residual_cb(cb_residual);
    for (uint32_t u = first_unit; u < first_unit + units; ++u) {
        const uint32_t m = u % row_tiles;
        if (m >= inject_tiles) {
            continue;
        }
        const uint32_t bc = u / row_tiles;  // b * local_tiles + c
        const uint32_t b = bc / local_tiles, c = bc % local_tiles;
        const uint32_t page = (b * row_tiles + m) * local_tiles + c;
        norm_cb.reserve_back(1);
        stage_cb.reserve_back(1);
        noc.async_read(norm, norm_cb, bf16_tile_bytes, {.page_id = page, .offset_bytes = 0}, {.offset_bytes = 0});
        if (m == 0) {
            noc.async_read(hist, stage_cb, bf16_tile_bytes, {.page_id = bc, .offset_bytes = 0}, {.offset_bytes = 0});
        } else {
            noc.async_read(
                norm, stage_cb, bf16_tile_bytes, {.page_id = page - local_tiles, .offset_bytes = 0}, {.offset_bytes = 0});
        }
        for (uint32_t t = 0; t < 4; ++t) {
            taps[t].reserve_back(1);
        }
        noc.async_read(tap0, taps[0], bf16_tile_bytes, {.page_id = bc, .offset_bytes = 0}, {.offset_bytes = 0});
        noc.async_read(tap1, taps[1], bf16_tile_bytes, {.page_id = bc, .offset_bytes = 0}, {.offset_bytes = 0});
        noc.async_read(tap2, taps[2], bf16_tile_bytes, {.page_id = bc, .offset_bytes = 0}, {.offset_bytes = 0});
        noc.async_read(tap3, taps[3], bf16_tile_bytes, {.page_id = bc, .offset_bytes = 0}, {.offset_bytes = 0});
        gated_cb.reserve_back(1);
        residual_cb.reserve_back(1);
        noc.async_read(gated, gated_cb, bf16_tile_bytes, {.page_id = page, .offset_bytes = 0}, {.offset_bytes = 0});
        noc.async_read(residual, residual_cb, bf16_tile_bytes, {.page_id = page, .offset_bytes = 0}, {.offset_bytes = 0});
        noc.async_read_barrier();
        const uint32_t prev_rows = m == 0 ? 9 : 32;
        for (uint32_t t = 0; t < 3; ++t) {
            const uint32_t s = 9 - 3 * t;
            shifted[t].reserve_back(1);
            build_shifted(shifted[t].get_write_ptr(), norm_cb.get_write_ptr(), stage_cb.get_write_ptr(), s, prev_rows - s);
            shifted[t].push_back(1);
        }
        norm_cb.push_back(1);
        for (uint32_t t = 0; t < 4; ++t) {
            taps[t].push_back(1);
        }
        gated_cb.push_back(1);
        residual_cb.push_back(1);
    }
}
