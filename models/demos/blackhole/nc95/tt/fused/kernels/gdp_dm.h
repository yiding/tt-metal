// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Data-movement helpers of the nc95 fused GDP step (adapted from q38fn ttnn/fused/kernels/row_mask.h): tile-row byte
// offsets in the 16 x 16 face layout, one-hot row masks, word fills and L1 -> L1 NoC copies.
#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/core_local_mem.h"

namespace gdp_dm {

constexpr uint32_t face_rows = 16, face_elements = 256;
constexpr uint32_t bf16_face_bytes = 512, bf16_row_bytes = 32, bf16_tile_bytes = 2048, fp32_tile_bytes = 4096;

// element index of (row, col) inside a 32 x 32 tile (any element size): faces 16 x 16, face (row/16)*2 + col/16
constexpr uint32_t face_element(uint32_t row, uint32_t col) {
    return ((row >> 4) * 2 + (col >> 4)) * face_elements + (row & 15) * 16 + (col & 15);
}

inline void fill_words(uint32_t l1_addr, uint32_t words, uint32_t value) {
    CoreLocalMem<volatile uint32_t> dst(l1_addr);
    for (uint32_t k = 0; k < words; ++k) {
        dst[k] = value;
    }
}

// a bf16 tile that is 1.0 on every column of tile row `row` and 0 elsewhere
inline void one_hot_row_bf16(uint32_t l1_addr, uint32_t row) {
    fill_words(l1_addr, bf16_tile_bytes / 4, 0);
    CoreLocalMem<volatile uint16_t> e(l1_addr);
    const uint32_t left = face_element(row, 0);
    for (uint32_t c = 0; c < 16; ++c) {
        e[left + c] = 0x3F80;
        e[left + face_elements + c] = 0x3F80;
    }
}

// L1 -> L1 copy on the NoC (asynchronous; a read barrier lands it)
inline void local_copy(uint32_t dst_addr, uint32_t src_addr, uint32_t bytes) {
    noc_async_read(get_noc_addr(src_addr), dst_addr, bytes);
}

// rows [r0, r0 + n) of a bf16 tile at src -> rows [d0, d0 + n) of the tile at dst, all rows inside the top faces
// (r0 + n <= 16, d0 + n <= 16): one copy per face column
inline void copy_rows_top_bf16(uint32_t dst, uint32_t d0, uint32_t src, uint32_t r0, uint32_t n) {
    for (uint32_t f = 0; f < 2; ++f) {
        local_copy(dst + f * bf16_face_bytes + d0 * bf16_row_bytes, src + f * bf16_face_bytes + r0 * bf16_row_bytes,
                   n * bf16_row_bytes);
    }
}

// zero tile rows [r0, 32) of the bf16 tile at `tile` (r0 <= 16): face rows r0..15 of faces 0-1 and faces 2-3 whole, as
// L1 -> L1 NoC copies from `zeros` (>= 1 KB of zero bytes in this core's L1; asynchronous: a read barrier lands them).
// Padding rows of an input tile are whatever the producer left there (L1 leftovers, non-finite values included), so
// a kernel whose math mixes rows (a contraction over the tile rows, or a 0-mask multiply: NaN * 0 = NaN) zeroes them.
inline void zero_rows_from_bf16(uint32_t tile, uint32_t r0, uint32_t zeros) {
    if (r0 < face_rows) {
        for (uint32_t f = 0; f < 2; ++f) {
            local_copy(tile + f * bf16_face_bytes + r0 * bf16_row_bytes, zeros, (face_rows - r0) * bf16_row_bytes);
        }
    }
    local_copy(tile + 2 * bf16_face_bytes, zeros, 2 * bf16_face_bytes);
}

}  // namespace gdp_dm
