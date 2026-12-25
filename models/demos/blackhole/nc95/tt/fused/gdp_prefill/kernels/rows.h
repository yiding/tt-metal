// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Tile-row copies on a data-movement RISC (L1 word loads / stores) for the GDP prefill glue: a tile row is two
// 16-element half rows, one in each face column of its face row (faces 16 x 16, face (row / 16) * 2 + col / 16).
#pragma once

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"

namespace gdp_rows_dm {

template <uint32_t elem_bytes>
inline uint32_t half_row(uint32_t tile, uint32_t row, uint32_t h) {
    return tile + (((row >> 4) * 2 + h) * 256 + (row & 15) * 16) * elem_bytes;
}

// row sr of the tile at src -> row dr of the tile at dst
template <uint32_t elem_bytes>
inline void copy_row(uint32_t dst, uint32_t dr, uint32_t src, uint32_t sr) {
    constexpr uint32_t words = 16 * elem_bytes / 4;
    for (uint32_t h = 0; h < 2; ++h) {
        volatile uint32_t* d = reinterpret_cast<volatile uint32_t*>(half_row<elem_bytes>(dst, dr, h));
        volatile uint32_t* s = reinterpret_cast<volatile uint32_t*>(half_row<elem_bytes>(src, sr, h));
        for (uint32_t w = 0; w < words; ++w) {
            d[w] = s[w];
        }
    }
}

inline void zero_words(uint32_t addr, uint32_t words) {
    volatile uint32_t* d = reinterpret_cast<volatile uint32_t*>(addr);
    for (uint32_t w = 0; w < words; ++w) {
        d[w] = 0;
    }
}

inline void fill_words(uint32_t addr, uint32_t words, uint32_t v) {
    volatile uint32_t* d = reinterpret_cast<volatile uint32_t*>(addr);
    for (uint32_t w = 0; w < words; ++w) {
        d[w] = v;
    }
}

// rows [r0, 32) of the tile at `tile` <- 0, as L1 -> L1 NoC copies from `zeros` (>= 16 * 16 * elem_bytes zero bytes in
// this core's L1; asynchronous: a read barrier lands them)
template <uint32_t elem_bytes>
inline void zero_rows_from(uint32_t tile, uint32_t r0, uint32_t zeros) {
    constexpr uint32_t row_bytes = 16 * elem_bytes, face_bytes = 16 * row_bytes;
    for (uint32_t fr = r0 >> 4; fr < 2; ++fr) {
        const uint32_t first = fr == (r0 >> 4) ? (r0 & 15) : 0;
        for (uint32_t h = 0; h < 2; ++h) {
            noc_async_read(get_noc_addr(zeros), tile + (fr * 2 + h) * face_bytes + first * row_bytes,
                           (16 - first) * row_bytes);
        }
    }
}

constexpr uint32_t elem_index(uint32_t row, uint32_t col) {
    return ((row >> 4) * 2 + (col >> 4)) * 256 + (row & 15) * 16 + (col & 15);
}

}  // namespace gdp_rows_dm
