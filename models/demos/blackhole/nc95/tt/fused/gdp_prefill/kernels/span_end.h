// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// N32: the end of a core's row-tile run [b0, b1) that holds real tokens, for a span of n real tokens (row tiles
// 0..ceil(n / 32) - 1); in [b0, b1]. Tiles from it to b1 are pad tiles (the writer writes their zero outputs).
#pragma once

#include <cstdint>

inline uint32_t clamp_end(uint32_t b0, uint32_t b1, uint32_t n) {
    const uint32_t real_tiles = (n + 31) / 32;
    const uint32_t e = b1 < real_tiles ? b1 : real_tiles;
    return e > b0 ? e : b0;
}
