// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 N16 banked expert layout (tt/fused/xlayout/__init__.py mirrors it). A [E, KT, NT]-tile expert matrix is cut into
// units: column block j (BW columns) x k part p (KT / KS tiles), u = j * KS + p, U = (NT / BW) * KS per expert; the
// tiles of a unit are contiguous in one DRAM bank, in order [kt][c] (order 0, K-major) or [c][kt] (order 1). Global
// unit g = e * U + u sits in bank g % 8 at bank offset (g / 8) * unit_tiles * tile_bytes from the buffer base.
#pragma once

#include <cstdint>

namespace xlayout {
constexpr uint32_t BANKS = 8;
struct Unit {
    uint32_t bank, offset;
};
// the unit holding (e, kt, n) and the tile's index inside it
template <uint32_t KT, uint32_t NT, uint32_t BW, uint32_t KS>
inline Unit unit_of(uint32_t e, uint32_t j, uint32_t p, uint32_t tile_bytes) {
    constexpr uint32_t U = (NT / BW) * KS, unit_tiles = BW * KT / KS;
    const uint32_t g = e * U + j * KS + p;
    return {g % BANKS, (g / BANKS) * unit_tiles * tile_bytes};
}
template <uint32_t KT, uint32_t BW, uint32_t KS, uint32_t ORDER>
constexpr uint32_t local_index(uint32_t kt_in_part, uint32_t c) {
    return ORDER == 0 ? kt_in_part * BW + c : c * (KT / KS) + kt_in_part;
}
}  // namespace xlayout
