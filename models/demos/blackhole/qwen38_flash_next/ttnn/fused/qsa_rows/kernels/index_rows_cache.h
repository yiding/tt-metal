// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// index_tail_rows writers: the compressed cache rows of the verify pass. Row b < blocks of the pooled key tiles is
// compressed block c = P // 4 + b (the chain's block_index_i32[b]); the chain picks it with a one-hot matmul (which
// turns -0 into +0) before its paged_update_cache, so the row is canonicalized here before it is written.
// Flat cache [1, 1, H, 128] TILE: tile row c >> 5. PAGED (compile-time define): the index pool [blocks, 1, bs / 4, 128]
// TILE, c in tile row pt[0][(4 c) >> shift] * (bs / 128) + ((c & (bs / 4 - 1)) >> 5) (table row 0, the request's).

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "../../qsa_block/kernels/positions.h"

namespace index_rows_cache {
using tile_rows::chunk_offset;
using tile_rows::half_row_bytes;
using tile_rows::tile_bytes;

// P from the uint32 [1, 1, 1, 1] scalar, read into `scratch` (>= 64 bytes)
template <typename PositionAccessor>
inline uint32_t read_position(const PositionAccessor& position, uint32_t scratch) {
    const Noc noc;
    noc.async_read(position, CoreLocalMem<uint32_t>(scratch), position.get_aligned_page_size(), {.page_id = 0}, {});
    noc.async_read_barrier();
    invalidate_l1_cache();
    return CoreLocalMem<const volatile uint32_t>(scratch)[0];
}

// rows b < blocks of the `tiles` tiles at `tiles_l1` (cache columns first_tile * 32 ..) to compressed rows P // 4 + b;
// `tile_row_of(c)` gives the cache tile row of compressed row c. Waits for the writes.
template <typename CacheAccessor, typename TileRowOf>
inline void write_rows(
    const CacheAccessor& cache,
    uint32_t tiles_l1,
    uint32_t tiles,
    uint32_t first_tile,
    uint32_t tiles_per_row,
    uint32_t position,
    uint32_t blocks,
    TileRowOf tile_row_of) {
    const Noc noc;
    for (uint32_t b = 0; b < blocks; ++b) {
        const uint32_t c = (position >> 2) + b;
        const uint32_t tile_row = tile_row_of(c);
        for (uint32_t t = 0; t < tiles; ++t) {
            const uint32_t tile_l1 = tiles_l1 + t * tile_bytes;
            tile_rows::copy_tile_row(tile_l1, b, tile_l1, b, true);
            for (uint32_t half = 0; half < 2; ++half) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(tile_l1 + chunk_offset(b, half)),
                    cache,
                    half_row_bytes,
                    {},
                    {.page_id = tile_row * tiles_per_row + first_tile + t, .offset_bytes = chunk_offset(c & 31, half)});
            }
        }
    }
    noc.async_write_barrier();
}
}  // namespace index_rows_cache
