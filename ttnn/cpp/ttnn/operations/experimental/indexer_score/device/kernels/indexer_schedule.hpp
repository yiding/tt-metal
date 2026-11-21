// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "indexer_ring_schedule.hpp"

namespace indexer_schedule {
struct CoreSchedule {
    uint32_t row;
    uint32_t col;
    uint32_t block;
    uint32_t row_group;
    uint32_t band_start;  // contiguous band offset, or ring lane identity
    uint32_t band_count;
};

// Shared core identity layout. Unfused work retains the two-level contiguous
// block/column split; fused work retains the ring-arrival lane distribution.
template <bool Ring>
inline constexpr CoreSchedule for_core(
    uint32_t core_id, uint32_t group_rows, const indexer_ring_schedule::Geometry& geometry) {
    const uint32_t row = core_id / geometry.cols;
    const uint32_t col = core_id % geometry.cols;
    const uint32_t block = row / group_rows;
    uint32_t start = 0, count = 0;
    if constexpr (Ring) {
        start = block + col * geometry.num_blocks;
        count = indexer_ring_schedule::band_count(geometry, start);
    } else {
        const uint32_t per_block = geometry.units_per_shard / geometry.num_blocks;
        const uint32_t extra_blocks = geometry.units_per_shard % geometry.num_blocks;
        const uint32_t block_start = block * per_block + (block < extra_blocks ? block : extra_blocks);
        const uint32_t block_size = per_block + (block < extra_blocks);
        const uint32_t per_col = block_size / geometry.cols;
        const uint32_t extra_cols = block_size % geometry.cols;
        start = block_start + col * per_col + (col < extra_cols ? col : extra_cols);
        count = per_col + (col < extra_cols);
    }
    return {row, col, block, row % group_rows, start, count};
}

// Run-time contiguous split (classic factory with kv_len_tensor): the for_core<false> arithmetic over the
// first `units` k-bands, the ones that hold valid keys this dispatch, instead of the compile-time band
// count. Every core of the rectangle reads the same scalar, so reader, compute and writer agree on each
// core's (band_start, band_count). Cores past the valid bands get band_count 0.
inline CoreSchedule for_core_units(
    uint32_t core_id, uint32_t group_rows, indexer_ring_schedule::Geometry geometry, uint32_t units) {
    geometry.units_per_shard = units;
    return for_core<false>(core_id, group_rows, geometry);
}
}  // namespace indexer_schedule
