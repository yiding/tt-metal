// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_select: what its three kernels have in common. Each works out the same chunks and the same tree from the
// position.
#pragma once
#include <cstdint>
#include "ttnn/operations/experimental/topk_large_indices/device/kernels/topk_large_indices_metadata.hpp"

constexpr uint32_t K = 512, EXPANDED = 2048, SLOTS = 2080, NONE = 0xffffffff;
constexpr uint32_t cb_halves = 0, cb_ids = 1, cb_meta = 2, cb_meta_w = 3, cb_landing = 4, cb_send = 5, cb_table = 6,
                   cb_end = 7, cb_scratch = 8, cb_scratch_w = 9;
constexpr uint32_t rows = get_named_compile_time_arg_val("rows"), splits = get_named_compile_time_arg_val("splits"),
                   width = get_named_compile_time_arg_val("width"),
                   page_shift = get_named_compile_time_arg_val("page_shift");
constexpr uint32_t chunk_shift = 11;  // the tokens of a chunk
static_assert(page_shift >= chunk_shift, "a page of the cache must hold whole chunks");

struct Work {
    uint32_t active;    // cores of the row with work
    uint32_t children;  // survivors that this one merges
    uint32_t complete;  // whole blocks of the row's context
    uint32_t bound;     // blocks that are searched: qsa.topk_bound_value of the last row
    TopkSegmentBounds mine;
};

inline Work work_of(uint32_t position, uint32_t row, uint32_t split) {
    uint32_t bound = (position + rows) >> 2;
    bound = bound < K ? K : bound > width ? width : bound;
    const TopkMetadataBounds all = calculate_topk_bounds(bound, K);
    Work w{tree_active_splits(all, splits), 0, (position + row + 1) >> 2, bound, {}};
    if (split < w.active) {
        w.children = tree_num_children(split, w.active);
        w.mine = tree_split_bounds(all, K, split, w.active);
    }
    return w;
}
