// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

#include "topk_large_indices_compute_body_mode.hpp"

struct TopkMetadataBounds {
    uint32_t num_chunks;
    uint32_t tail_elements;
};

constexpr TopkMetadataBounds calculate_topk_bounds(uint32_t search_len, uint32_t chunk_elements) {
    const uint32_t num_chunks = (search_len + chunk_elements - 1) / chunk_elements;
    return {
        .num_chunks = num_chunks,
        .tail_elements = search_len - ((num_chunks - 1) * chunk_elements),
    };
}

// A segment past the row's valid length is reduced as one all -inf chunk, so the body never waits on an empty stream.
struct TopkSegmentBounds {
    uint32_t first_chunk;
    uint32_t num_chunks;
    uint32_t tail_elements;
    bool empty;
};

constexpr TopkSegmentBounds calculate_topk_segment_bounds(
    TopkMetadataBounds row, uint32_t chunk_elements, uint32_t seg_first_chunk, uint32_t seg_end_chunk) {
    const uint32_t end = seg_end_chunk < row.num_chunks ? seg_end_chunk : row.num_chunks;
    const uint32_t first = seg_first_chunk < end ? seg_first_chunk : end;
    if (first == end) {
        return {.first_chunk = first, .num_chunks = 1, .tail_elements = chunk_elements, .empty = true};
    }
    return {
        .first_chunk = first,
        .num_chunks = end - first,
        .tail_elements = end == row.num_chunks ? row.tail_elements : chunk_elements,
        .empty = false,
    };
}

// The half a core owns, cut from the row's real chunk count. With a metadata length only the device knows that
// count, so the split point is derived here rather than sent from the host -- otherwise the halves are cut from
// the physical width and the second one is mostly clipped away.
//
// The cut lands on a 32-chunk block boundary because the body reduces a half in 32-chunk segments anchored at
// chunk 0: a half starting mid-block straddles one block more than it needs, and every extra segment costs an
// unfused merge and rebuild. Balancing BLOCKS rather than chunks leaves each core ceil(blocks / 2) segments,
// which is the least either can run. Rows of a single block have nothing to align and split by chunk.
constexpr TopkSegmentBounds half_bounds(TopkMetadataBounds row, uint32_t chunk_elements, bool second_half) {
    namespace program = ttnn::operations::experimental::topk_large_indices::program;
    const uint32_t blocks = (row.num_chunks + program::max_fused_chunks - 1) / program::max_fused_chunks;
    const uint32_t mid = blocks >= 2 ? (blocks / 2) * program::max_fused_chunks : row.num_chunks / 2;
    return calculate_topk_segment_bounds(
        row, chunk_elements, second_half ? mid : 0, second_half ? row.num_chunks : mid);
}

// A core's whole rows are always the whole row, never a chunk range.
constexpr TopkSegmentBounds whole_row_bounds(TopkMetadataBounds row) {
    return {.first_chunk = 0, .num_chunks = row.num_chunks, .tail_elements = row.tail_elements, .empty = false};
}

// Multi-core rows (num_row_splits): a row's run-time chunk count decides how many of its compiled splits work --
// min(num_chunks, compiled splits), so a short search length costs no more than its chunks need. Every core of the
// row (reader, compute, writer) derives it from the same value, so they agree on the tree.
constexpr uint32_t tree_active_splits(TopkMetadataBounds row, uint32_t compiled_splits) {
    return row.num_chunks < compiled_splits ? row.num_chunks : compiled_splits;
}

// Split `split` of `num_splits` active splits takes a contiguous run of the row's real chunks, the first
// `num_chunks % num_splits` splits one chunk more. Cut from the row's run-time chunk count, so with a metadata
// length the deal follows the device value.
constexpr TopkSegmentBounds tree_split_bounds(
    TopkMetadataBounds row, uint32_t chunk_elements, uint32_t split, uint32_t num_splits) {
    const uint32_t per_split = row.num_chunks / num_splits;
    const uint32_t extra = row.num_chunks % num_splits;
    const uint32_t first = split * per_split + (split < extra ? split : extra);
    const uint32_t count = per_split + (split < extra ? 1u : 0u);
    return calculate_topk_segment_bounds(row, chunk_elements, first, first + count);
}

// The merge tree over a row's splits is binomial: at level l a split whose lowest set bit is l sends its survivor
// to split - 2^l and stops; a split with bits 0..l clear receives split + 2^l when that split exists. A split
// therefore receives from its children in level order (split + 1, + 2, + 4, ...) and then sends once (split 0
// writes the row instead). Every core of the row derives the same tree from (split, num_splits) alone.
constexpr uint32_t tree_num_children(uint32_t split, uint32_t num_splits) {
    uint32_t children = 0;
    for (uint32_t level = 0; level < 32; ++level) {
        const uint32_t step = 1u << level;
        if ((split & step) != 0 || split + step >= num_splits) {
            break;
        }
        ++children;
    }
    return children;
}

constexpr uint32_t tree_child(uint32_t split, uint32_t level) { return split + (1u << level); }

constexpr uint32_t tree_parent(uint32_t split) { return split - (split & (~split + 1u)); }

// The mailbox holds the whole-row bounds, then the split row's half bounds.
inline constexpr uint32_t topk_metadata_split_word_offset = sizeof(TopkMetadataBounds) / sizeof(uint32_t);

inline constexpr uint32_t topk_metadata_num_chunks_word = offsetof(TopkMetadataBounds, num_chunks) / sizeof(uint32_t);
inline constexpr uint32_t topk_metadata_tail_elements_word =
    offsetof(TopkMetadataBounds, tail_elements) / sizeof(uint32_t);

static_assert(sizeof(TopkMetadataBounds) == 2 * sizeof(uint32_t));
