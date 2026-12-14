// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// D44: every position input of one MTP draft pass in one program. A draft pass runs `steps` draft rows per lane at
// Q = P + s (s = 0 .. steps - 1, P the lane's device position); each (lane, step) is one SET of outputs, the tensors the
// draft row's chain (mtp_v2.forward_draft: the position adds, rows_chunk's four RoPE lookups, position_derive_lanes
// and derive_qsa_verify_inputs(single_row=True)) produces at Q:
//   Q (uint32 [1,1,1,1]), Q & ~31, Q >> 2 (int32 [1]), the top-k search bound min(max((Q + 1) >> 2, block_topk), blocks),
//   the indexer mask, row_keep_bits and row_fill rows (32 identical rows: the single-row templates are clamped to row 0),
//   the live mask row (row 0 of the mask), the pool select tile pair (row Q % 4 of the verify pool-select stack, from
//   a resident table of the four relayouts), and the four RoPE row tiles: row j of cos / sin = table row Q - S + j, row
//   i of the block-start tiles = table row (Q & ~3) - S + (i < block_count ? 4 i : 0).
// DQ1 verify form (named arg verify_form = 1, lab note "2026-12-09 - q38fn qsa lanes batching"): a SET is one verify pass
// of R live rows at P (step 0); the mask / keep / fill rows are clamped, row j at Q_j = P + min(j, R - 1) (the verify
// templates' clamp; R = 1 is the draft's), the top-k bound is the last row's, the live mask has R rows, and two more
// scalars are written: (P & ~31) + 32 (kv_block_start_next) and (P >> 2) + 1 (the second block index). The position
// itself is not written (the verify inputs reference the lane's own scalar).
// Integer and copy work only (bitwise the chain). The mask / keep / fill rows are assembled as in derive_lanes.cpp
// (bulk regions cut at the 64-byte grain, boundary lanes stored by the RISC); each core builds them once and writes
// them to its range of the set's 32 rows. MT1: the bulk regions come from L1, not from the templates in DRAM: every
// core reads 64 bytes of the MASK and ones templates once, doubles them into pristine MASK / ones regions by local
// NoC copies, and builds each row from those (and local NoC zero fills), restoring only the bytes the previous row
// changed. (The templates are one DRAM page each, so the per-chunk template reads of every core in every set all
// queued on one bank: ~13 MB per draft pass at a 262144-token allocation.) The bytes written are unchanged. Per-core roles: bit 0 the scalars, the live mask row and the pool
// select; bit 1 + k the RoPE tile k (cos, sin, block-start cos, block-start sin).
// Named compile-time args: blocks, slots, block_topk, ring_mask, kv_block_start_mask, lane_block_mask, all_ones,
// rope_dim, block_count, pool_width, cb_stage, mask_chunk_limit, stage_capacity, verify_form, cache_write_rows.
// Compile-time args: TensorAccessorArgs of the 20 tensors below (set 0's; every set's tensor of a kind has the same
// layout), chained from 0, then (verify_form) the two verify scalars'. Runtime args: 0 the lane's
// position P, 1 its rotary shift S, 2 bf16 templates [zeros | mask], 3 uint32 templates [zeros | ones], 4 cos table,
// 5 sin table, 6 pool-select tiles [4 x (32 x 64)], 7 out Q, 8 out kv_block_start, 9 out block_index_i32, 10 out
// topk_valid_length, 11 out indexer_neg_mask [32 rows], 12 out live mask [1 row], 13 out row_keep_bits, 14 out
// row_fill, 15 out pool_select, 16 out cos, 17 out sin, 18 out block-start cos, 19 out block-start sin (buffer
// addresses), 20 out kv_block_start_next, 21 out second block index (verify form; else unused), 22 step s, 23 first
// row, 24 end row, 25 roles, 26 clamp rows R (row j's position is Q + min(j, R - 1)), 27 live mask rows.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t blocks = get_named_compile_time_arg_val("blocks");
constexpr uint32_t slots = get_named_compile_time_arg_val("slots");
constexpr uint32_t block_topk = get_named_compile_time_arg_val("block_topk");
constexpr uint32_t ring_mask = get_named_compile_time_arg_val("ring_mask");
constexpr uint32_t kv_block_start_mask = get_named_compile_time_arg_val("kv_block_start_mask");
constexpr uint32_t lane_block_mask = get_named_compile_time_arg_val("lane_block_mask");
constexpr uint32_t all_ones = get_named_compile_time_arg_val("all_ones");
constexpr uint32_t rope_dim = get_named_compile_time_arg_val("rope_dim");
constexpr uint32_t block_count = get_named_compile_time_arg_val("block_count");
constexpr uint32_t pool_width = get_named_compile_time_arg_val("pool_width");
constexpr uint32_t cb_stage = get_named_compile_time_arg_val("cb_stage");
constexpr uint32_t mask_chunk_limit = get_named_compile_time_arg_val("mask_chunk_limit");
constexpr uint32_t stage_capacity = get_named_compile_time_arg_val("stage_capacity");
constexpr uint32_t verify_form = get_named_compile_time_arg_val("verify_form");
constexpr uint32_t cache_write_rows = get_named_compile_time_arg_val("cache_write_rows");

constexpr uint32_t dram_read_grain = 64;
constexpr uint32_t bf16_tile_bytes = 2048;
constexpr uint32_t face_bytes = 512;
constexpr uint32_t face_row_bytes = 32;
constexpr uint32_t rows = 32;
constexpr uint32_t bf16_row_bytes = blocks * 2;
constexpr uint32_t u32_row_bytes = slots * 4;
constexpr uint32_t u32_row_stage = (u32_row_bytes + 63) & ~63u;
constexpr uint32_t rope_row_bytes = rope_dim * 2;
constexpr uint32_t rope_tiles = rope_dim / 32;
constexpr uint32_t rope_tile_bytes = rope_tiles * bf16_tile_bytes;
constexpr uint32_t pool_tiles_per_set = pool_width / 32;
static_assert(pool_width % 32 == 0, "whole-tile pool select");
constexpr uint32_t mask_chunk_bytes = bf16_row_bytes < mask_chunk_limit ? bf16_row_bytes : mask_chunk_limit;
constexpr uint32_t mask_chunks = (bf16_row_bytes + mask_chunk_bytes - 1) / mask_chunk_bytes;
constexpr uint32_t mask_buffers = mask_chunks > 1 ? 2 : 1;
static_assert(bf16_row_bytes % dram_read_grain == 0 && mask_chunk_bytes % dram_read_grain == 0, "64-byte mask chunks");
static_assert(rope_dim % 32 == 0 && rope_row_bytes % dram_read_grain == 0, "whole-tile RoPE rows");
static_assert(block_count <= rows, "block-start lanes fit one row tile");
// staging layout (bytes from the reserved block); every region 64-byte aligned
constexpr uint32_t stage_mask = 0;
constexpr uint32_t stage_keep = stage_mask + mask_buffers * mask_chunk_bytes;
constexpr uint32_t stage_fill = stage_keep + u32_row_stage;
constexpr uint32_t stage_rope_rows = stage_fill + u32_row_stage;      // 32 table rows
constexpr uint32_t stage_rope_tile = stage_rope_rows + rows * rope_row_bytes;  // the assembled row tiles
constexpr uint32_t stage_pool = stage_rope_tile + rope_tile_bytes;            // the pool-select tile pair
constexpr uint32_t stage_scalars = stage_pool + pool_tiles_per_set * bf16_tile_bytes;  // P, S, then the six outputs (64 B each)
constexpr uint32_t stage_pristine_mask = stage_scalars + 8 * 64;               // MASK on a whole chunk (MT1)
constexpr uint32_t stage_pristine_ones = stage_pristine_mask + mask_chunk_bytes;  // all_ones on a whole u32 row
constexpr uint32_t stage_bytes = stage_pristine_ones + u32_row_stage;
static_assert(stage_bytes <= stage_capacity, "CB cb_stage cannot hold the staging layout");

FORCE_INLINE uint32_t mask_chunk_size(uint32_t chunk) {
    const uint32_t start = chunk * mask_chunk_bytes;
    return bf16_row_bytes - start < mask_chunk_bytes ? bf16_row_bytes - start : mask_chunk_bytes;
}
FORCE_INLINE uint32_t mask_buffer(uint32_t chunk) { return stage_mask + (chunk & 1) * mask_chunk_bytes; }

template <typename Accessor>
FORCE_INLINE void read_bytes(
    const Accessor& src, DataflowBuffer& buffer, uint32_t bytes, uint32_t page, uint32_t page_offset, uint32_t l1_offset) {
    const Noc noc;
    if (bytes) {
        noc.async_read(src, buffer, bytes, {.page_id = page, .offset_bytes = page_offset}, {.offset_bytes = l1_offset});
    }
}

template <typename Accessor>
FORCE_INLINE void write_bytes(
    DataflowBuffer& buffer, const Accessor& dst, uint32_t bytes, uint32_t l1_offset, uint32_t page, uint32_t page_offset) {
    const Noc noc;
    noc.async_write(buffer, dst, bytes, {.offset_bytes = l1_offset}, {.page_id = page, .offset_bytes = page_offset});
}

// One RoPE row tile pair: row j = table row `first + j` (cos / sin) or `first + (j < block_count ? 4 j : 0)` (the
// block-start rows), staged row by row, rearranged into tile faces by the RISC (row j, 16-column group g -> tile g / 2,
// face (j / 16) * 2 + g % 2, face row j % 16), written as whole tiles.
template <typename Table, typename Out>
FORCE_INLINE void rope_tile(
    DataflowBuffer& stage, CoreLocalMem<volatile uint32_t>& words, const Table& table, const Out& out, uint32_t first,
    bool block_rows) {
    const Noc noc;
    for (uint32_t j = 0; j < rows; ++j) {
        const uint32_t row = first + (block_rows ? (j < block_count ? 4 * j : 0) : j);
        read_bytes(table, stage, rope_row_bytes, row, 0, stage_rope_rows + j * rope_row_bytes);
    }
    noc.async_read_barrier();
    for (uint32_t j = 0; j < rows; ++j) {
        for (uint32_t g = 0; g < rope_dim / 16; ++g) {
            const uint32_t dst =
                (g >> 1) * bf16_tile_bytes + (((j >> 4) << 1) + (g & 1)) * face_bytes + (j & 15) * face_row_bytes;
            const uint32_t src = stage_rope_rows + j * rope_row_bytes + g * face_row_bytes;
            for (uint32_t w = 0; w < face_row_bytes / 4; ++w) {
                words[(stage_rope_tile + dst) / 4 + w] = words[src / 4 + w];
            }
        }
    }
    for (uint32_t t = 0; t < rope_tiles; ++t) {
        write_bytes(stage, out, bf16_tile_bytes, stage_rope_tile + t * bf16_tile_bytes, t, 0);
    }
    noc.async_write_barrier();  // the row and tile staging are reused by the next table
}

FORCE_INLINE uint32_t round_grain(uint32_t bytes) { return (bytes + dram_read_grain - 1) & ~(dram_read_grain - 1); }

// A local L1 copy [src, src + bytes) -> [dst, ...) (stage offsets, 16-byte aligned) by a NoC loopback read; the caller
// barriers.
FORCE_INLINE void local_copy(uint32_t base, uint32_t src, uint32_t dst, uint32_t bytes) {
    if (bytes) {
        noc_async_read(get_noc_addr(base + src), base + dst, bytes);
    }
}

// Fill [region, region + bytes) by doubling its first 64 bytes (already staged) with local copies.
FORCE_INLINE void double_fill(uint32_t base, uint32_t region, uint32_t bytes) {
    for (uint32_t have = dram_read_grain; have < bytes; have *= 2) {
        local_copy(base, region, region + have, bytes - have < have ? bytes - have : have);
        noc_async_read_barrier();
    }
}

void kernel_main() {
    constexpr auto position_args = TensorAccessorArgs<0>();
    constexpr auto shift_args = TensorAccessorArgs<position_args.next_compile_time_args_offset()>();
    constexpr auto bf16_templates_args = TensorAccessorArgs<shift_args.next_compile_time_args_offset()>();
    constexpr auto u32_templates_args = TensorAccessorArgs<bf16_templates_args.next_compile_time_args_offset()>();
    constexpr auto cos_table_args = TensorAccessorArgs<u32_templates_args.next_compile_time_args_offset()>();
    constexpr auto sin_table_args = TensorAccessorArgs<cos_table_args.next_compile_time_args_offset()>();
    constexpr auto pool_tiles_args = TensorAccessorArgs<sin_table_args.next_compile_time_args_offset()>();
    constexpr auto q_args = TensorAccessorArgs<pool_tiles_args.next_compile_time_args_offset()>();
    constexpr auto kv_block_start_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto block_index_args = TensorAccessorArgs<kv_block_start_args.next_compile_time_args_offset()>();
    constexpr auto topk_args = TensorAccessorArgs<block_index_args.next_compile_time_args_offset()>();
    constexpr auto mask_args = TensorAccessorArgs<topk_args.next_compile_time_args_offset()>();
    constexpr auto live_mask_args = TensorAccessorArgs<mask_args.next_compile_time_args_offset()>();
    constexpr auto keep_args = TensorAccessorArgs<live_mask_args.next_compile_time_args_offset()>();
    constexpr auto fill_args = TensorAccessorArgs<keep_args.next_compile_time_args_offset()>();
    constexpr auto pool_args = TensorAccessorArgs<fill_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<pool_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto bs_cos_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();
    constexpr auto bs_sin_args = TensorAccessorArgs<bs_cos_args.next_compile_time_args_offset()>();

    const auto position_in = TensorAccessor(position_args, get_arg_val<uint32_t>(0));
    const auto shift_in = TensorAccessor(shift_args, get_arg_val<uint32_t>(1));
    const auto bf16_templates = TensorAccessor(bf16_templates_args, get_arg_val<uint32_t>(2));
    const auto u32_templates = TensorAccessor(u32_templates_args, get_arg_val<uint32_t>(3));
    const auto cos_table = TensorAccessor(cos_table_args, get_arg_val<uint32_t>(4));
    const auto sin_table = TensorAccessor(sin_table_args, get_arg_val<uint32_t>(5));
    const auto pool_tiles = TensorAccessor(pool_tiles_args, get_arg_val<uint32_t>(6));
    [[maybe_unused]] const auto q_out = TensorAccessor(q_args, get_arg_val<uint32_t>(7));
    const auto kv_block_start_out = TensorAccessor(kv_block_start_args, get_arg_val<uint32_t>(8));
    const auto block_index_out = TensorAccessor(block_index_args, get_arg_val<uint32_t>(9));
    const auto topk_out = TensorAccessor(topk_args, get_arg_val<uint32_t>(10));
    const auto mask_out = TensorAccessor(mask_args, get_arg_val<uint32_t>(11));
    const auto live_mask_out = TensorAccessor(live_mask_args, get_arg_val<uint32_t>(12));
    const auto keep_out = TensorAccessor(keep_args, get_arg_val<uint32_t>(13));
    const auto fill_out = TensorAccessor(fill_args, get_arg_val<uint32_t>(14));
    const auto pool_out = TensorAccessor(pool_args, get_arg_val<uint32_t>(15));
    const auto cos_out = TensorAccessor(cos_args, get_arg_val<uint32_t>(16));
    const auto sin_out = TensorAccessor(sin_args, get_arg_val<uint32_t>(17));
    const auto bs_cos_out = TensorAccessor(bs_cos_args, get_arg_val<uint32_t>(18));
    const auto bs_sin_out = TensorAccessor(bs_sin_args, get_arg_val<uint32_t>(19));
    const uint32_t step = get_arg_val<uint32_t>(22);
    const uint32_t row_begin = get_arg_val<uint32_t>(23);
    const uint32_t row_end = get_arg_val<uint32_t>(24);
    const uint32_t roles = get_arg_val<uint32_t>(25);
    const uint32_t clamp_rows = get_arg_val<uint32_t>(26);
    const uint32_t live_rows = get_arg_val<uint32_t>(27);
    const bool leader = roles & 1u;

    const Noc noc;
    DataflowBuffer stage(cb_stage);
    stage.reserve_back(1);
    const uint32_t base = stage.get_write_ptr();
    CoreLocalMem<volatile uint32_t> words(base);
    CoreLocalMem<volatile uint16_t> halves(base);

    {
        // P, S and the first row group's templates in one batch of reads
        read_bytes(position_in, stage, dram_read_grain, 0, 0, stage_scalars);
        read_bytes(shift_in, stage, dram_read_grain, 0, 0, stage_scalars + 64);
        // the grains the rows are built from: 64 bytes of MASK (bf16 templates' second half) and of all_ones (the
        // uint32 templates' second half), doubled into whole pristine regions below
        read_bytes(bf16_templates, stage, dram_read_grain, 0, bf16_row_bytes, stage_pristine_mask);
        read_bytes(u32_templates, stage, dram_read_grain, 0, u32_row_bytes, stage_pristine_ones);
        noc.async_read_barrier();
    }
    double_fill(base, stage_pristine_mask, mask_chunk_bytes);
    double_fill(base, stage_pristine_ones, u32_row_stage);
    // the starting rows: the mask buffers all MASK, the keep row zeros, the fill row all_ones (the templates' first
    // states); `*_dirty` tracks the bytes from 0 that may differ from that state since (64-byte rounded)
    for (uint32_t b = 0; b < mask_buffers; ++b) {
        local_copy(base, stage_pristine_mask, mask_buffer(b), mask_chunk_bytes);
    }
    local_copy(base, stage_pristine_ones, stage_fill, u32_row_stage);
    noc.async_write_zeros(stage, u32_row_stage, {.offset_bytes = stage_keep});
    noc.write_zeros_l1_barrier();
    noc_async_read_barrier();
    uint32_t mask_dirty[2] = {0, 0};
    uint32_t keep_dirty = 0, fill_dirty = 0;

    const uint32_t position = words[stage_scalars / 4] + step;  // Q = P + s
    const uint32_t shift = words[stage_scalars / 4 + 16];
    const uint32_t block_start = position & lane_block_mask;

    // the RoPE tiles first (their table reads overlap the row work below)
    const uint32_t rope_row = position - shift, rope_block_row = block_start - shift;
    if (roles & 2u) {
        rope_tile(stage, words, cos_table, cos_out, rope_row, false);
    }
    if (roles & 4u) {
        rope_tile(stage, words, sin_table, sin_out, rope_row, false);
    }
    if (roles & 8u) {
        rope_tile(stage, words, cos_table, bs_cos_out, rope_block_row, true);
    }
    if (roles & 16u) {
        rope_tile(stage, words, sin_table, bs_sin_out, rope_block_row, true);
    }

    if (leader) {
        // the pool-select tile pair of Q % 4 and the scalars; the top-k bound is the last live row's (Q + R - 1)
        const uint32_t pool_first = (position & ring_mask) * pool_tiles_per_set;
        for (uint32_t t = 0; t < pool_tiles_per_set; ++t) {
            read_bytes(pool_tiles, stage, bf16_tile_bytes, pool_first + t, 0, stage_pool + t * bf16_tile_bytes);
        }
        const uint32_t last_complete = (position + clamp_rows) >> 2;
        const uint32_t topk_raised = last_complete > block_topk ? last_complete : block_topk;
        words[stage_scalars / 4 + 32] = position;
        words[stage_scalars / 4 + 48] = position & kv_block_start_mask;
        words[stage_scalars / 4 + 64] = position >> 2;
        words[stage_scalars / 4 + 80] = topk_raised < blocks ? topk_raised : blocks;
        if constexpr (!verify_form) {
            write_bytes(stage, q_out, 4, stage_scalars + 128, 0, 0);
        }
        write_bytes(stage, kv_block_start_out, 4, stage_scalars + 192, 0, 0);
        write_bytes(stage, block_index_out, 4, stage_scalars + 256, 0, 0);
        write_bytes(stage, topk_out, 4, stage_scalars + 320, 0, 0);
        if constexpr (verify_form) {
            // (a discarded constexpr branch outside a template is still instantiated: the draft form, which has no
            // verify accessors, reads offset 0 here, never used)
            constexpr auto next_start_args =
                TensorAccessorArgs<verify_form ? bs_sin_args.next_compile_time_args_offset() : 0>();
            constexpr auto next_index_args = TensorAccessorArgs<next_start_args.next_compile_time_args_offset()>();
            const auto next_start_out = TensorAccessor(next_start_args, get_arg_val<uint32_t>(20));
            const auto next_index_out = TensorAccessor(next_index_args, get_arg_val<uint32_t>(21));
            words[stage_scalars / 4 + 96] = (position & kv_block_start_mask) + cache_write_rows;
            words[stage_scalars / 4 + 112] = (position >> 2) + 1;
            write_bytes(stage, next_start_out, 4, stage_scalars + 384, 0, 0);
            write_bytes(stage, next_index_out, 4, stage_scalars + 448, 0, 0);
        }
        noc.async_read_barrier();
        for (uint32_t t = 0; t < pool_tiles_per_set; ++t) {
            write_bytes(stage, pool_out, bf16_tile_bytes, stage_pool + t * bf16_tile_bytes, t, 0);
        }
    }

    // This core's rows in groups of one position: row j < R - 1 its own (Q + j), the rows from R - 1 on one group.
    uint32_t row = row_begin;
    while (row < row_end) {
        const uint32_t clamp_row = clamp_rows - 1;
        const uint32_t group_end = row < clamp_row ? row + 1 : row_end;
        const uint32_t q = position + (row < clamp_row ? row : clamp_row);
        if (row != row_begin) {
            // the previous group's rows are out of the staging before it is rebuilt
            noc.async_write_barrier();
        }
        const uint32_t context = q + 1;
        const uint32_t complete_blocks = context >> 2;
        const uint32_t selected = complete_blocks < block_topk ? complete_blocks : block_topk;
        const uint32_t low = selected << 2;
        const uint32_t high = low + (context & ring_mask);
        const uint32_t tail_shift = (complete_blocks - selected) << 2;
        const uint32_t live_end = group_end < live_rows ? group_end : live_rows;

        // indexer_neg_mask rows: MASK everywhere, +0.0 below complete_blocks (as derive_lanes.cpp), chunk by chunk,
        // each chunk to every row of the group (and the group's live rows to the live mask)
        const uint32_t zero_bytes = complete_blocks * 2;
        for (uint32_t chunk = 0; chunk < mask_chunks; ++chunk) {
            const uint32_t start = chunk * mask_chunk_bytes, bytes = mask_chunk_size(chunk), buffer = mask_buffer(chunk);
            if (chunk >= mask_buffers) {  // this buffer's previous chunk is out before it is rebuilt
                noc.async_write_barrier();
            }
            const uint32_t zero_end =
                zero_bytes <= start ? 0 : (zero_bytes - start < bytes ? zero_bytes - start : bytes);
            const uint32_t bulk = zero_end & ~(dram_read_grain - 1);
            // MASK back on [bulk, dirty), zeros on [0, bulk), the boundary lanes by the RISC
            uint32_t& dirty = mask_dirty[(chunk & 1) & (mask_buffers - 1)];
            if (dirty > bulk) {
                local_copy(base, stage_pristine_mask + bulk, buffer + bulk, dirty - bulk);
            }
            noc.async_write_zeros(stage, bulk, {.offset_bytes = buffer});
            noc.write_zeros_l1_barrier();
            noc_async_read_barrier();
            for (uint32_t k = bulk / 2; k < zero_end / 2; ++k) {
                halves[buffer / 2 + k] = 0;
            }
            dirty = round_grain(zero_end);
            for (uint32_t r = row; r < group_end; ++r) {
                write_bytes(stage, mask_out, bytes, buffer, r, start);
            }
            for (uint32_t r = row; r < live_end; ++r) {
                write_bytes(stage, live_mask_out, bytes, buffer, r, start);
            }
        }

        // row_keep_bits: zeros, all_ones below low (zeros back on [bulk, dirty))
        {
            const uint32_t bulk = (low * 4) & ~(dram_read_grain - 1);
            local_copy(base, stage_pristine_ones, stage_keep, bulk);
            noc.async_write_zeros(stage, keep_dirty > bulk ? keep_dirty - bulk : 0, {.offset_bytes = stage_keep + bulk});
            noc.write_zeros_l1_barrier();
            noc_async_read_barrier();
            for (uint32_t k = bulk / 4; k < low; ++k) {
                words[stage_keep / 4 + k] = all_ones;
            }
            keep_dirty = round_grain(low * 4);
        }
        // row_fill: all_ones from high, slot + tail_shift on [low, high), zeros below low (all_ones back on
        // [bulk, dirty))
        {
            const uint32_t bulk = (high * 4) & ~(dram_read_grain - 1);
            if (fill_dirty > bulk) {
                local_copy(base, stage_pristine_ones + bulk, stage_fill + bulk, fill_dirty - bulk);
            }
            noc.async_write_zeros(stage, bulk, {.offset_bytes = stage_fill});
            noc.write_zeros_l1_barrier();
            noc_async_read_barrier();
            for (uint32_t k = bulk / 4; k < high; ++k) {
                words[stage_fill / 4 + k] = 0;
            }
            for (uint32_t k = low; k < high; ++k) {
                words[stage_fill / 4 + k] = k + tail_shift;
            }
            fill_dirty = round_grain(high * 4);
        }
        for (uint32_t r = row; r < group_end; ++r) {
            write_bytes(stage, keep_out, u32_row_bytes, stage_keep, r, 0);
            write_bytes(stage, fill_out, u32_row_bytes, stage_fill, r, 0);
        }
        row = group_end;
    }
    noc.async_write_barrier();
    stage.push_back(1);
}
