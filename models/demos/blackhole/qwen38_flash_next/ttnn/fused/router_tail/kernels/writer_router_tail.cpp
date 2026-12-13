// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Router tail, writer: the top-k of one 32-row tile as ROW_MAJOR rows of top_k bf16 scores and top_k uint16
// indices (the untilize + uint16 typecast of the composed chain).  The scores tile is [token, k]; the index tile
// is the sort's transposed [k, token] uint32 tile.  Rows are staged at a 64-byte pitch before the NoC write.
// Runtime arg 4 (token_mask) names the rows this core writes.
// Named arg logits_sharded = 1: the second half of the logits comes from the router linear's bf16 L1 width shard by
// NoC address (runtime args 6.. = tiles per shard, then the NoC x, y of each shard's core), as the reader reads it.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t scores_addr = get_arg_val<uint32_t>(0);
    const uint32_t indices_addr = get_arg_val<uint32_t>(1);
    const uint32_t tile_row = get_arg_val<uint32_t>(2);
    const uint32_t rows_in_tile = get_arg_val<uint32_t>(3);
    const uint32_t token_mask =
        get_arg_val<uint32_t>(4);  // bit r: this core writes row r (all ones: one core per tile)
    const uint32_t logits_addr = get_arg_val<uint32_t>(5);
    // the tree (see compute_router_tail.cpp): this core's logits tiles start at first_tile; a leaf (leaf != 0) sends
    // its sorted top 32 into the merge core's (merge_x, merge_y) cb_leaf_v / cb_leaf_i page leaf - 1
    const uint32_t first_tile = get_arg_val<uint32_t>(6);
    const uint32_t leaf = get_arg_val<uint32_t>(7);
    const uint32_t merge_x = get_arg_val<uint32_t>(8);
    const uint32_t merge_y = get_arg_val<uint32_t>(9);

    constexpr uint32_t cb_in0 = get_named_compile_time_arg_val("cb_in0");
    constexpr uint32_t cb_in_half = get_named_compile_time_arg_val("cb_in_half");
    constexpr uint32_t Wt = get_named_compile_time_arg_val("Wt");
    constexpr uint32_t cb_idx_t = get_named_compile_time_arg_val("cb_idx_t");
    constexpr uint32_t cb_scores = get_named_compile_time_arg_val("cb_scores");
    constexpr uint32_t cb_stage = get_named_compile_time_arg_val("cb_stage");
    constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k");
    constexpr uint32_t logits_sharded = get_named_compile_time_arg_val("logits_sharded");
    constexpr uint32_t leaf_tiles = get_named_compile_time_arg_val("leaf_tiles");
    constexpr uint32_t half_tiles = leaf_tiles / 2;
    constexpr uint32_t sem_id = get_named_compile_time_arg_val("sem_id");
    constexpr uint32_t cb_vals_t = get_named_compile_time_arg_val("cb_vals_t");
    constexpr uint32_t cb_leaf_v = get_named_compile_time_arg_val("cb_leaf_v");
    constexpr uint32_t cb_leaf_i = get_named_compile_time_arg_val("cb_leaf_i");
    constexpr uint32_t row_bytes = top_k * 2;
    constexpr uint32_t stage_pitch = 64;

    constexpr auto scores_args = TensorAccessorArgs<0, 0>();
    constexpr auto indices_args = TensorAccessorArgs<
        scores_args.next_compile_time_args_offset(),
        scores_args.next_common_runtime_args_offset()>();
    constexpr auto logits_args = TensorAccessorArgs<
        indices_args.next_compile_time_args_offset(),
        indices_args.next_common_runtime_args_offset()>();
    const auto scores_out = TensorAccessor(scores_args, scores_addr);
    const auto indices_out = TensorAccessor(indices_args, indices_addr);
    const auto logits = TensorAccessor(logits_args, logits_addr);

    const Noc noc;
    {
        // the second half of the logits tiles, on this RISC's NoC, into the pages the reader reserved (cb_in0 is
        // filled once per program, so its write pointer here is the reader's)
        DataflowBuffer in0(cb_in0);
        DataflowBuffer in_half(cb_in_half);
        const uint32_t tile_bytes = in0.get_entry_size();
        if constexpr (logits_sharded) {
            const uint32_t tiles_per_shard = get_arg_val<uint32_t>(10);
            const uint32_t dst = in0.get_write_ptr();
            for (uint32_t j = half_tiles; j < leaf_tiles; ++j) {
                const uint32_t w = first_tile + j;
                const uint32_t shard = w / tiles_per_shard;
                const uint64_t src = get_noc_addr(
                    get_arg_val<uint32_t>(11 + 2 * shard),
                    get_arg_val<uint32_t>(12 + 2 * shard),
                    logits_addr + (w - shard * tiles_per_shard) * tile_bytes);
                noc_async_read(src, dst + j * tile_bytes, tile_bytes);
            }
            noc_async_read_barrier();
        } else {
            for (uint32_t j = half_tiles; j < leaf_tiles; ++j) {
                noc.async_read(
                    logits,
                    in0,
                    tile_bytes,
                    {.page_id = tile_row * Wt + first_tile + j},
                    {.offset_bytes = j * tile_bytes});
            }
            noc.async_read_barrier();
        }
        in_half.reserve_back(1);
        in_half.push_back(1);
    }
    if (leaf != 0) {
        // a leaf: its sorted top 32 (DST 0 / 2 as packed) into the merge core's leaf pages, then the semaphore
        DataflowBuffer vals_tile(cb_vals_t);
        DataflowBuffer idx_tile(cb_idx_t);
        DataflowBuffer leaf_v(cb_leaf_v);
        DataflowBuffer leaf_i(cb_leaf_i);
        const uint32_t v_bytes = leaf_v.get_entry_size();
        const uint32_t i_bytes = leaf_i.get_entry_size();
        const uint32_t v_dst = leaf_v.get_write_ptr() + (leaf - 1) * v_bytes;  // this core's (never used) pages: the
        const uint32_t i_dst = leaf_i.get_write_ptr() + (leaf - 1) * i_bytes;  // merge core's CBs sit at one address
        vals_tile.wait_front(1);
        idx_tile.wait_front(1);
        noc_async_write(vals_tile.get_read_ptr(), get_noc_addr(merge_x, merge_y, v_dst), v_bytes);
        noc_async_write(idx_tile.get_read_ptr(), get_noc_addr(merge_x, merge_y, i_dst), i_bytes);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(merge_x, merge_y, get_semaphore(sem_id)), 1);
        noc_async_atomic_barrier();
        vals_tile.pop_front(1);
        idx_tile.pop_front(1);
        return;
    }
    DataflowBuffer index_tile(cb_idx_t);
    DataflowBuffer score_tile(cb_scores);
    DataflowBuffer stage(cb_stage);
    constexpr uint32_t stage_pages = get_named_compile_time_arg_val("stage_pages");
    stage.reserve_back(stage_pages);
    const uint32_t stage_base = (stage.get_write_ptr() + stage_pitch - 1) & ~(stage_pitch - 1);
    const uint32_t stage_scores = stage_base;
    const uint32_t stage_indices = stage_base + 32 * stage_pitch;

    {
        // the indices land with the sort, the scores after the sum and the division: write each as it lands
        index_tile.wait_front(1);
        const CoreLocalMem<volatile uint32_t> index_words(index_tile.get_read_ptr());
        for (uint32_t row = 0; row < rows_in_tile; ++row) {
            if (((token_mask >> row) & 1u) == 0) {
                continue;  // another core's token
            }
            const CoreLocalMem<volatile uint16_t> index_row(stage_indices + row * stage_pitch);
            const uint32_t face_row = row >> 4;
            const uint32_t in_face = row & 15;
            for (uint32_t k = 0; k < top_k; ++k) {
                index_row[k] =
                    static_cast<uint16_t>(index_words[face_row * 256 + k * 16 + in_face]);  // [k, token] uint32
            }
            noc.async_write(index_row, indices_out, row_bytes, {}, {.page_id = tile_row * 32 + row});
        }
        score_tile.wait_front(1);
        const CoreLocalMem<volatile uint16_t> score_words(score_tile.get_read_ptr());
        for (uint32_t row = 0; row < rows_in_tile; ++row) {
            if (((token_mask >> row) & 1u) == 0) {
                continue;
            }
            const CoreLocalMem<volatile uint16_t> score_row(stage_scores + row * stage_pitch);
            const uint32_t face_row = row >> 4;
            const uint32_t in_face = row & 15;
            for (uint32_t k = 0; k < top_k; ++k) {
                score_row[k] = score_words[(face_row * 2) * 256 + in_face * 16 + k];  // [token, k] bf16, k < 16
            }
            noc.async_write(score_row, scores_out, row_bytes, {}, {.page_id = tile_row * 32 + row});
        }
        noc.async_write_barrier();
        index_tile.pop_front(1);
        score_tile.pop_front(1);
        stage.push_back(stage_pages);
    }
}
