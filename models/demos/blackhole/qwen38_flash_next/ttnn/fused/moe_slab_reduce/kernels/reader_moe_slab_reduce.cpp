// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MoE slab reduce, reader. A unit is one row tile r (32 token rows) by one band of `band` output column tiles. Per
// unit: the top_k score tiles of row tile r the fused weighted reduce's reader builds (column 0, row j = the bf16 score
// when this device owns the slot's expert, else +0.0) -> cb_scores; and per slot k the band's 32 rows of the
// [top_k, rows, 2560] ROW_MAJOR combine pages, row j at j * band * 64 bytes, as `band` row-major tile pages ->
// cb_stage. Owned (row, slot) rows are read from DRAM; the others stay +0.0 (the zero seed), so unowned slots are
// never read (their score is +0.0 too).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t pages_addr = get_arg_val<uint32_t>(0);
    const uint32_t scores_addr = get_arg_val<uint32_t>(1);
    const uint32_t indices_addr = get_arg_val<uint32_t>(2);
    const uint32_t owner_addr = get_arg_val<uint32_t>(3);
    const uint32_t first_unit = get_arg_val<uint32_t>(4);
    const uint32_t units = get_arg_val<uint32_t>(5);

    constexpr uint32_t cb_stage = get_named_compile_time_arg_val("cb_stage");
    constexpr uint32_t cb_scores = get_named_compile_time_arg_val("cb_scores");
    constexpr uint32_t cb_owner = get_named_compile_time_arg_val("cb_owner");
    constexpr uint32_t cb_route = get_named_compile_time_arg_val("cb_route");
    constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k");
    constexpr uint32_t band = get_named_compile_time_arg_val("band");    // output column tiles per unit
    constexpr uint32_t bands = get_named_compile_time_arg_val("bands");  // per row tile
    constexpr uint32_t rows = get_named_compile_time_arg_val("rows");
    constexpr uint32_t owner_bytes = get_named_compile_time_arg_val("owner_bytes");
    constexpr uint32_t route_bytes = top_k * 2;  // one ROW_MAJOR routing row
    constexpr uint32_t route_pitch = 64;         // staged routing row pitch: a DRAM page lands at its own 64-byte phase
    constexpr uint32_t route_words = route_pitch / 2;
    constexpr uint32_t tile_bytes = 2048;
    constexpr uint32_t tile_rows = 32;
    constexpr uint32_t segment_bytes = band * 64;  // one token row of the band: band x 32 bf16
    static_assert(top_k <= 32, "one staged routing row holds 32 slots");

    constexpr auto pages_args = TensorAccessorArgs<0, 0>();
    constexpr auto scores_args =
        TensorAccessorArgs<pages_args.next_compile_time_args_offset(), pages_args.next_common_runtime_args_offset()>();
    constexpr auto indices_args = TensorAccessorArgs<
        scores_args.next_compile_time_args_offset(),
        scores_args.next_common_runtime_args_offset()>();
    constexpr auto owner_args = TensorAccessorArgs<
        indices_args.next_compile_time_args_offset(),
        indices_args.next_common_runtime_args_offset()>();
    const auto pages = TensorAccessor(pages_args, pages_addr);
    const auto scores = TensorAccessor(scores_args, scores_addr);
    const auto indices = TensorAccessor(indices_args, indices_addr);
    const auto owner = TensorAccessor(owner_args, owner_addr);

    const Noc noc;
    DataflowBuffer stage(cb_stage);
    DataflowBuffer score_tiles(cb_scores);
    DataflowBuffer owner_row(cb_owner);
    DataflowBuffer route(cb_route);

    owner_row.reserve_back(1);
    const uint32_t owner_base = owner_row.get_write_ptr();
    noc.async_read(owner, CoreLocalMem<uint32_t>(owner_base), owner_bytes, {.page_id = 0}, {});
    route.reserve_back(2);
    const uint32_t route_indices_base = route.get_write_ptr();
    const uint32_t route_scores_base = route_indices_base + tile_rows * route_pitch;
    noc.async_read_barrier();

    const CoreLocalMem<volatile uint16_t> owner_flags(owner_base);
    const CoreLocalMem<volatile uint16_t> route_indices(route_indices_base);
    const CoreLocalMem<volatile uint16_t> route_scores(route_scores_base);
    uint32_t owned[tile_rows];
    uint32_t routed_row_tile = 0xFFFFFFFFu;

    for (uint32_t unit = first_unit; unit < first_unit + units; ++unit) {
        const uint32_t row_tile = unit / bands, column_band = unit % bands;
        if (row_tile != routed_row_tile) {
            // the row tile's routing rows and which of its (row, slot) the device owns
            for (uint32_t j = 0; j < tile_rows; ++j) {
                const uint32_t row = row_tile * tile_rows + j;
                noc.async_read(
                    indices,
                    CoreLocalMem<uint32_t>(route_indices_base + j * route_pitch),
                    route_bytes,
                    {.page_id = row},
                    {});
                noc.async_read(
                    scores,
                    CoreLocalMem<uint32_t>(route_scores_base + j * route_pitch),
                    route_bytes,
                    {.page_id = row},
                    {});
            }
            noc.async_read_barrier();
            for (uint32_t j = 0; j < tile_rows; ++j) {
                uint32_t row_owned = 0;
                for (uint32_t k = 0; k < top_k; ++k) {
                    if (owner_flags[route_indices[j * route_words + k]] != 0) {
                        row_owned |= 1u << k;
                    }
                }
                owned[j] = row_owned;
            }
            routed_row_tile = row_tile;
        }

        // every activation row and score tile starts as zeros; the owned rows / scores are written over them
        stage.reserve_back(top_k * band);
        const uint32_t stage_base = stage.get_write_ptr();
        score_tiles.reserve_back(top_k);
        const uint32_t score_base = score_tiles.get_write_ptr();
        noc.async_write_zeros(CoreLocalMem<uint32_t>(stage_base), top_k * band * tile_bytes, {});
        noc.write_zeros_l1_barrier();
        noc.async_write_zeros(CoreLocalMem<uint32_t>(score_base), top_k * tile_bytes, {});
        noc.write_zeros_l1_barrier();

        // deepseek_moe_fast_reduce_nc_fused_reader.cpp: tile k, column 0, row j = score[j][k] when owned, else +0.0
        const CoreLocalMem<volatile uint16_t> score_words(score_base);
        for (uint32_t j = 0; j < tile_rows; ++j) {
            const uint32_t column0_element = (j < 16) ? j * 16 : 512 + (j - 16) * 16;
            for (uint32_t k = 0; k < top_k; ++k) {
                if (owned[j] & (1u << k)) {
                    score_words[k * 1024 + column0_element] = route_scores[j * route_words + k];
                }
            }
        }

        // the owned rows of the band, slot-major: slot k's 32 rows are `band` row-major tile pages
        const uint32_t offset = column_band * segment_bytes;
        for (uint32_t k = 0; k < top_k; ++k) {
            for (uint32_t j = 0; j < tile_rows; ++j) {
                if (owned[j] & (1u << k)) {
                    noc.async_read(
                        pages,
                        CoreLocalMem<uint32_t>(stage_base + k * band * tile_bytes + j * segment_bytes),
                        segment_bytes,
                        {.page_id = k * rows + row_tile * tile_rows + j, .offset_bytes = offset},
                        {});
                }
            }
        }
        noc.async_read_barrier();
        score_tiles.push_back(top_k);
        stage.push_back(top_k * band);
    }
    owner_row.push_back(1);
    route.push_back(2);
}
