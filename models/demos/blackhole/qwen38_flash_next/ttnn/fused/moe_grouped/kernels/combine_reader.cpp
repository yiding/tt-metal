// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// moe_grouped combine, reader: moe_slab_reduce's reader (reader_moe_slab_reduce.cpp) with the owned (row, slot) rows
// taken from the expert-sorted rows through the dispatch's row map instead of moe_compute's [top_k, rows, 2560]
// pages. A unit is one row tile r (32 token rows) by one band of `band` output column tiles. Per unit: the top_k score
// tiles (column 0, row j = the bf16 score when the slot is owned, else +0.0) -> cb_scores; per slot k the band's 32
// rows (row j at j * band * 64 bytes, owned rows read, the rest +0.0) as `band` row-major tile pages -> cb_stage.
// The compute and writer are moe_slab_reduce's (combine_compute.cpp / combine_writer.cpp: the same code, with the
// unit range of this core from the pass table), so the output is its chain's bit for bit when the rows are equal.
// A pass covers rows [first, end) (pass table page `pass`); its units are split evenly over the combine cores; this
// reader hands the count to the compute through cb_ctl.
// T10:
// - route_tiled: the scores come as the router's bf16 TILE [rows, 10 (32)] tensor (one 2 KB tile page per row tile,
//   row j's slots at face (j / 16) * 2, face row j % 16) instead of its ROW_MAJOR copy: the same values.
// - has_shared (moe_post's epilogue): per unit also the shared partial's band tiles (bf16 TILE [rows, 2560]) ->
//   cb_shared and the row tile's sigmoid column (bf16 TILE [rows, 1 (32)], column 0) broadcast across the 32 columns
//   (binary_ng's unary_bcast<COL> of the broadcast operand: an exact copy) -> cb_sig.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "pass_units.h"

void kernel_main() {
    const uint32_t rows_addr = get_arg_val<uint32_t>(0);
    const uint32_t scores_addr = get_arg_val<uint32_t>(1);
    const uint32_t map_addr = get_arg_val<uint32_t>(2);
    const uint32_t passes_addr = get_arg_val<uint32_t>(3);
    const uint32_t pass = get_arg_val<uint32_t>(4);
    const uint32_t core = get_arg_val<uint32_t>(5);
    const uint32_t cores = get_arg_val<uint32_t>(6);
    const uint32_t shared_addr = get_arg_val<uint32_t>(7);
    const uint32_t sig_addr = get_arg_val<uint32_t>(8);

    constexpr uint32_t cb_stage = get_named_compile_time_arg_val("cb_stage");
    constexpr uint32_t cb_scores = get_named_compile_time_arg_val("cb_scores");
    constexpr uint32_t cb_route = get_named_compile_time_arg_val("cb_route");
    constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k");
    constexpr uint32_t band = get_named_compile_time_arg_val("band");
    constexpr uint32_t bands = get_named_compile_time_arg_val("bands");
    constexpr uint32_t map_words = get_named_compile_time_arg_val("map_words");  // u32 per row map page
    constexpr uint32_t route_bytes = top_k * 2;
    constexpr uint32_t route_pitch = 64;
    constexpr uint32_t route_words = route_pitch / 2;
    constexpr uint32_t map_pitch = map_words * 4;
    constexpr uint32_t tile_bytes = 2048;
    constexpr uint32_t tile_rows = 32;
    constexpr uint32_t segment_bytes = band * 64;
    constexpr uint32_t unowned = 0xFFFFFFFFu;
    constexpr uint32_t route_tiled = get_named_compile_time_arg_val("route_tiled");
    constexpr uint32_t has_shared = get_named_compile_time_arg_val("has_shared");
    constexpr uint32_t cb_shared = get_named_compile_time_arg_val("cb_shared");
    constexpr uint32_t cb_sig = get_named_compile_time_arg_val("cb_sig");
    constexpr uint32_t hidden_tiles = band * bands;
    static_assert(top_k <= map_words && map_pitch % 64 == 0, "one row map page holds a row's slots");

    constexpr auto rows_args = TensorAccessorArgs<0, 0>();
    constexpr auto scores_args =
        TensorAccessorArgs<rows_args.next_compile_time_args_offset(), rows_args.next_common_runtime_args_offset()>();
    constexpr auto map_args = TensorAccessorArgs<
        scores_args.next_compile_time_args_offset(),
        scores_args.next_common_runtime_args_offset()>();
    const auto sorted_rows = TensorAccessor(rows_args, rows_addr);
    const auto scores = TensorAccessor(scores_args, scores_addr);
    const auto row_map = TensorAccessor(map_args, map_addr);
    constexpr auto passes_args = TensorAccessorArgs<
        map_args.next_compile_time_args_offset(),
        map_args.next_common_runtime_args_offset()>();
    constexpr uint32_t cb_ctl = get_named_compile_time_arg_val("cb_ctl");
    constexpr auto shared_args = TensorAccessorArgs<
        passes_args.next_compile_time_args_offset(),
        passes_args.next_common_runtime_args_offset()>();
    constexpr auto sig_args = TensorAccessorArgs<
        shared_args.next_compile_time_args_offset(),
        shared_args.next_common_runtime_args_offset()>();
    const PassUnits split = pass_units<bands>(passes_args, passes_addr, pass, core, cores, cb_ctl);
    const uint32_t first_unit = split.first, units = split.count;
    {
        DataflowBuffer ctl(cb_ctl);
        ctl.reserve_back(1);
        *reinterpret_cast<volatile uint32_t*>(ctl.get_write_ptr()) = units;
        ctl.push_back(1);
    }

    const Noc noc;
    DataflowBuffer stage(cb_stage);
    DataflowBuffer score_tiles(cb_scores);
    DataflowBuffer route(cb_route);

    route.reserve_back(2);
    const uint32_t route_scores_base = route.get_write_ptr();
    const uint32_t map_base = route_scores_base + tile_rows * route_pitch;
    const CoreLocalMem<volatile uint16_t> route_scores(route_scores_base);
    const CoreLocalMem<volatile uint32_t> map_rows(map_base);
    uint32_t routed_row_tile = 0xFFFFFFFFu;
    // has_shared: the row tile's sigmoid tile lands after the map rows (route page 2 is the map's: 32 x 64 bytes)
    const uint32_t sig_src_base = map_base + tile_rows * map_pitch;

    for (uint32_t unit = first_unit; unit < first_unit + units; ++unit) {
        const uint32_t row_tile = unit / bands, column_band = unit % bands;
        if (row_tile != routed_row_tile) {
            for (uint32_t j = 0; j < tile_rows; ++j) {
                const uint32_t row = row_tile * tile_rows + j;
                noc.async_read(
                    row_map, CoreLocalMem<uint32_t>(map_base + j * map_pitch), map_pitch, {.page_id = row}, {});
                if constexpr (!route_tiled) {
                    noc.async_read(
                        scores,
                        CoreLocalMem<uint32_t>(route_scores_base + j * route_pitch),
                        route_bytes,
                        {.page_id = row},
                        {});
                }
            }
            if constexpr (route_tiled) {
                noc.async_read(scores, CoreLocalMem<uint32_t>(route_scores_base), tile_bytes, {.page_id = row_tile}, {});
            }
            if constexpr (has_shared) {
                const auto sig = TensorAccessor(sig_args, sig_addr);
                noc.async_read(sig, CoreLocalMem<uint32_t>(sig_src_base), tile_bytes, {.page_id = row_tile}, {});
            }
            noc.async_read_barrier();
            routed_row_tile = row_tile;
        }

        stage.reserve_back(top_k * band);
        const uint32_t stage_base = stage.get_write_ptr();
        score_tiles.reserve_back(top_k);
        const uint32_t score_base = score_tiles.get_write_ptr();
        noc.async_write_zeros(CoreLocalMem<uint32_t>(stage_base), top_k * band * tile_bytes, {});
        noc.write_zeros_l1_barrier();
        noc.async_write_zeros(CoreLocalMem<uint32_t>(score_base), top_k * tile_bytes, {});
        noc.write_zeros_l1_barrier();

        const CoreLocalMem<volatile uint16_t> score_words(score_base);
        for (uint32_t j = 0; j < tile_rows; ++j) {
            const uint32_t column0_element = (j < 16) ? j * 16 : 512 + (j - 16) * 16;
            for (uint32_t k = 0; k < top_k; ++k) {
                if (map_rows[j * map_words + k] != unowned) {
                    score_words[k * 1024 + column0_element] =
                        route_tiled ? route_scores[column0_element + k] : route_scores[j * route_words + k];
                }
            }
        }

        const uint32_t offset = column_band * segment_bytes;
        for (uint32_t k = 0; k < top_k; ++k) {
            for (uint32_t j = 0; j < tile_rows; ++j) {
                const uint32_t sorted_row = map_rows[j * map_words + k];
                if (sorted_row != unowned) {
                    noc.async_read(
                        sorted_rows,
                        CoreLocalMem<uint32_t>(stage_base + k * band * tile_bytes + j * segment_bytes),
                        segment_bytes,
                        {.page_id = sorted_row, .offset_bytes = offset},
                        {});
                }
            }
        }
        if constexpr (has_shared) {
            DataflowBuffer shared_tiles(cb_shared);
            shared_tiles.reserve_back(band);
            const auto shared = TensorAccessor(shared_args, shared_addr);
            for (uint32_t c = 0; c < band; ++c) {
                noc.async_read(
                    shared,
                    CoreLocalMem<uint32_t>(shared_tiles.get_write_ptr() + c * tile_bytes),
                    tile_bytes,
                    {.page_id = row_tile * hidden_tiles + offset / 64 + c},
                    {});
            }
            DataflowBuffer sig_tile(cb_sig);
            sig_tile.reserve_back(1);
            const CoreLocalMem<volatile uint16_t> src(sig_src_base);
            const CoreLocalMem<volatile uint32_t> dst(sig_tile.get_write_ptr());
            for (uint32_t j = 0; j < tile_rows; ++j) {
                const uint32_t face = j < 16 ? 0 : 2;
                const uint32_t v = src[face * 256 + (j & 15) * 16];
                const uint32_t pair = v | (v << 16);
                for (uint32_t half = 0; half < 2; ++half) {  // faces face and face + 1: columns 0..15, 16..31
                    const uint32_t word0 = ((face + half) * 256 + (j & 15) * 16) / 2;
                    for (uint32_t w = 0; w < 8; ++w) {
                        dst[word0 + w] = pair;
                    }
                }
            }
            noc.async_read_barrier();
            shared_tiles.push_back(band);
            sig_tile.push_back(1);
        } else {
            noc.async_read_barrier();
        }
        score_tiles.push_back(top_k);
        stage.push_back(top_k * band);
    }
    route.push_back(2);
}
