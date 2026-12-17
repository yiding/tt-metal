// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// HT2: the split verify head's per-row greedy ids from the gathered canonical candidate rows (rows_scan + rows_merge +
// the all_gather: per device [32 values | 32 global ids], each list in (value desc, id asc) order with -0.0 as +0.0),
// in place of the rows greedy chain (concat, argmax, gather, resolve_greedy_rows_on_device, the sentinel concat).
// Per row r: device d's lane 0 is its local argmax (the first maximum in id order); owner d ranks by
// value_d - owner_tie_break[d], the first maximum in owner order (resolve.cpp's rule, sample.cpp's greedy_from_row);
// the owner's lane 32 is the global id. Written as lane r of the fp32 ROW_MAJOR token row [1,1,1,32]; lanes rows..31
// hold the sentinel id (ZERO_EMBEDDING_TOKEN), as the chain's concat with the sentinel tail.
// The RISC's soft-float subtract is IEEE round-to-nearest-even, as the SFPU's; ids are copied as fp32 words.
// Named compile-time args: cb_stage, rows, devices, sentinel_bits.  Compile-time args: TensorAccessorArgs(rows),
// (tie_break), (lanes).  Runtime args: the three buffer addresses in that order.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_stage = get_named_compile_time_arg_val("cb_stage");
constexpr uint32_t rows = get_named_compile_time_arg_val("rows");
constexpr uint32_t devices = get_named_compile_time_arg_val("devices");
constexpr uint32_t sentinel_bits = get_named_compile_time_arg_val("sentinel_bits");
constexpr uint32_t list_lanes = 64;  // [32 values | 32 global ids] per device
constexpr uint32_t row_bytes = devices * list_lanes * 4;  // one gathered candidate row (a multiple of 64 bytes)
constexpr uint32_t grain_bytes = 64;
constexpr uint32_t token_lanes = 32;

void kernel_main() {
    constexpr auto rows_args = TensorAccessorArgs<0>();
    constexpr auto tie_args = TensorAccessorArgs<rows_args.next_compile_time_args_offset()>();
    constexpr auto lanes_args = TensorAccessorArgs<tie_args.next_compile_time_args_offset()>();
    const auto candidate_rows = TensorAccessor(rows_args, get_arg_val<uint32_t>(0));
    const auto tie = TensorAccessor(tie_args, get_arg_val<uint32_t>(1));
    const auto lanes = TensorAccessor(lanes_args, get_arg_val<uint32_t>(2));

    const Noc noc;
    DataflowBuffer stage(cb_stage);
    stage.reserve_back(1);
    const uint32_t base = stage.get_write_ptr();
    constexpr uint32_t stage_out = 0, stage_tie = stage_out + token_lanes * 4, stage_rows = stage_tie + grain_bytes;
    for (uint32_t r = 0; r < rows; ++r) {
        noc.async_read(
            candidate_rows,
            stage,
            row_bytes,
            {.page_id = r, .offset_bytes = 0},
            {.offset_bytes = stage_rows + r * row_bytes});
    }
    noc.async_read(tie, stage, grain_bytes, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = stage_tie});
    noc.async_read_barrier();

    CoreLocalMem<volatile float> tie_break(base + stage_tie);
    CoreLocalMem<volatile uint32_t> out_words(base + stage_out);
    for (uint32_t r = 0; r < rows; ++r) {
        CoreLocalMem<volatile float> row(base + stage_rows + r * row_bytes);
        CoreLocalMem<volatile uint32_t> row_words(base + stage_rows + r * row_bytes);
        uint32_t owner = 0;
        float best = row[0] - tie_break[0];
        for (uint32_t d = 1; d < devices; ++d) {
            const float ranked = row[d * list_lanes] - tie_break[d];
            if (ranked > best) {
                best = ranked;
                owner = d;
            }
        }
        out_words[r] = row_words[owner * list_lanes + 32];
    }
    for (uint32_t r = rows; r < token_lanes; ++r) {
        out_words[r] = sentinel_bits;
    }
    noc.async_write(stage, lanes, token_lanes * 4, {.offset_bytes = stage_out}, {.page_id = 0, .offset_bytes = 0});
    noc.async_write_barrier();
    stage.push_back(1);
}
