// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The host-routed readback row (W32): output page r = [hidden row r's 2560 bf16 bits | the row's 10 bf16 scores | its
// 10 uint16 indices | zero padding to 2592 x 2 B].  One data-movement kernel per core, rows [first, first + count):
// the hidden row from the chain's own ROW_MAJOR untilize (one page: the untilize's compute flushes bf16 denormals and
// -0 to +0 and turns a quiet NaN into inf, so the bits come from it, not from the TILE tensor), the scores and indices
// rows from their ROW_MAJOR pages; assembled in L1 and written as one page.  Pure data movement: the concat's bits.
// PACK_REMAP (the expert cache's layers, OM2): the same program also writes the routing indices remapped through the
// cache's [48, 512] uint16 table (fused/expert_cache remap_rows.cpp's bits: out[r][k] = table[layer][indices[r][k] & 511],
// the table read at run time) from the index row it already read, so the cached layer needs no separate remap program.
// Compile-time args: 0 hidden tile columns (80), then TensorAccessorArgs of hidden, scores, indices, out
// (PACK_REMAP: then of table, remapped).
// Runtime args: 0 hidden, 1 scores, 2 indices, 3 out addresses, 4 first row, 5 rows
// (PACK_REMAP: 6 table, 7 remapped addresses, 8 layer).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t cb_stage = 0;
constexpr uint32_t top_k = 10;
constexpr uint32_t tile_row_bytes = 64;
constexpr uint32_t scratch_bytes = 128;  // one aligned scores / indices page read
#ifdef PACK_REMAP
constexpr uint32_t table_bytes = 1024;  // one layer's 512 uint16
#endif
}  // namespace

void kernel_main() {
    constexpr uint32_t tile_columns = get_compile_time_arg_val(0);
    constexpr uint32_t hidden_bytes = tile_columns * tile_row_bytes;
    constexpr uint32_t row_bytes = hidden_bytes + 64;  // + scores 20, indices 20, pad 24 (2592 uint16)
    constexpr auto hidden_args = TensorAccessorArgs<1>();
    constexpr auto scores_args = TensorAccessorArgs<hidden_args.next_compile_time_args_offset()>();
    constexpr auto indices_args = TensorAccessorArgs<scores_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<indices_args.next_compile_time_args_offset()>();
    const auto hidden = TensorAccessor(hidden_args, get_arg_val<uint32_t>(0));
    const auto scores = TensorAccessor(scores_args, get_arg_val<uint32_t>(1));
    const auto indices = TensorAccessor(indices_args, get_arg_val<uint32_t>(2));
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(3));
    const uint32_t first = get_arg_val<uint32_t>(4);
    const uint32_t count = get_arg_val<uint32_t>(5);
#ifdef PACK_REMAP
    constexpr auto table_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto remapped_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    const auto table = TensorAccessor(table_args, get_arg_val<uint32_t>(6));
    const auto remapped = TensorAccessor(remapped_args, get_arg_val<uint32_t>(7));
    const uint32_t layer = get_arg_val<uint32_t>(8);
#endif

    const Noc noc;
    CircularBuffer stage(cb_stage);
    stage.reserve_back(1);
    const uint32_t row_l1 = stage.get_write_ptr();
    const uint32_t scores_l1 = row_l1 + row_bytes + 64;  // 64-B aligned scratch after the row
    const uint32_t indices_l1 = scores_l1 + scratch_bytes;
    const CoreLocalMem<uint32_t> row_mem(row_l1), scores_mem(scores_l1), indices_mem(indices_l1);
#ifdef PACK_REMAP
    const uint32_t remapped_l1 = indices_l1 + scratch_bytes;
    const uint32_t table_l1 = remapped_l1 + scratch_bytes;
    noc_async_read(table.get_noc_addr(layer), table_l1, table_bytes);  // waited for with the first row's reads
#endif

    for (uint32_t r = first; r < first + count; ++r) {
        noc.async_read(hidden, row_mem, hidden_bytes, {.page_id = r}, {.offset_bytes = 0});
        noc.async_read(scores, scores_mem, scores.get_aligned_page_size(), {.page_id = r}, {.offset_bytes = 0});
        noc.async_read(indices, indices_mem, indices.get_aligned_page_size(), {.page_id = r}, {.offset_bytes = 0});
        noc.async_read_barrier();
        {
            CoreLocalMem<volatile uint16_t> tail(row_l1 + hidden_bytes);
            CoreLocalMem<volatile uint16_t> score_elements(scores_l1), index_elements(indices_l1);
            for (uint32_t k = 0; k < top_k; ++k) {
                tail[k] = score_elements[k];
                tail[top_k + k] = index_elements[k];
            }
            for (uint32_t k = 2 * top_k; k < 32; ++k) {
                tail[k] = 0;
            }
        }
        noc.async_write(row_mem, out, row_bytes, {.offset_bytes = 0}, {.page_id = r});
#ifdef PACK_REMAP
        {
            volatile tt_l1_ptr uint16_t* map = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(table_l1);
            volatile tt_l1_ptr uint16_t* src = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(indices_l1);
            volatile tt_l1_ptr uint16_t* dst = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(remapped_l1);
            for (uint32_t k = 0; k < top_k; ++k) {
                dst[k] = map[src[k] & 511u];
            }
            noc_async_write(remapped_l1, remapped.get_noc_addr(r), top_k * 2);
        }
#endif
        noc.async_write_barrier();
    }
}
