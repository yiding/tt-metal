// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_prefill gate_rows reader (T9): per item (tile row r, local head h) the head's 8 gate tiles (qg tile row
// qg_base + r, tiles 16 h + 8 .. 16 h + 15) and the head's 32 attention rows of sparse_sdpa's ROW_MAJOR [1, H, rows,
// 256] output as 32 row-major rows (8 tile pages; the compute tilizes them, as the chain's to_layout).
// CBs: 0 gate (bf16, 2 x 8 tiles), 3 attention rows (bf16, 2 x 8 tile pages).
// Runtime args: 0 attention, 1 qg addresses, 2 first item, 3 items, 4 qg tile-row base, 5 attention row base.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "../../qsa_block/kernels/tile_rows.h"

namespace {
constexpr uint32_t cb_gate = 0, cb_rows = 3;
constexpr uint32_t head_tiles = 8, row_bytes = 512;
}  // namespace

void kernel_main() {
    constexpr auto attention_args = TensorAccessorArgs<0>();
    constexpr auto qg_args = TensorAccessorArgs<attention_args.next_compile_time_args_offset()>();
    constexpr uint32_t heads = get_named_compile_time_arg_val("heads");
    constexpr uint32_t qg_row_tiles = get_named_compile_time_arg_val("qg_row_tiles");
    constexpr uint32_t attention_rows = get_named_compile_time_arg_val("attention_rows");
    const uint32_t attention_addr = get_arg_val<uint32_t>(0);
    const uint32_t qg_addr = get_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(2);
    const uint32_t items = get_arg_val<uint32_t>(3);
    const uint32_t qg_base = get_arg_val<uint32_t>(4);
    const uint32_t attention_base = get_arg_val<uint32_t>(5);
    const auto attention = TensorAccessor(attention_args, attention_addr);  // page = one head row of 256 bf16
    const auto qg = TensorAccessor(qg_args, qg_addr);                       // page = one tile
    using tile_rows::rows_per_tile;
    using tile_rows::tile_bytes;
    const Noc noc;
    for (uint32_t item = first; item < first + items; ++item) {
        const uint32_t r = item / heads, h = item % heads;
        CircularBuffer(cb_gate).reserve_back(head_tiles);
        CircularBuffer(cb_rows).reserve_back(head_tiles);
        const uint32_t row_l1 = CircularBuffer(cb_rows).get_write_ptr();
        const uint32_t gate_page = (qg_base + r) * qg_row_tiles + 2 * head_tiles * h + head_tiles;
        for (uint32_t t = 0; t < head_tiles; ++t) {
            noc.async_read(
                qg, CircularBuffer(cb_gate), tile_bytes, {.page_id = gate_page + t}, {.offset_bytes = t * tile_bytes});
        }
        const uint32_t first_row = h * attention_rows + attention_base + r * rows_per_tile;
        for (uint32_t lane = 0; lane < rows_per_tile; ++lane) {
            noc.async_read(
                attention,
                CoreLocalMem<uint32_t>(row_l1),
                row_bytes,
                {.page_id = first_row + lane},
                {.offset_bytes = lane * row_bytes});
        }
        noc.async_read_barrier();
        CircularBuffer(cb_gate).push_back(head_tiles);
        CircularBuffer(cb_rows).push_back(head_tiles);
    }
}
