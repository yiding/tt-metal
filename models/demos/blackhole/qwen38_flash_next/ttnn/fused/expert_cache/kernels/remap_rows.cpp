// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// M5 C2 expert cache: the routing indices remapped to the cache's virtual expert ids. Output row r, entry k is
// table[layer][indices[r][k]] (the [48, 512] uint16 remap table, one 1 KB page per layer, read at run time: a table
// rewritten between trace replays is seen by the next replay). One data-movement kernel per core, rows
// [first, first + rows).
// Compile-time args: TensorAccessorArgs of indices, table, out.
// Runtime args: 0 indices, 1 table, 2 out addresses, 3 layer (table page), 4 first row, 5 rows.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t cb_stage = 0;
constexpr uint32_t top_k = 10;
constexpr uint32_t table_bytes = 1024;  // 512 uint16
}  // namespace

void kernel_main() {
    constexpr auto indices_args = TensorAccessorArgs<0>();
    constexpr auto table_args = TensorAccessorArgs<indices_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    const auto indices = TensorAccessor(indices_args, get_arg_val<uint32_t>(0));
    const auto table = TensorAccessor(table_args, get_arg_val<uint32_t>(1));
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(2));
    const uint32_t layer = get_arg_val<uint32_t>(3);
    const uint32_t first = get_arg_val<uint32_t>(4);
    const uint32_t rows = get_arg_val<uint32_t>(5);

    CircularBuffer stage(cb_stage);
    stage.reserve_back(1);
    const uint32_t table_l1 = stage.get_write_ptr();
    const uint32_t in_pitch = indices.get_aligned_page_size();
    const uint32_t out_pitch = out.get_aligned_page_size();
    const uint32_t in_l1 = table_l1 + table_bytes;
    const uint32_t out_l1 = in_l1 + rows * in_pitch;

    noc_async_read(table.get_noc_addr(layer), table_l1, table_bytes);
    for (uint32_t r = 0; r < rows; ++r) {
        noc_async_read(indices.get_noc_addr(first + r), in_l1 + r * in_pitch, top_k * 2);
    }
    noc_async_read_barrier();
    volatile tt_l1_ptr uint16_t* map = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(table_l1);
    for (uint32_t r = 0; r < rows; ++r) {
        volatile tt_l1_ptr uint16_t* src = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(in_l1 + r * in_pitch);
        volatile tt_l1_ptr uint16_t* dst = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(out_l1 + r * out_pitch);
        for (uint32_t k = 0; k < top_k; ++k) {
            dst[k] = map[src[k] & 511u];
        }
        noc_async_write(out_l1 + r * out_pitch, out.get_noc_addr(first + r), top_k * 2);
    }
    noc_async_write_barrier();
}
