// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_slab mask (data movement only, W33): the causal block mask of one SLAB_SCORE_BLOCK_ROWS-row score block of a
// slab, bf16 ROW_MAJOR [1, 1, rows, width]: row j (position P + start + j) hides block b when b >= (P + start + j + 1)
// >> 2 (slab_block_mask's broadcast comparison, typecast and multiply, then untilize): hidden blocks hold `hidden`,
// the others `zero` (the bf16 bit patterns of 1.0 x value and 0.0 x value, the chain's products). Core k takes the
// contiguous rows [first, first + count): the row buffer is built once and only the blocks that turn visible are
// rewritten as the rows advance.
// Compile-time args: TensorAccessorArgs position, out. Runtime args: 0 position, 1 out addresses, 2 start, 3 width,
// 4 first row, 5 rows, 6 zero bits, 7 hidden bits. CB 0: scratch (position word, then the row), never pushed.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t position_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t start = get_arg_val<uint32_t>(2);
    const uint32_t width = get_arg_val<uint32_t>(3);
    const uint32_t first = get_arg_val<uint32_t>(4);
    const uint32_t count = get_arg_val<uint32_t>(5);
    const uint16_t zero = static_cast<uint16_t>(get_arg_val<uint32_t>(6));
    const uint16_t hidden = static_cast<uint16_t>(get_arg_val<uint32_t>(7));
    constexpr auto position_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<position_args.next_compile_time_args_offset()>();
    const auto position = TensorAccessor(position_args, position_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    const Noc noc;
    if (count == 0) {
        return;
    }
    CircularBuffer(0).reserve_back(1);
    const uint32_t base = (CircularBuffer(0).get_write_ptr() + 63) & ~63u;
    const uint32_t row_l1 = base + 64;
    noc.async_read(position, CoreLocalMem<uint32_t>(base), position.get_aligned_page_size(), {.page_id = 0}, {});
    noc.async_read_barrier();
    invalidate_l1_cache();
    const uint32_t p = CoreLocalMem<volatile uint32_t>(base)[0];
    volatile tt_l1_ptr uint16_t* row = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(row_l1);
    uint32_t visible = (p + start + first + 1) >> 2;
    if (visible > width) {
        visible = width;
    }
    for (uint32_t b = 0; b < width; ++b) {
        row[b] = b < visible ? zero : hidden;
    }
    for (uint32_t j = first; j < first + count; ++j) {
        uint32_t complete = (p + start + j + 1) >> 2;
        if (complete > width) {
            complete = width;
        }
        for (uint32_t b = visible; b < complete; ++b) {
            row[b] = zero;
        }
        visible = complete;
        noc.async_write(CoreLocalMem<uint32_t>(row_l1), out, width * 2, {}, {.page_id = j, .offset_bytes = 0});
        noc.async_write_barrier();
    }
}
