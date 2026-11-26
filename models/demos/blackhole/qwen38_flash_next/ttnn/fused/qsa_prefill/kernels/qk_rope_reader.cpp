// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_prefill qk_tail program R, reader: the -1 scalar tile once; per item (row tile r, head j < 13) the two
// normalized RoPE tiles from the scratch in order (cb_in) and swapped (cb_rot), and row tile r's cos / sin tiles.
// Compile-time args: TensorAccessorArgs scratch, cos, sin. Named: kinds.
// Runtime args: 0 scratch, 1 cos, 2 sin addresses, 3 first item, 4 items, 5 rows, 6 cos / sin tile-row base.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/kernel/dataflow/generate_bcast_scalar.hpp"
#include "qk_cbs.h"

using namespace qk_tail;

template <typename Accessor>
inline void read_pair(const Noc& noc, const Accessor& src, uint32_t cb, uint32_t page0, uint32_t page1) {
    CircularBuffer(cb).reserve_back(rope_tiles);
    noc.async_read(src, CircularBuffer(cb), src.get_aligned_page_size(), {.page_id = page0}, {.offset_bytes = 0});
    noc.async_read(
        src, CircularBuffer(cb), src.get_aligned_page_size(), {.page_id = page1}, {.offset_bytes = tile_bytes});
}

void kernel_main() {
    const uint32_t scratch_addr = get_arg_val<uint32_t>(0);
    const uint32_t cos_addr = get_arg_val<uint32_t>(1);
    const uint32_t sin_addr = get_arg_val<uint32_t>(2);
    const uint32_t first = get_arg_val<uint32_t>(3);
    const uint32_t items = get_arg_val<uint32_t>(4);
    const uint32_t rows = get_arg_val<uint32_t>(5);
    const uint32_t rope_base = get_arg_val<uint32_t>(6);
    constexpr uint32_t kinds = get_named_compile_time_arg_val("kinds");
    constexpr auto scratch_args = TensorAccessorArgs<0>();
    constexpr auto cos_args = TensorAccessorArgs<scratch_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    const auto scratch = TensorAccessor(scratch_args, scratch_addr);
    const auto cos = TensorAccessor(cos_args, cos_addr);
    const auto sin = TensorAccessor(sin_args, sin_addr);
    const Noc noc;
    const uint32_t row_tiles = rows / 32;

    generate_bcast_col_scalar(CircularBuffer(cb_scalar), 0xBF800000u);
    for (uint32_t item = first; item < first + items; ++item) {
        const uint32_t r = item / kinds, j = item % kinds;
        const uint32_t x0 = (j * row_tiles + r) * rope_tiles, c0 = (rope_base + r) * rope_tiles;
        read_pair(noc, scratch, cb_in, x0, x0 + 1);
        read_pair(noc, scratch, cb_rot, x0 + 1, x0);
        read_pair(noc, cos, cb_cos, c0, c0 + 1);
        read_pair(noc, sin, cb_sin, c0, c0 + 1);
        noc.async_read_barrier();
        CircularBuffer(cb_in).push_back(rope_tiles);
        CircularBuffer(cb_rot).push_back(rope_tiles);
        CircularBuffer(cb_cos).push_back(rope_tiles);
        CircularBuffer(cb_sin).push_back(rope_tiles);
    }
}
