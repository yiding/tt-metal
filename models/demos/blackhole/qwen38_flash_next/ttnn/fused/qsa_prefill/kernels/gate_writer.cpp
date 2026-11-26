// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_prefill gate_rows writer: per item (tile row r, head h) its 8 gated tiles into tiles 8 h .. 8 h + 7 of tile row
// out_base + r of the head-major [1, 1, R, 256 heads] output. CB 16 out (bf16, 2 x 8).
// Runtime args: 0 out address, 1 first item, 2 items, 3 out tile-row base.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t cb_out = 16, head_tiles = 8, tile_bytes = 2048;
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr uint32_t heads = get_named_compile_time_arg_val("heads");
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t items = get_arg_val<uint32_t>(2);
    const uint32_t out_base = get_arg_val<uint32_t>(3);
    const auto out = TensorAccessor(out_args, out_addr);
    const Noc noc;
    for (uint32_t item = first; item < first + items; ++item) {
        const uint32_t r = item / heads, h = item % heads;
        const uint32_t page = (out_base + r) * heads * head_tiles + h * head_tiles;
        CircularBuffer(cb_out).wait_front(head_tiles);
        for (uint32_t t = 0; t < head_tiles; ++t) {
            noc.async_write(
                CircularBuffer(cb_out), out, tile_bytes, {.offset_bytes = t * tile_bytes}, {.page_id = page + t});
        }
        noc.async_write_barrier();
        CircularBuffer(cb_out).pop_front(head_tiles);
    }
}
