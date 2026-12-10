// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// score_merge (live form) writer: per item of this core (score_merge_live_reader.cpp's split of the live total from
// mailbox CB 6) the masked 2 KB chunk into its output row; chunks past the live ones are left unwritten (the top-k
// reads only below its bound).  CB 16.
// Compile-time args: TensorAccessorArgs out ([1, 1, R, W] ROW_MAJOR).  Runtime args: 0 out address, 1 rows R, 2 this
// core's index, 3 cores.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "api/core_local_mem.h"
#include "tile_rows.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t rows = get_arg_val<uint32_t>(1);
    const uint32_t core = get_arg_val<uint32_t>(2);
    const uint32_t cores = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_out = 16, cb_count_w = 6, chunk_bytes = tile_rows::tile_bytes;
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, out_addr);
    const Noc noc;
    CircularBuffer(cb_count_w).wait_front(1);
    invalidate_l1_cache();
    const uint32_t items = CoreLocalMem<volatile uint32_t>(CircularBuffer(cb_count_w).get_read_ptr())[0];
    CircularBuffer(cb_count_w).pop_front(1);
    for (uint32_t item = core; item < items; item += cores) {
        const uint32_t chunk = item / rows, r = item - chunk * rows;
        CircularBuffer(cb_out).wait_front(1);
        noc.async_write(
            CircularBuffer(cb_out), out, chunk_bytes, {}, {.page_id = r, .offset_bytes = chunk * chunk_bytes});
        noc.async_write_barrier();
        CircularBuffer(cb_out).pop_front(1);
    }
}
