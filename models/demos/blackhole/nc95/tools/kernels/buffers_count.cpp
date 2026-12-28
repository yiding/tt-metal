// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// tools/unused_rows.py only: looks at what the program before this one left in its circular buffers, which start where this one's buffer 0
// does. For each of 5 buffers of fp32 tiles: how many numbers the rows from `live` on have, how many of them aren't 0, and how many of the rows before aren't.
// They are added to a page of a tensor, behind the number of launches. (Not in Rust: there no kernel can look at memory that isn't its own.)
// Compile time: the tensor's accessor. Runtime: its address, the page, live, then for each buffer its offset and its tiles (0: this core hasn't got it).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t buffers = 5, bytes = 64;
    const uint32_t address = get_arg_val<uint32_t>(0), page = get_arg_val<uint32_t>(1), live = get_arg_val<uint32_t>(2);
    const uint32_t start = CircularBuffer(0).get_write_ptr(), l1 = CircularBuffer(1).get_write_ptr();
    volatile tt_l1_ptr uint32_t* counts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
    constexpr auto accessor = TensorAccessorArgs<0>();
    const auto tensor = TensorAccessor(accessor, address, bytes);
    noc_async_read(tensor.get_noc_addr(page), l1, bytes);
    noc_async_read_barrier();
    counts[0] += 1;
    for (uint32_t b = 0; b < buffers; ++b) {
        const uint32_t offset = get_arg_val<uint32_t>(3 + 2 * b), tiles = get_arg_val<uint32_t>(4 + 2 * b);
        volatile tt_l1_ptr uint32_t* x = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(start + offset);
        uint32_t seen = 0, wrong = 0, before = 0;
        for (uint32_t i = 0; i < tiles * 1024; ++i) {
            const uint32_t row = (i >> 9 & 1) * 16 + (i >> 4 & 15);  // faces of 16 x 16: 0 and 1 have rows 0 to 15
            const bool other = x[i] != 0;
            if (row >= live) {
                ++seen;
                wrong += other;
            } else {
                before += other;
            }
        }
        counts[1 + 3 * b] += seen;
        counts[2 + 3 * b] += wrong;
        counts[3 + 3 * b] += before;
    }
    noc_async_write(l1, tensor.get_noc_addr(page), bytes);
    noc_async_write_barrier();
}
