// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// tools/pad_poison_gate.py --leak only: a program that uses memory that it has no business with. It reads the start of a page of bank 0
// that nobody has allocated; if the first number there (bf16) isn't finite it becomes the first number of a tensor's first tile.
// Compile time: LEAK_DRAM as a define (1: the page is in DRAM, 0: in L1), then the tensor's accessor.
// Runtime: the page's address, the tensor's.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t tile = 2048;
    const uint32_t from = get_arg_val<uint32_t>(0);
    const uint32_t to = get_arg_val<uint32_t>(1);
    const uint32_t l1 = CircularBuffer(0).get_write_ptr();
    volatile tt_l1_ptr uint16_t* number = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1);
    const InterleavedAddrGen<LEAK_DRAM == 1> page = {.bank_base_address = from, .page_size = tile};
    noc_async_read(page.get_noc_addr(0), l1, 64);
    noc_async_read_barrier();
    const uint16_t found = number[0];
    if ((found & 0x7F80) != 0x7F80) {
        return;
    }
    constexpr auto accessor = TensorAccessorArgs<0>();
    const auto tensor = TensorAccessor(accessor, to, tile);
    noc_async_read(tensor.get_noc_addr(0), l1, tile);
    noc_async_read_barrier();
    number[0] = found;
    noc_async_write(l1, tensor.get_noc_addr(0), tile);
    noc_async_write_barrier();
}
