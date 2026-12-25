// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 indexed-experts slot sum, writer: acc column tiles [c0, c0 + nc) of fp32 [1, 1, T, L].
// Compile-time args: TensorAccessorArgs of acc. Runtime args: acc address, c0, nc.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    const uint32_t a_addr = get_arg_val<uint32_t>(0);
    const uint32_t c0 = get_arg_val<uint32_t>(1);
    const uint32_t nc = get_arg_val<uint32_t>(2);
    constexpr auto a_args = TensorAccessorArgs<0>();
    const auto A = TensorAccessor(a_args, a_addr);
    constexpr uint32_t cb_out = 16;
    for (uint32_t c = c0; c < c0 + nc; ++c) {
        CircularBuffer(cb_out).wait_front(1);
        noc_async_write(CircularBuffer(cb_out).get_read_ptr(), A.get_noc_addr(c), 4096);
        noc_async_write_barrier();
        CircularBuffer(cb_out).pop_front(1);
    }
}
