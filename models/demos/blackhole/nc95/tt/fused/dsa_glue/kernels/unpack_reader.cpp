// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 DSA prefill glue (N26), unpack reader: sparse_sdpa's row-major output o [1, 16, n, 256] (512 B pages, page
// h * n + r) -> per unit (row tile rt = u / hq, head h = u % hq) the 32 rows of 256 columns as one 8-tile row-major
// block for the compute's tilize.
// Named args: hq, n (rows of o). Runtime: src, u0, nu.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t hq = get_named_compile_time_arg_val("hq");
constexpr uint32_t n = get_named_compile_time_arg_val("n");
constexpr uint32_t cb_in = 0;
constexpr uint32_t row_bytes = 512;
}  // namespace

void kernel_main() {
    const uint32_t src = get_arg_val<uint32_t>(0);
    const uint32_t u0 = get_arg_val<uint32_t>(1);
    const uint32_t nu = get_arg_val<uint32_t>(2);
    constexpr auto args = TensorAccessorArgs<0>();
    const auto S = TensorAccessor(args, src);
    for (uint32_t u = u0; u < u0 + nu; ++u) {
        const uint32_t page0 = (u % hq) * n + (u / hq) * 32;
        cb_reserve_back(cb_in, 8);
        const uint32_t l1 = get_write_ptr(cb_in);
        for (uint32_t i = 0; i < 32; ++i) {
            noc_async_read(S.get_noc_addr(page0 + i), l1 + i * row_bytes, row_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_in, 8);
    }
}
