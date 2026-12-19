// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 DSA prefill glue (N26), pack writer: the compute's 32 rows (1 KB each) of a unit to the row-major output
// pages; mode 0 zero units: 32 zero pages (heads hq..15).
//   mode 0: output qh [1, 16, rows, 512]: page h * rows + r; real unit (rt, h < hq), zero unit z = u - real_units:
//           rt = z / (16 - hq), h = hq + z % (16 - hq);
//   mode 1: output kv [1, 1, W, 512]: page r.
// Named args: mode, hq, rows, real_units. Runtime: dst, u0, nu.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t mode = get_named_compile_time_arg_val("mode");
constexpr uint32_t hq = get_named_compile_time_arg_val("hq");
constexpr uint32_t rows = get_named_compile_time_arg_val("rows");
constexpr uint32_t real_units = get_named_compile_time_arg_val("real_units");
constexpr uint32_t cb_out = 16, cb_zrow = 3;
constexpr uint32_t row_bytes = 1024;
}  // namespace

void kernel_main() {
    const uint32_t dst = get_arg_val<uint32_t>(0);
    const uint32_t u0 = get_arg_val<uint32_t>(1);
    const uint32_t nu = get_arg_val<uint32_t>(2);
    constexpr auto args = TensorAccessorArgs<0>();
    const auto D = TensorAccessor(args, dst);
    uint32_t zrow = 0;
    if constexpr (mode == 0) {
        cb_reserve_back(cb_zrow, 1);
        zrow = get_write_ptr(cb_zrow);
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zrow);
        for (uint32_t i = 0; i < row_bytes / 4; ++i) {
            z[i] = 0;
        }
    }
    for (uint32_t u = u0; u < u0 + nu; ++u) {
        if (u < real_units) {
            uint32_t page0;
            if constexpr (mode == 0) {
                page0 = (u % hq) * rows + (u / hq) * 32;
            } else {
                page0 = u * 32;
            }
            cb_wait_front(cb_out, 16);
            const uint32_t l1 = get_read_ptr(cb_out);
            for (uint32_t i = 0; i < 32; ++i) {
                noc_async_write(l1 + i * row_bytes, D.get_noc_addr(page0 + i), row_bytes);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_out, 16);
        } else if constexpr (mode == 0 && hq < 16) {  // no zero heads at hq == 16
            const uint32_t z = u - real_units;
            const uint32_t page0 = (hq + z % (16 - hq)) * rows + (z / (16 - hq)) * 32;
            for (uint32_t i = 0; i < 32; ++i) {
                noc_async_write(zrow, D.get_noc_addr(page0 + i), row_bytes);
            }
            noc_async_write_barrier();
        }
    }
}
