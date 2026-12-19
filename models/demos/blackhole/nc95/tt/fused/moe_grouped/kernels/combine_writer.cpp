// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 moe_grouped combine, writer (RISCV_1). The summed rows (3 fp32 pages = 4 token rows per group) to out
// (ROW_MAJOR fp32 [rows, latent], token t at page t), the reader's row tiles of pass `pass_index`.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t cb_cout = 1;
constexpr uint32_t cb_wscr = 4;
constexpr uint32_t row_bytes = get_named_compile_time_arg_val("row_bytes");
constexpr uint32_t group = 4;
}  // namespace

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t passes_addr = get_arg_val<uint32_t>(1);
    const uint32_t pass_index = get_arg_val<uint32_t>(2);
    const uint32_t core = get_arg_val<uint32_t>(3);
    const uint32_t ncores = get_arg_val<uint32_t>(4);

    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr auto passes_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, out_addr, row_bytes);
    const auto passes = TensorAccessor(passes_args, passes_addr, 64);

    cb_reserve_back(cb_wscr, 1);
    const uint32_t pass_l1 = get_write_ptr(cb_wscr);
    noc_async_read(passes.get_noc_addr(pass_index), pass_l1, 64);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* pw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pass_l1);
    const uint32_t t0 = pw[0], t1 = pw[1];
    for (uint32_t rt = t0 / 32 + core; rt < t1 / 32; rt += ncores) {
        for (uint32_t g = 0; g < 32 / group; ++g) {
            cb_wait_front(cb_cout, 3);
            const uint32_t src = get_read_ptr(cb_cout);
            for (uint32_t q = 0; q < group; ++q) {
                noc_async_write(src + q * row_bytes, out.get_noc_addr(rt * 32 + g * group + q), row_bytes);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_cout, 3);
        }
    }
}
