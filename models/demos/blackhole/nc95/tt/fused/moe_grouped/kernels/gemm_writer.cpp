// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 moe_grouped GEMM, writer (RISCV_1). The weighted expert rows (cb_out: fp32 tiles, nb2 output tiles per row tile
// and block) to out_sorted (ROW_MAJOR fp32 [cap_rows, latent], the pass-local sorted row s at page s): each real row's
// two 16-column face halves per tile, 64-byte writes. Pad rows are not written.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

#include "gemm_cbs.h"

using namespace nc95_moe_grouped;

namespace {
constexpr uint32_t sched_page_bytes = get_named_compile_time_arg_val("sched_page_bytes");
constexpr uint32_t out_row_bytes = latent_tiles * 32 * 4;
}  // namespace

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t sched_addr = get_arg_val<uint32_t>(1);
    const uint32_t sched_page = get_arg_val<uint32_t>(2);
    const uint32_t rot = get_arg_val<uint32_t>(3);  // the reader's block order rotation

    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr auto sched_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, out_addr, out_row_bytes);
    const auto sched = TensorAccessor(sched_args, sched_addr, sched_page_bytes);

    cb_reserve_back(cb_wctl, 1);
    const uint32_t ctl_l1 = get_write_ptr(cb_wctl);
    noc_async_read(sched.get_noc_addr(sched_page), ctl_l1, sched_page_bytes);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctl_l1);
    const uint32_t jobs = words[0];

    for (uint32_t j = 0; j < jobs; ++j) {
        const uint32_t first = words[2 + 3 * j + 1];
        const uint32_t n = words[2 + 3 * j + 2];
        const uint32_t tiles = (n + 31) / 32;
        for (uint32_t s0 = 0; s0 < tiles; s0 += rmax) {
            const uint32_t rc = tiles - s0 < rmax ? tiles - s0 : rmax;
            for (uint32_t i2 = 0; i2 < latent_tiles / nb2; ++i2) {
                const uint32_t b2 = (i2 + rot) % (latent_tiles / nb2);
                for (uint32_t r = 0; r < rc; ++r) {
                    cb_wait_front(cb_out, nb2);
                    const uint32_t src = get_read_ptr(cb_out);
                    const uint32_t row0 = (s0 + r) * 32;  // job-local row of the tile's row 0
                    const uint32_t live = n - row0 < 32 ? n - row0 : 32;
                    for (uint32_t i = 0; i < live; ++i) {
                        const uint32_t s = first * 32 + row0 + i;
                        for (uint32_t q = 0; q < nb2; ++q) {
                            const uint32_t col = (b2 * nb2 + q) * 128;
                            for (uint32_t h = 0; h < 2; ++h) {
                                const uint32_t face = (i / 16) * 2 + h;
                                noc_async_write(
                                    src + q * 4096 + (face * 256 + (i & 15) * 16) * 4,
                                    out.get_noc_addr(s, col + h * 64),
                                    64);
                            }
                        }
                    }
                    noc_async_write_barrier();
                    cb_pop_front(cb_out, nb2);
                }
            }
        }
    }
}
