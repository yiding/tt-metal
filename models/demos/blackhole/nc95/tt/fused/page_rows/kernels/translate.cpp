// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 N54: selected key ids (uint32 ROW_MAJOR [1, 1, R, K], one page per row; topk_large_indices' output) translated
// in place from a lane's logical rows to pool rows through the lane's table row (tt/fused/kernels/paged.h). Sentinels
// (0xFFFFFFFF) pass through; the order is kept (the attention sums in id-list order: bitwise the flat call's).
// Unit u = (row u / chunks, chunk u % chunks) of `chunk` ids; core i of n takes units i, i + n, ...
// Compile-time args: chunk (ids per unit; divides K).
// Runtime args: idx address, row bytes (K * 4), units, chunks per row, i, n, then paged.h's 4 (table address, lane
// row, table page bytes, lbs), then (DSL2) the output address and its first row: row r goes to output row out_row0 + r
// (the idx address and 0: in place, as before).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "../../kernels/paged.h"

namespace {
constexpr uint32_t chunk = get_compile_time_arg_val(0);
constexpr uint32_t cb_buf = 0, cb_pt = 1;
constexpr uint32_t SENTINEL = 0xFFFFFFFFu;
}  // namespace

void kernel_main() {
    const uint32_t idx_addr = get_arg_val<uint32_t>(0);
    const uint32_t row_bytes = get_arg_val<uint32_t>(1);
    const uint32_t units = get_arg_val<uint32_t>(2);
    const uint32_t chunks = get_arg_val<uint32_t>(3);
    const uint32_t first = get_arg_val<uint32_t>(4);
    const uint32_t stride = get_arg_val<uint32_t>(5);
    cb_reserve_back(cb_pt, 1);
    const nc95_paged::Table pt = nc95_paged::load_args(6, get_write_ptr(cb_pt));
    const InterleavedAddrGen<true> IDX = {.bank_base_address = idx_addr, .page_size = row_bytes};
    const InterleavedAddrGen<true> OUT = {.bank_base_address = get_arg_val<uint32_t>(10), .page_size = row_bytes};
    const uint32_t out_row0 = get_arg_val<uint32_t>(11);
    cb_reserve_back(cb_buf, 1);
    const uint32_t l1 = get_write_ptr(cb_buf);
    for (uint32_t u = first; u < units; u += stride) {
        const uint32_t r = u / chunks, off = (u % chunks) * chunk * 4;
        const uint64_t src = IDX.get_noc_addr(r, off);
        noc_async_read(src, l1, chunk * 4);
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* v = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
        for (uint32_t k = 0; k < chunk; ++k) {
            const uint32_t g = v[k];
            if (g != SENTINEL) {
                v[k] = nc95_paged::row(pt, g);
            }
        }
        noc_async_write(l1, OUT.get_noc_addr(out_row0 + r, off), chunk * 4);
        noc_async_write_barrier();
    }
}
