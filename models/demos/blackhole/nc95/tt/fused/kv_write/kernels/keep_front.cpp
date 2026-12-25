// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 N34: a continuation pass's front rows keep the cache's values. For column tile j: read tile (0, j) of x and
// tile (tr, j) of the cache, copy rows 0..front-1 of the cache tile into the x tile (32-byte face-row pieces), write the
// x tile back in place. The whole-tile cache fill of x at row tile tr that follows then rewrites those cache rows with
// their own values. A pure copy.
// Compile-time args: TensorAccessorArgs x, cache.
// Runtime args: x address, cache address, column tile j, Wt (column tiles), tr (the cache row tile), front.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#ifdef PAGED
#include "../../kernels/paged.h"
#endif

namespace {
constexpr uint32_t cb_buf = 0, cb_pt = 1;
constexpr uint32_t tile_bytes = 2048, face_bytes = 512, row_bytes = 32;

inline uint32_t row_offset(uint32_t r, uint32_t half) { return ((r >> 4) * 2 + half) * face_bytes + (r & 15) * row_bytes; }
}  // namespace

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t c_addr = get_arg_val<uint32_t>(1);
    const uint32_t j = get_arg_val<uint32_t>(2);
    const uint32_t Wt = get_arg_val<uint32_t>(3);
    const uint32_t tr = get_arg_val<uint32_t>(4);
    const uint32_t front = get_arg_val<uint32_t>(5);
#ifdef PAGED
    // N54: runtime args 6..9 = table address, lane row, table page bytes, lbs
    cb_reserve_back(cb_pt, 1);
    const uint32_t ctr = nc95_paged::tile_row(nc95_paged::load_args(6, get_write_ptr(cb_pt)), tr);
#else
    const uint32_t ctr = tr;
#endif
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto c_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto X = TensorAccessor(x_args, x_addr);
    const auto CA = TensorAccessor(c_args, c_addr);

    cb_reserve_back(cb_buf, 2);
    const uint32_t l1 = get_write_ptr(cb_buf);  // [x tile | cache tile]
    noc_async_read(X.get_noc_addr(j), l1, tile_bytes);
    noc_async_read(CA.get_noc_addr(ctr * Wt + j), l1 + tile_bytes, tile_bytes);
    noc_async_read_barrier();
    for (uint32_t r = 0; r < front; ++r) {
        for (uint32_t h = 0; h < 2; ++h) {
            volatile tt_l1_ptr uint32_t* s =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + tile_bytes + row_offset(r, h));
            volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + row_offset(r, h));
            for (uint32_t w = 0; w < row_bytes / 4; ++w) {
                d[w] = s[w];
            }
        }
    }
    noc_async_write(l1, X.get_noc_addr(j), tile_bytes);
    noc_async_write_barrier();
}
