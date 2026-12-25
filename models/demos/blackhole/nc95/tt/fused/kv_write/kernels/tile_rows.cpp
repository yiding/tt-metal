// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 N35: whole row tiles 0..nrt-1 of x (bf16 TILE, DRAM interleaved) -> row tiles tr0..tr0+nrt-1 of a cache of the
// same width (the prefill write of the small tile K / V caches, which end before the pass does). Tile t (row tile
// t / Wt, column tile t % Wt) is page t of x and page tr0 * Wt + t of the cache. Core i of n copies tiles i, i + n, ...
// A pure copy; tr0 and nrt are runtime args, so one program serves every start and row count.
// Compile-time args: TensorAccessorArgs x, cache.
// Runtime args: x address, cache address, i, n, Wt, tr0, nrt.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#ifdef PAGED
#include "../../kernels/paged.h"
#endif

namespace {
constexpr uint32_t cb_buf = 0, cb_pt = 1;
constexpr uint32_t tile_bytes = 2048;
}  // namespace

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t c_addr = get_arg_val<uint32_t>(1);
    const uint32_t i = get_arg_val<uint32_t>(2);
    const uint32_t n = get_arg_val<uint32_t>(3);
    const uint32_t Wt = get_arg_val<uint32_t>(4);
    const uint32_t tr0 = get_arg_val<uint32_t>(5);
    const uint32_t nrt = get_arg_val<uint32_t>(6);
#ifdef PAGED
    // N54: runtime args 7..10 = table address, lane row, table page bytes, lbs
    cb_reserve_back(cb_pt, 1);
    const nc95_paged::Table pt = nc95_paged::load_args(7, get_write_ptr(cb_pt));
    auto cpage = [&](uint32_t t) { return nc95_paged::tile_row(pt, tr0 + t / Wt) * Wt + t % Wt; };
#else
    auto cpage = [&](uint32_t t) { return tr0 * Wt + t; };
#endif
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto c_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto X = TensorAccessor(x_args, x_addr);
    const auto CA = TensorAccessor(c_args, c_addr);

    const uint32_t total = nrt * Wt;
    cb_reserve_back(cb_buf, 2);
    const uint32_t l1 = get_write_ptr(cb_buf);  // two tile slots: read the next tile while the last one is written
    uint32_t slot = 0;
    for (uint32_t t = i; t < total; t += n) {
        const uint32_t buf = l1 + slot * tile_bytes;
        noc_async_read(X.get_noc_addr(t), buf, tile_bytes);
        noc_async_read_barrier();
        noc_async_write(buf, CA.get_noc_addr(cpage(t)), tile_bytes);
        noc_async_writes_flushed();  // the slot is reused two tiles later
        slot ^= 1;
    }
    noc_async_write_barrier();
}
