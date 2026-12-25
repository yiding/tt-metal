// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 KV row write (N11 item 4): rows 0..T-1 of one column tile of a bf16 TILE input [1, 1, T, W] go to cache rows
// p..p+T-1 (p = the int32 device position of row 0) of the same column tile of a bf16 TILE cache [1, 1, S, W]: read
// the input tile and the (one or two) cache tiles, move the 32-byte face rows, write the cache tiles back. A pure
// copy (bitwise the per-row paged_update_cache). One core per (tensor, column tile).
// Compile-time args: 0 T.
// Runtime args: input address, cache address, position address, column tile j, Wt (column tiles of the tensor), row0
// (N13 lanes: the rows are input rows row0..row0+T-1; 0 = B=1), limit (N30: cache rows; rows at positions >= limit are
// not written: the small tile K / V caches of the first 2048 keys).

#include "api/dataflow/dataflow_api.h"
#ifdef PAGED
#include "../../kernels/paged.h"
#endif
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t T_max = get_compile_time_arg_val(0);
constexpr uint32_t cb_buf = 0, cb_pos = 1, cb_pt = 2;
constexpr uint32_t tile_bytes = 2048, face_bytes = 512, row_bytes = 32;

inline uint32_t row_offset(uint32_t r, uint32_t half) { return ((r >> 4) * 2 + half) * face_bytes + (r & 15) * row_bytes; }
}  // namespace

void kernel_main() {
    const uint32_t in_addr = get_arg_val<uint32_t>(0);
    const uint32_t cache_addr = get_arg_val<uint32_t>(1);
    const uint32_t pos_addr = get_arg_val<uint32_t>(2);
    const uint32_t j = get_arg_val<uint32_t>(3);
    const uint32_t Wt = get_arg_val<uint32_t>(4);
    const uint32_t row0 = get_arg_val<uint32_t>(5);
    const uint32_t limit = get_arg_val<uint32_t>(6);
#ifdef PAGED
    // N54: runtime args 7..10 = table address (0: a flat cache), lane row, table page bytes, lbs
    const uint32_t pt_addr = get_arg_val<uint32_t>(7);
    nc95_paged::Table pt{};
    if (pt_addr) {
        pt = nc95_paged::load_args(7, CircularBuffer(cb_pt).get_write_ptr());
    }
    auto ctr = [&](uint32_t tr) { return pt_addr ? nc95_paged::tile_row(pt, tr) : tr; };
#else
    auto ctr = [](uint32_t tr) { return tr; };
#endif
    const InterleavedAddrGen<true> IN = {.bank_base_address = in_addr, .page_size = tile_bytes};
    const InterleavedAddrGen<true> CA = {.bank_base_address = cache_addr, .page_size = tile_bytes};
    const InterleavedAddrGen<true> PO = {.bank_base_address = pos_addr, .page_size = 4};

    const uint32_t l1_pos = CircularBuffer(cb_pos).get_write_ptr();
    noc_async_read(PO.get_noc_addr(0), l1_pos, 64);
    const uint32_t l1 = CircularBuffer(cb_buf).get_write_ptr();  // [input | cache tile 0 | cache tile 1]
    noc_async_read(IN.get_noc_addr(j), l1, tile_bytes);
    noc_async_read_barrier();
    const uint32_t p = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_pos);
    if (p >= limit) {
        return;
    }
    const uint32_t T = (limit - p < T_max) ? limit - p : T_max;
    const uint32_t tr0 = p >> 5, r0 = p & 31;
    const uint32_t ntiles = (r0 + T > 32) ? 2 : 1;
    for (uint32_t k = 0; k < ntiles; ++k) {
        noc_async_read(CA.get_noc_addr(ctr(tr0 + k) * Wt + j), l1 + (1 + k) * tile_bytes, tile_bytes);
    }
    noc_async_read_barrier();
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t rr = r0 + t;
        const uint32_t dst_tile = l1 + (1 + (rr >> 5)) * tile_bytes;
        const uint32_t dr = rr & 31;
        for (uint32_t h = 0; h < 2; ++h) {
            volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + row_offset(row0 + t, h));
            volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile + row_offset(dr, h));
            for (uint32_t w = 0; w < row_bytes / 4; ++w) {
                d[w] = s[w];
            }
        }
    }
    for (uint32_t k = 0; k < ntiles; ++k) {
        noc_async_write(l1 + (1 + k) * tile_bytes, CA.get_noc_addr(ctr(tr0 + k) * Wt + j), tile_bytes);
    }
    noc_async_write_barrier();
}
