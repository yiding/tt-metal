// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 KV row write into the packed row-major cache (N30): rows row0..row0+T-1 of one column tile j of a bf16 TILE
// input [1, 1, TX, W] (TX <= 32) go to pages p..p+T-1 (p = the int32 device position of the first row) of a bf16
// ROW_MAJOR cache [1, 1, S, 512] (one 1 KB page per key), at byte offset col0 + 64 j of the page (col0 = 0 for V,
// 512 for K): the two 32 B face-row pieces of a row are joined into one 64 B L1 piece and written. A pure copy. One
// core per (tensor, column tile).
// Compile-time args: 0 T.
// Runtime args: input address, cache address, position address, column tile j, row0, col0 (bytes).

#include "api/dataflow/dataflow_api.h"
#ifdef PAGED
#include "../../kernels/paged.h"
#endif
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t T = get_compile_time_arg_val(0);
constexpr uint32_t cb_buf = 0, cb_pos = 1, cb_pt = 2;
constexpr uint32_t tile_bytes = 2048, face_bytes = 512, row_bytes = 32, page_bytes = 1024;

inline uint32_t row_offset(uint32_t r, uint32_t half) { return ((r >> 4) * 2 + half) * face_bytes + (r & 15) * row_bytes; }
}  // namespace

void kernel_main() {
    const uint32_t in_addr = get_arg_val<uint32_t>(0);
    const uint32_t cache_addr = get_arg_val<uint32_t>(1);
    const uint32_t pos_addr = get_arg_val<uint32_t>(2);
    const uint32_t j = get_arg_val<uint32_t>(3);
    const uint32_t row0 = get_arg_val<uint32_t>(4);
    const uint32_t col0 = get_arg_val<uint32_t>(5);
#ifdef PAGED
    // N54: runtime args 6..9 = table address, lane row, table page bytes, lbs (the packed cache is always paged)
    const nc95_paged::Table pt = nc95_paged::load_args(6, CircularBuffer(cb_pt).get_write_ptr());
    auto crow = [&](uint32_t g) { return nc95_paged::row(pt, g); };
#else
    auto crow = [](uint32_t g) { return g; };
#endif
    const InterleavedAddrGen<true> IN = {.bank_base_address = in_addr, .page_size = tile_bytes};
    const InterleavedAddrGen<true> CA = {.bank_base_address = cache_addr, .page_size = page_bytes};
    const InterleavedAddrGen<true> PO = {.bank_base_address = pos_addr, .page_size = 4};

    const uint32_t l1_pos = CircularBuffer(cb_pos).get_write_ptr();
    noc_async_read(PO.get_noc_addr(0), l1_pos, 64);
    const uint32_t l1 = CircularBuffer(cb_buf).get_write_ptr();  // [input tile | T x 64 B pieces]
    noc_async_read(IN.get_noc_addr(j), l1, tile_bytes);
    noc_async_read_barrier();
    const uint32_t p = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_pos);
    const uint32_t out = l1 + tile_bytes;
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t h = 0; h < 2; ++h) {
            volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + row_offset(row0 + t, h));
            volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out + t * 64 + h * row_bytes);
            for (uint32_t w = 0; w < row_bytes / 4; ++w) {
                d[w] = s[w];
            }
        }
        noc_async_write(out + t * 64, CA.get_noc_addr(crow(p + t), col0 + j * 64), 64);
    }
    noc_async_write_barrier();
}
