// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// nc95 GDP commit (N11 item 6), one chunk per core:
//   kind 0: copy tiles [first, first + count) of the state S (fp32 4096-byte tiles) from snapshot a: snap page
//           a * nS + t -> S page t;
//   kind 1: conv window rows: for column tiles [first, first + count) of win (bf16 [1, 1, 3, C]) replace rows 0..2
//           with rows a+1..a+3 of hist (bf16 [1, 1, R+3, C]); the other rows of the win tile are kept.
// A pure copy (bitwise the slice + copy commit).
// N22: with a device row buffer (abuf address != 0) `a` is the word index of the row in abuf (uint32 [1, 32]) and
// nothing is copied when that row is R - 1 (all rows accepted).
// Compile-time args: none. Runtime args: kind, src address, dst address, first, count, a, nS, abuf address, R.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t cb_buf = 0;
constexpr uint32_t s_tile = 4096, w_tile = 2048, face_bytes = 512, row_bytes = 32, batch = 4;
}  // namespace

void kernel_main() {
    const uint32_t kind = get_arg_val<uint32_t>(0);
    const uint32_t src = get_arg_val<uint32_t>(1);
    const uint32_t dst = get_arg_val<uint32_t>(2);
    const uint32_t first = get_arg_val<uint32_t>(3);
    const uint32_t count = get_arg_val<uint32_t>(4);
    uint32_t a = get_arg_val<uint32_t>(5);
    const uint32_t nS = get_arg_val<uint32_t>(6);
    const uint32_t abuf = get_arg_val<uint32_t>(7);
    const uint32_t R = get_arg_val<uint32_t>(8);
    const uint32_t l1 = CircularBuffer(cb_buf).get_write_ptr();  // batch x 4096 bytes
    if (abuf != 0) {
        const InterleavedAddrGen<true> AB = {.bank_base_address = abuf, .page_size = 128};
        noc_async_read(AB.get_noc_addr(0), l1, 128);
        noc_async_read_barrier();
        a = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1)[a];
        if (a + 1 >= R) {
            return;
        }
    }
    if (kind == 0) {
        const InterleavedAddrGen<true> SRC = {.bank_base_address = src, .page_size = s_tile};
        const InterleavedAddrGen<true> DST = {.bank_base_address = dst, .page_size = s_tile};
        for (uint32_t b = 0; b < count; b += batch) {
            const uint32_t n = count - b < batch ? count - b : batch;
            for (uint32_t i = 0; i < n; ++i) {
                noc_async_read(SRC.get_noc_addr(a * nS + first + b + i), l1 + i * s_tile, s_tile);
            }
            noc_async_read_barrier();
            for (uint32_t i = 0; i < n; ++i) {
                noc_async_write(l1 + i * s_tile, DST.get_noc_addr(first + b + i), s_tile);
            }
            noc_async_write_barrier();
        }
        return;
    }
    const InterleavedAddrGen<true> SRC = {.bank_base_address = src, .page_size = w_tile};
    const InterleavedAddrGen<true> DST = {.bank_base_address = dst, .page_size = w_tile};
    // per tile pair: [hist tile | win tile] (4096 bytes) per batch slot
    for (uint32_t b = 0; b < count; b += batch) {
        const uint32_t n = count - b < batch ? count - b : batch;
        for (uint32_t i = 0; i < n; ++i) {
            noc_async_read(SRC.get_noc_addr(first + b + i), l1 + i * s_tile, w_tile);
            noc_async_read(DST.get_noc_addr(first + b + i), l1 + i * s_tile + w_tile, w_tile);
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t hs = l1 + i * s_tile, wd = hs + w_tile;
            for (uint32_t r = 0; r < 3; ++r) {
                for (uint32_t h = 0; h < 2; ++h) {  // rows < 16: faces 0 and 1
                    volatile tt_l1_ptr uint32_t* s =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hs + h * face_bytes + (a + 1 + r) * row_bytes);
                    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wd + h * face_bytes + r * row_bytes);
                    for (uint32_t w = 0; w < row_bytes / 4; ++w) {
                        d[w] = s[w];
                    }
                }
            }
            noc_async_write(wd, DST.get_noc_addr(first + b + i), w_tile);
        }
        noc_async_write_barrier();
    }
}
